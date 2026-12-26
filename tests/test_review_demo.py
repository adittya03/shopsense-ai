"""Tests for the offline demo: only the AI answers are prewritten, everything else is real."""

import socket
import subprocess
import sys
from pathlib import Path

import pytest

from app import business_rules as rules
from app import review_cli, review_demo
from app.agent import decisions, executor, workflow
from app.agent.agent import SupportAgent
from app.database import Database
from app.schemas import Ticket
from tests.test_database import all_rows
from tests.test_review_cli import cli  # noqa: F401 (a fixture)

PROJECT = Path(review_demo.__file__).parent.parent


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No key and no network. Any attempt to use a model fails."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def blocked(*args, **kwargs):
        pytest.fail("the demo tried to use the network or a model")

    monkeypatch.setattr(socket.socket, "connect", blocked)
    monkeypatch.setattr(SupportAgent, "draft", blocked)


@pytest.fixture
def demo(cli):  # noqa: F811
    assert cli("prepare-demo") == 0
    return Database(review_cli.DEMO_DATABASE)


def refunds(database):
    return [
        (a.ticket_id, a.order_id, a.sku, a.amount_inr)
        for a in database.list_actions()
        if a.action_type == "refund" and a.order_id != "SS-1055"  # an earlier one in the sample data
    ]


def test_whole_demonstration(cli, demo, database):  # noqa: F811
    """The steps of docs/human_review.md, with the numbers that it names."""
    normal = database.path.read_bytes()
    assert "Ticket T-001: refund of ₹1,799 recorded automatically" in cli.out
    assert "Ticket T-010: review 3 waits" in cli.out and "Ticket T-015: review 4 waits" in cli.out
    assert refunds(demo) == [("T-001", "SS-1042", "HM-LMP-01", 1_799)]

    assert cli("--demo list") == 0 and "REVIEW 3 · ticket T-010" in cli.out and "REVIEW 4 · ticket T-015" in cli.out
    assert cli("--demo decide 4", "Asha", "r", "No photo", "yes") == 0
    assert "₹6,097" in cli.out and len(refunds(demo)) == 1

    # Below the limit, so only the remembered rejection stops an automatic refund.
    assert cli("prepare-demo --follow-up") == 0 and "review 5 waits for a person" in cli.out
    assert cli("--demo show 5") == 0
    assert "Policy: allowed" in cli.out and "Review 4 rejected this item." in cli.out and "No photo" not in cli.out
    assert cli("--demo decide 5", "Asha", "a", "Photo is clear", "4", "A photo arrived", "yes") == 0
    assert refunds(demo)[1:] == [("DEMO-FOLLOW-UP", "SS-1056", "HM-LMP-01", 3_598)]

    assert cli("--demo show 5") == 0 and "Approved: ₹3,598" in cli.out and "Reconsidered review 4" in cli.out
    assert cli("--demo show 4") == 0 and "rejected: No photo" in cli.out
    assert cli("--demo decide 3", "Asha", "1", "Safety team informed", "yes") == 0
    assert cli("--demo list") == 0 and "No review is waiting." in cli.out
    assert database.path.read_bytes() == normal  # the normal database was never touched


def test_demo_never_opens_the_normal_database(cli, database, monkeypatch):  # noqa: F811
    paths, connect = [], Database._connect
    monkeypatch.setattr(Database, "_connect", lambda self, *a, **k: paths.append(self.path) or connect(self, *a, **k))
    for command, answers in (
        ("prepare-demo", []), ("--demo list", []), ("--demo show 4", []),
        ("--demo decide 4", ["Asha", "r", "No photo", "yes"]), ("prepare-demo --follow-up", []),
    ):  # fmt: skip
        assert cli(command, *answers) == 0
    assert set(paths) == {review_cli.DEMO_DATABASE}


@pytest.mark.parametrize("limit, automatic", [(1_000, []), (5_000, ["T-001"]), (10_000, ["T-001", "T-015", "T-015"])])
def test_result_depends_on_the_real_policy(cli, monkeypatch, limit, automatic):  # noqa: F811
    """If the outcome were prewritten too, a changed business rule would change nothing."""
    monkeypatch.setattr(rules, "REFUND_AUTO_APPROVE_LIMIT_INR", limit)
    assert cli("prepare-demo") == 0
    database = Database(review_cli.DEMO_DATABASE)
    assert [ticket_id for ticket_id, *_ in refunds(database)] == automatic
    assert len(database.list_open_reviews()) == 3 - len(set(automatic))


def test_real_code_is_used_for_everything_after_the_ai(cli, monkeypatch):  # noqa: F811
    used = []

    def watch(module, name):
        real = getattr(module, name)
        monkeypatch.setattr(module, name, lambda *a, **k: used.append(name) or real(*a, **k))

    watch(workflow, "settle_decision")
    watch(decisions, "evaluate_request")
    watch(executor, "check_proposals")
    watch(review_demo, "execute_decision")
    watch(review_demo, "build_tools")
    watch(review_cli, "decide_review")
    cli("prepare-demo")
    assert set(used) == {"settle_decision", "evaluate_request", "check_proposals", "execute_decision", "build_tools"}
    cli("--demo decide 4", "Asha", "a", "Clear", "yes")
    assert used[-1] == "decide_review" or "decide_review" in used


def test_prewritten_agent_only_reads_and_finds_the_order(demo):
    """Its tools are the agent's own, and its evidence is found sound by the real checks."""
    assert [review.evidence_problems for review in demo.list_open_reviews()] == [[], []]
    [review] = [r for r in demo.list_open_reviews() if r.ticket_id == "T-015"]
    assert [action.affected_skus for action in review.actions] == [["HM-LMP-01", "EL-BUD-01"]]


def test_follow_up_at_other_moments(cli, demo):  # noqa: F811
    assert cli("prepare-demo --follow-up") == 0 and "review 5 waits" in cli.out  # T-015 is still open
    rows = all_rows(demo)
    assert cli("prepare-demo --follow-up") == 0 and "review 5 waits for a person (was already there)" in cli.out
    assert all_rows(demo) == rows


def test_follow_up_after_an_approval_records_nothing(cli, demo):  # noqa: F811
    assert cli("--demo decide 4", "Asha", "a", "Clear", "yes") == 0
    before = refunds(demo)
    assert cli("prepare-demo --follow-up") == 0
    assert "Ticket DEMO-FOLLOW-UP: nothing to record" in cli.out and refunds(demo) == before


def test_preparing_again_starts_from_the_beginning(cli, demo):  # noqa: F811
    first = [(r.review_id, r.ticket_id) for r in demo.list_open_reviews()]
    cli("--demo decide 4", "Asha", "r", "No photo", "yes")
    assert cli("prepare-demo") == 0
    assert [(r.review_id, r.ticket_id) for r in demo.list_open_reviews()] == first


def test_only_the_prewritten_tickets_have_answers():
    """An unknown ticket is an error. It never gets an invented AI answer."""
    unknown = Ticket(ticket_id="T-002", customer_email="a@example.com", subject="x", body="x")
    with pytest.raises(KeyError):
        review_demo.PrewrittenTriage().classify(unknown)
    assert set(review_demo.TRIAGE) == {*review_demo.FIRST_TICKETS, review_demo.FOLLOW_UP.ticket_id}


def test_difference_is_documented():
    guide = (PROJECT / "docs" / "human_review.md").read_text(encoding="utf-8")
    assert "**PREWRITTEN**" in guide and "**LIVE**" in guide and "storage/review-demo.db" in guide
    assert "ONLY THE AI ANSWERS ARE PREWRITTEN" in review_demo.__doc__
    for command in ([], ["prepare-demo"]):
        done = subprocess.run(
            [sys.executable, "-B", "-m", "app.review_cli", *command, "--help"],
            cwd=PROJECT, capture_output=True, encoding="utf-8", check=True,
        )  # fmt: skip
        assert "PREWRITTEN" in done.stdout and "live" in done.stdout
