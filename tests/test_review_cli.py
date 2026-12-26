"""Tests for the review commands. Offline, with temporary databases only."""

import os
import re
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import review_cli
from app.config import Settings
from app.database import Database
from app.review_cli import main
from app.review_decision import decide_review
from tests.test_agent_executor import (
    BOTH_ITEMS,
    CRITICAL,
    EARBUDS,
    LAMPS,
    NEHA,
    owned_by_one_customer,
    sql,
)
from tests.test_agent_tools import TODAY, proposal
from tests.test_agent_workflow import FakeAgent
from tests.test_database import all_rows, as_older_version, damage, escalate
from tests.test_review import BUYER, claimed, opened, show
from tests.test_review_decision import decide, no, remedies, submission, yes

PROJECT = Path(review_cli.__file__).parent.parent
REJECT = ["Asha", "r", "No photo", "yes"]
APPROVE = ["Asha", "a", "Photo is clear", "yes"]


# --- Helpers ------------------------------------------------------------------


@pytest.fixture
def cli(database, tmp_path, monkeypatch, capsys):
    """Run a command with the test database as the normal one. Gives its exit code and output."""
    settings = SimpleNamespace(database_path=database.path, today=TODAY)
    monkeypatch.setattr(review_cli, "get_settings", lambda: settings)
    monkeypatch.setattr(review_cli, "DEMO_DATABASE", tmp_path / "separate" / "demo.db")

    def run(command, *answers, before=None):
        """before is called with the number of each question, just before it is answered."""
        left = list(answers)
        run.questions = []

        def ask(question):
            run.questions.append(question)
            if before:
                before(len(run.questions))
            answer = left.pop(0)
            if isinstance(answer, type):
                raise answer
            return answer

        capsys.readouterr()
        code = main(command.split(), ask=ask)
        assert not left, "not every answer was needed"
        out = capsys.readouterr()
        run.out, run.err = out.out, out.err
        return code

    run.settings = settings
    return run


def content(database):
    return database.path.read_bytes()


# --- Looking ------------------------------------------------------------------


def test_list_shows_what_waits_and_changes_nothing(cli, database):
    first = claimed(database, BOTH_ITEMS, "T-1")
    second = opened(database, [], "SS-1042", ticket_id="T-2", triage=CRITICAL)
    decide(database, claimed(database, EARBUDS, "T-3"), no())
    before = content(database)
    assert cli("list") == 0
    assert [int(n) for n in re.findall(r"^REVIEW (\d+)", cli.out, re.M)] == [first, second]
    assert f"REVIEW {first} · ticket T-1 · SS-1056 · 1 proposal(s) · since 20" in cli.out
    assert content(database) == before and cli.err == ""


def test_list_mentions_evidence_problems_and_older_escalations(cli, database):
    opened(database, [BOTH_ITEMS], "SS-1056", agent=FakeAgent(proposals=[BOTH_ITEMS]))
    older = escalate(database, "T-OLD", "SS-1042").action_id
    assert cli("list") == 0
    assert "nothing in it can be approved" in cli.out
    assert "cannot be decided with this command" in cli.out
    assert f"action {older} · ticket T-OLD · SS-1042" in cli.out


def test_empty_list(cli):
    assert cli("list") == 0 and "No review is waiting." in cli.out


@pytest.mark.parametrize("closed", [False, True])
def test_show_changes_nothing(cli, database, closed):
    review_id = claimed(database, LAMPS, "T-1")
    if closed:
        decide(database, review_id, no())
    before = content(database)
    assert cli(f"show {review_id}") == 0
    assert ("rejected: No photo" if closed else "A person could approve this.") in cli.out
    assert content(database) == before and cli.questions == []


@pytest.mark.parametrize("command", ["show 99", "decide 99"])
def test_unknown_review(cli, command):
    assert cli(command) == 1 and "There is no review 99." in cli.err


@pytest.mark.parametrize("command", ["list", "show 2", "decide 2"])
def test_missing_database_is_not_created(cli, tmp_path, command):
    cli.settings.database_path = tmp_path / "missing.db"
    assert cli(command) == 1 and "There is no database" in cli.err
    assert not cli.settings.database_path.exists()


# --- Deciding -----------------------------------------------------------------


def test_approving(cli, database):
    review_id = claimed(database, BOTH_ITEMS, "T-1")
    seen = show(database, review_id).fingerprint
    assert cli(f"decide {review_id}", *APPROVE) == 0
    assert "Proposal 1: APPROVED · refund · SS-1056 · HM-LMP-01, EL-BUD-01 · ₹6,097" in cli.out
    assert "No money is paid." in cli.out and "\nSAVED\n" in cli.out
    assert [amount for *_, amount, _ in remedies(database)] == [3_598, 2_499]
    stored = database.get_review(review_id)
    assert (stored.reviewer_name, stored.actions[0].reason) == ("Asha", "Photo is clear")
    assert stored.fingerprint == seen


@pytest.mark.parametrize("answers, decision, outcome", [
    (["r", "No photo"], "rejected", None),
    (["m", "1", "Called"], "handled_manually", "referred"),
    (["m", "2", "Called"], "handled_manually", "no_remedy"),
    (["M ", " 3", "Called"], "handled_manually", "settled_outside"),
])  # fmt: skip
def test_every_other_decision(cli, database, answers, decision, outcome):
    review_id = claimed(database, LAMPS, "T-1")
    assert cli(f"decide {review_id}", "Asha", *answers, "YES") == 0
    [stored] = database.get_review(review_id).actions
    assert (stored.decision, stored.outcome, stored.reason) == (decision, outcome, answers[-1])
    assert remedies(database) == [] and "No action will be recorded." in cli.out


def test_every_proposal_is_asked_about(cli, database):
    owned_by_one_customer(database)
    review_id = opened(database, [BOTH_ITEMS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    assert cli(f"decide {review_id}", "Asha", "a", "Clear", "r", "No photo", "yes") == 0
    assert [a.decision for a in database.get_review(review_id).actions] == ["approved", "rejected"]


def test_review_without_proposals_gets_one_outcome(cli, database):
    review_id = opened(database, [], "SS-1042", triage=CRITICAL)
    assert cli(f"decide {review_id}", "Asha", "1", "Safety team informed", "yes") == 0
    stored = database.get_review(review_id)
    assert (stored.outcome, stored.reason) == ("referred", "Safety team informed")


def test_reconsidering_asks_for_the_earlier_review(cli, database):
    first = claimed(database, LAMPS, "T-1")
    decide(database, first, no())
    second = claimed(database, LAMPS, "T-2")
    answers = ["Asha", "a", "Clear", str(first), "A photo arrived", "yes"]
    assert cli(f"decide {second}", *answers) == 0
    [stored] = database.get_review(second).actions
    assert (stored.reconsiders_review_id, stored.reconsideration_reason) == (first, "A photo arrived")


def test_wrong_number_of_the_earlier_review_is_refused(cli, database):
    """The command does not know the right one. The decision engine does."""
    decide(database, claimed(database, LAMPS, "T-1"), no())
    second = claimed(database, LAMPS, "T-2")
    before = all_rows(database)
    assert cli(f"decide {second}", "Asha", "a", "Clear", "99", "A photo arrived", "yes") == 1
    assert "NOTHING WAS SAVED. Proposal 1 can only be approved by reconsidering" in cli.err
    assert all_rows(database) == before


def test_approving_is_not_offered_if_it_is_impossible(cli, database):
    review_id = opened(database, [BOTH_ITEMS], "SS-1056", agent=FakeAgent(proposals=[BOTH_ITEMS]))
    assert cli(f"decide {review_id}", "Asha", "a", "r", "No photo", "yes") == 0
    assert "It cannot be approved." in cli.out and "Please type one of: r, m, q" in cli.out
    assert not any("approve" in question for question in cli.questions)


def test_unusable_answers_are_asked_again(cli, database):
    decide(database, claimed(database, LAMPS, "T-1"), no())
    second = claimed(database, LAMPS, "T-2")
    answers = [
        "", "  ", "...", "\u200b", "x" * 101, " Asha ",
        "", "x", "approve", "a",
        "", "!!", "x" * 1_001, "Clear",
        "", "two", "-2", "2.0", "²", "9" * 30, "2",
        "\t", "A photo arrived",
        "yes",
    ]  # fmt: skip
    assert cli(f"decide {second}", *answers) == 0
    stored = database.get_review(second)
    assert stored.reviewer_name == "Asha" and stored.actions[0].reason == "Clear"
    assert "x" * 101 not in cli.out  # a rejected answer is not repeated


def test_closed_review_is_shown_but_not_asked_about(cli, database):
    review_id = claimed(database, LAMPS, "T-1")
    decide(database, review_id, no())
    before = all_rows(database)
    assert cli(f"decide {review_id}") == 1
    assert "already closed" in cli.err and "rejected: No photo" in cli.out and cli.questions == []
    assert all_rows(database) == before


# --- Nothing is saved ---------------------------------------------------------


@pytest.mark.parametrize("answer", ["", "y", "no", "yes please", "ja", "q"])
def test_only_yes_saves(cli, database, answer):
    review_id = claimed(database, LAMPS, "T-1")
    before = all_rows(database)
    assert cli(f"decide {review_id}", *APPROVE[:-1], answer) == 1
    assert "Nothing was saved." in cli.err and all_rows(database) == before


@pytest.mark.parametrize("how", [KeyboardInterrupt, EOFError])
@pytest.mark.parametrize("answered", range(4))
def test_stopping_at_any_question_saves_nothing(cli, database, how, answered):
    review_id = claimed(database, LAMPS, "T-1")
    before = all_rows(database)
    assert cli(f"decide {review_id}", *APPROVE[:answered], how) == 1
    assert "Stopped. Nothing was saved." in cli.err and all_rows(database) == before


def test_quitting_after_the_first_of_two_proposals_saves_nothing(cli, database):
    owned_by_one_customer(database)
    review_id = opened(database, [BOTH_ITEMS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    before = all_rows(database)
    assert cli(f"decide {review_id}", "Asha", "a", "Clear", "q") == 1
    assert all_rows(database) == before


@pytest.mark.parametrize("answers", [APPROVE, REJECT], ids=["approve", "reject"])
def test_change_while_the_reviewer_answers(cli, database, answers):
    """Up to the last question. What is submitted is what was shown at the start."""
    review_id = claimed(database, LAMPS, "T-1")
    other = claimed(database, EARBUDS, "T-2")
    before = []

    def meanwhile(question):
        if question == 4:
            decide(database, other, yes())
            before.append(all_rows(database))

    assert cli(f"decide {review_id}", *answers, before=meanwhile) == 1
    assert "NOTHING WAS SAVED." in cli.err and "changed since it was shown" in cli.err
    assert f"python -m app.review_cli show {review_id}" in cli.err
    assert [all_rows(database)] == before


@pytest.mark.parametrize("name, code", [("Ravi", 1), ("Asha", 0)])
def test_somebody_else_was_faster(cli, database, name, code):
    """Another decision is refused. Exactly the same one counts as saved."""
    review_id = claimed(database, LAMPS, "T-1")
    faster = submission(database, review_id, no(), reviewer_name=name)

    def meanwhile(question):
        if question == 4:
            decide_review(faster, database=database, today=TODAY)

    assert cli(f"decide {review_id}", *REJECT, before=meanwhile) == code
    assert ("ALREADY SAVED BEFORE" in cli.out) if code == 0 else ("closed with another decision" in cli.err)
    assert database.get_review(review_id).reviewer_name == name


def test_database_without_protections(cli, database):
    review_id = claimed(database, LAMPS, "T-1")
    as_older_version(database, 33)
    before = all_rows(database)
    assert cli(f"decide {review_id}", *REJECT) == 1
    assert "NOTHING WAS SAVED." in cli.err and "--upgrade" in cli.err and all_rows(database) == before


def test_interrupted_while_saving(cli, database, monkeypatch):
    review_id = claimed(database, LAMPS, "T-1")

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(review_cli, "decide_review", interrupted)
    assert cli(f"decide {review_id}", *REJECT) == 1
    assert "See whether it was saved" in cli.err  # it does not claim to know


def test_answers_cannot_be_piped_in(database):
    """A script does not decide by accident. This is the real command in its own process."""
    review_id = claimed(database, LAMPS, "T-1")
    before = all_rows(database)
    done = subprocess.run(
        [sys.executable, "-B", "-m", "app.review_cli", "decide", str(review_id)],
        input="\n".join(APPROVE), cwd=PROJECT, capture_output=True, encoding="utf-8",
        env=os.environ | {"DATABASE_PATH": str(database.path)},
    )  # fmt: skip
    assert done.returncode == 1 and "A person must answer in a terminal." in done.stderr
    assert all_rows(database) == before


# --- Privacy and safety -------------------------------------------------------


def test_output_has_no_email_or_control_characters(cli, database):
    review_id = claimed(database, LAMPS, "T-1")
    sql("DROP TRIGGER review_facts_cannot_be_changed")(database)
    with closing(sqlite3.connect(database.path)) as connection:
        connection.execute(
            "UPDATE reviews SET ticket_id = ?, ticket_text = ?, opened_because = ?",
            ("T-1\x1b[2J\u202e\nREVIEW 99", f"I am {NEHA}\x1b[31m", "x\x07\u2066y"),
        )
        connection.commit()
    database.upgrade()
    shown = ""
    for command, answers in (("list", []), (f"show {review_id}", []), (f"decide {review_id}", ["Ash\x1b[2Ja", "r", "a\x07b", "yes"])):
        assert cli(command, *answers) == 0
        shown += cli.out + cli.err
    assert NEHA not in shown and not re.search("[\x00-\x09\x0b-\x1f\x7f\u202e\u2066]", shown)
    assert not re.search(r"^REVIEW 99", shown, re.M)


@pytest.mark.parametrize("option", ["--approve", "--yes", "--reason=x", "--name=Asha", "--amount=1"])
def test_decision_cannot_be_given_as_an_option(cli, option):
    with pytest.raises(SystemExit) as stopped:
        cli(f"decide 2 {option}")
    assert stopped.value.code == 2


@pytest.mark.parametrize("command", ["", "decide", "show x", "delete 2"])
def test_wrong_command_is_explained(cli, command):
    with pytest.raises(SystemExit) as stopped:
        cli(command)
    assert stopped.value.code == 2


def test_damaged_data_is_not_repeated_in_the_error(cli, database):
    review_id = claimed(database, LAMPS, "T-1")
    damage(database, "DROP TRIGGER review_facts_cannot_be_changed", """UPDATE reviews SET evidence_problems = '[["SECRET"]]'""")
    for command in ("list", f"show {review_id}", f"decide {review_id}"):
        assert cli(command) == 1
        assert "not valid" in cli.err and "Traceback" not in cli.err
        assert "SECRET" not in cli.out + cli.err and NEHA not in cli.out + cli.err


def test_command_only_asks_and_passes_on():
    """Policy, amounts and saving stay in the modules that exist for them."""
    source = Path(review_cli.__file__).read_text(encoding="utf-8")
    assert source.count("decide_review(") == 1
    for word in ("close_review", "record_action", "save_review", ".transaction(", ".upgrade(", ".reset(",
                 "evaluate_request", "check_proposals", "business_rules", "policy_rules", "decision_history", "sqlite3"):  # fmt: skip
        assert word not in source, word


def test_agent_cannot_use_the_commands():
    app = PROJECT / "app"
    paths = [path for part in ("agent", "triage", "rag") for path in (app / part).rglob("*.py")]
    assert len(paths) > 10
    for path in [*paths, app / "llm.py"]:
        source = path.read_text(encoding="utf-8")
        assert "review_cli" not in source and "review_demo" not in source, path


def test_reviewing_loads_no_ai_code():
    program = "import sys, app.review_cli; print(*sorted(sys.modules))"
    done = subprocess.run([sys.executable, "-B", "-c", program], cwd=PROJECT, capture_output=True, text=True, check=True)
    unwanted = {"openai", "langchain", "chromadb", "app.llm", "app.agent.agent", "app.agent.executor", "app.review_demo"}
    assert not unwanted & set(done.stdout.split())


# --- Two databases that stay separate -----------------------------------------


def test_every_output_says_which_database_is_used(cli, database):
    review_id = claimed(database, LAMPS, "T-1")
    for command in ("list", f"show {review_id}"):
        cli(command)
        assert cli.out.startswith(review_cli.NORMAL_NOTICE) and "PREWRITTEN" not in cli.out
    cli("prepare-demo")
    for command in ("--demo list", "list --demo", "--demo show 4", "show 4 --demo", "prepare-demo --follow-up"):
        assert cli(command) == 0
        assert cli.out.startswith(review_cli.DEMO_NOTICE)
    assert "PREWRITTEN" in review_cli.DEMO_NOTICE and "No live AI was used" in review_cli.DEMO_NOTICE


@pytest.mark.parametrize("command", ["list", "show 2", "decide 2", "--demo list", "--demo decide 2", "prepare-demo", "prepare-demo --follow-up"])
@pytest.mark.parametrize("how", ["same path", "link", "hard link"])
def test_nothing_works_if_both_are_the_same_file(cli, database, monkeypatch, command, how):
    claimed(database, LAMPS, "T-1")
    demo = database.path
    if how != "same path":
        demo = database.path.with_name("other-name.db")
        demo.symlink_to(database.path) if how == "link" else demo.hardlink_to(database.path)
    monkeypatch.setattr(review_cli, "DEMO_DATABASE", demo)
    before = content(database)
    assert cli(command) == 1 and "DATABASE_PATH is the demo database" in cli.err
    assert content(database) == before


@pytest.mark.parametrize("command", ["prepare-demo", "--demo list", "list"])
def test_same_path_is_noticed_before_the_file_exists(cli, tmp_path, monkeypatch, command):
    """Otherwise preparing the demo would create the normal database with sample data."""
    path = tmp_path / "new.db"
    cli.settings.database_path = path
    monkeypatch.setattr(review_cli, "DEMO_DATABASE", tmp_path / "x" / ".." / "new.db")
    assert cli(command) == 1 and "DATABASE_PATH is the demo database" in cli.err
    assert not path.exists()


@pytest.mark.parametrize("command", ["--demo list", "--demo show 2", "--demo decide 2", "prepare-demo --follow-up"])
def test_demo_must_be_prepared_first(cli, command):
    assert cli(command) == 1 and "Run: python -m app.review_cli prepare-demo" in cli.err
    assert not review_cli.DEMO_DATABASE.exists()


def test_default_paths_are_different():
    path = Settings(_env_file=None).database_path
    demo = PROJECT / "storage" / "review-demo.db"
    assert review_cli.DEMO_DATABASE == demo != path and isinstance(Database(demo), Database)
