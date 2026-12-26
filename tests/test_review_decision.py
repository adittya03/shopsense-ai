"""Tests for deciding human reviews.

Offline: only temporary databases are used, and no model. Reviews are opened by the real
executor, so these tests follow a ticket from its escalation to the saved decision.
"""

import json
import sqlite3
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import business_rules as rules
from app import review_decision
from app.database import DatabaseError
from app.review import format_review
from app.review_decision import (
    RefusalCode,
    ReviewRefusedError,
    ReviewSubmission,
    SubmittedDecision,
    decide_review,
)
from app.schemas import NewAction
from tests.test_agent_executor import (
    BOTH_ITEMS,
    CRITICAL,
    EARBUDS,
    LAMPS,
    NEHA,
    owned_by_one_customer,
    refund,
    run,
    sql,
    types,
)
from tests.test_agent_tools import TODAY, proposal
from tests.test_agent_workflow import FakeAgent, looks_up
from tests.test_database import (
    all_rows,
    as_older_version,
    fail,
    journal_mode,  # noqa: F401 (a fixture)
    together,
    watch_statements,
)
from tests.test_review import BUYER, LAMP_REPLACEMENT, UNCLEAR, claimed, exposed, opened, show

PROJECT = Path(review_decision.__file__).parent.parent
LATER = TODAY + timedelta(days=30)  # the time for reporting damage is over
SECRET = "SECRET 98765"


# --- Helpers ------------------------------------------------------------------


def yes(position=1, again=None, why="A photo arrived"):
    link = {"reconsiders_review_id": again, "reconsideration_reason": why} if again else {}
    return {"position": position, "decision": "approved", "reason": "Photo is clear", **link}


def no(position=1):
    return {"position": position, "decision": "rejected", "reason": "No photo"}


def by_hand(position=1, outcome="referred"):
    return {"position": position, "decision": "handled_manually", "outcome": outcome, "reason": "Called"}


def submission(database, review_id, *decisions, today=TODAY, **changes):
    """What a reviewer submits after looking at the review."""
    seen = show(database, review_id, today=today).fingerprint
    values = {"review_id": review_id, "reviewer_name": "Asha", "fingerprint": seen, "decisions": decisions}
    return ReviewSubmission(**values | changes)


def decide(database, review_id, *decisions, today=TODAY, **changes):
    return decide_review(
        submission(database, review_id, *decisions, today=today, **changes), database=database, today=today
    )


def assert_refused(database, code, submitted, today=TODAY):
    """Refused for this reason, and nothing at all is changed."""
    before = all_rows(database)
    with pytest.raises(ReviewRefusedError) as refused:
        decide_review(submitted, database=database, today=today)
    assert refused.value.code == code and all_rows(database) == before
    return str(refused.value)


def remedies(database):
    """What was recorded, apart from the sample data."""
    return [
        (a.action_type, a.order_id, a.sku, a.amount_inr, a.status)
        for a in database.list_actions()
        if a.action_type != "escalation" and a.order_id != "SS-1055"
    ]


@pytest.fixture
def one_customer(database):
    owned_by_one_customer(database)
    return database


# --- Every decision -----------------------------------------------------------


@pytest.mark.parametrize("claim, order_id, expected", [
    (BOTH_ITEMS, "SS-1056", [("refund", "HM-LMP-01", 3_598), ("refund", "EL-BUD-01", 2_499)]),  # over ₹5,000
    (LAMPS, "SS-1056", [("refund", "HM-LMP-01", 3_598)]),
    (LAMP_REPLACEMENT, "SS-1056", [("replacement", "HM-LMP-01", 0)]),
    (proposal("cancellation", "SS-1048", None), "SS-1048", [("cancellation", None, 1_599)]),
])  # fmt: skip
def test_approval_records_what_policy_calculates(database, claim, order_id, expected):
    review_id = claimed(database, claim, "T-1", order_id)
    assert remedies(database) == []
    result = decide(database, review_id, yes())
    assert remedies(database) == [(kind, order_id, sku, amount, "completed") for kind, sku, amount in expected]
    [stored] = result.view.proposals
    assert stored.stored.decision == "approved" and not result.already_decided
    assert stored.stored.approved_amount_inr == sum(amount for *_, amount in expected)
    assert result.view == show(database, review_id) and result.view.review.reviewer_name == "Asha"
    assert "Approved: ₹" in format_review(result.view)
    # The customer's data is deleted, and the escalation is done.
    assert NEHA not in exposed(result.view) and result.view.review.ticket_text is None
    assert {a.status for a in database.list_actions(ticket_id="T-1")} == {"completed"}
    if claim["action_type"] == "cancellation":
        assert database.get_order(order_id).status == "cancelled"


@pytest.mark.parametrize("decision", [no(), by_hand(), by_hand(outcome="no_remedy"), by_hand(outcome="settled_outside")])
def test_any_other_decision_records_no_action(database, decision):
    review_id = claimed(database, LAMPS, "T-1")
    seen = show(database, review_id).fingerprint
    [item] = decide(database, review_id, decision).view.proposals
    assert (item.stored.decision, item.stored.outcome, item.stored.reason) == (
        decision["decision"], decision.get("outcome"), decision["reason"],
    )  # fmt: skip
    assert remedies(database) == [] and database.get_review(review_id).fingerprint == seen


def test_each_proposal_gets_its_own_decision(one_customer):
    claims = [LAMPS, proposal(), EARBUDS]
    agent = FakeAgent(looks_up("SS-1056"), looks_up("SS-1042"), proposals=claims, decision="escalate")
    review_id = opened(one_customer, [], "SS-1056", "SS-1042", email=BUYER, agent=agent)
    view = decide(one_customer, review_id, no(2), by_hand(3), yes(1)).view  # in any order
    assert [p.stored.decision for p in view.proposals] == ["approved", "rejected", "handled_manually"]
    assert remedies(one_customer) == [("refund", "SS-1056", "HM-LMP-01", 3_598, "completed")]


@pytest.mark.parametrize("outcome", ["referred", "no_remedy", "settled_outside"])
def test_review_without_proposals_gets_one_outcome(database, outcome):
    review_id = opened(database, [], "SS-1042", triage=CRITICAL)
    view = decide(database, review_id, outcome=outcome, reason="Safety team informed").view
    assert (view.review.outcome, view.review.reason) == (outcome, "Safety team informed")
    assert remedies(database) == []


# --- What a reviewer can submit -----------------------------------------------

VALID = {"review_id": 2, "reviewer_name": "Asha", "fingerprint": "0" * 64}


@pytest.mark.parametrize("field", ["amount_inr", "approved_amount_inr", "actions", "items", "order_id", "sku", "affected_skus"])
def test_reviewer_cannot_give_an_amount_item_or_action(field):
    assert ReviewSubmission(**VALID, decisions=[yes()])
    with pytest.raises(ValidationError, match="Extra inputs"):
        ReviewSubmission(**VALID, decisions=[yes() | {field: 1}])
    with pytest.raises(ValidationError, match="Extra inputs"):
        ReviewSubmission(**VALID, decisions=[yes()], **{field: 1})


@pytest.mark.parametrize("decision", [
    yes() | {"decision": "pending"},
    {"position": 1, "reason": "No decision"},
    *(yes() | {"reason": text} for text in ("", " \n", "...", "\u200b", None)),
    *(no() | {"reason": text} for text in ("", " ")),
    by_hand() | {"outcome": None},
    no() | {"outcome": "referred"},
    yes() | {"reconsiders_review_id": 2},
    yes() | {"reconsideration_reason": "A photo arrived"},
    *(yes(again=2, why=text) for text in ("", "\t", "!!")),
    no() | {"reconsiders_review_id": 2, "reconsideration_reason": "A photo arrived"},
], ids=str)  # fmt: skip
def test_incomplete_or_contradictory_decision_is_invalid(decision):
    with pytest.raises(ValidationError):
        SubmittedDecision(**decision)


@pytest.mark.parametrize("changes", [
    {},  # nothing is decided
    {"decisions": [yes(), no()]},  # both about proposal 1
    {"decisions": [no()], "outcome": "referred", "reason": "x"},
    {"outcome": "referred"},
    {"decisions": [no()], "reviewer_name": " "},
    {"decisions": [no()], "fingerprint": "x"},
], ids=str)  # fmt: skip
def test_incomplete_or_contradictory_submission_is_invalid(changes):
    with pytest.raises(ValidationError):
        ReviewSubmission(**VALID | changes)


def test_every_proposal_needs_an_explicit_decision(one_customer):
    two = opened(one_customer, [BOTH_ITEMS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    none = opened(one_customer, [], "SS-1059", ticket_id="T-2", email=BUYER, triage=CRITICAL)
    for given in ([yes(1)], [no(2)], [yes(1), no(3)], [yes(1), no(2), no(3)]):
        message = assert_refused(one_customer, "wrong_proposals", submission(one_customer, two, *given))
        assert "exactly one decision for each of its proposals: 1, 2" in message
    whole = {"outcome": "no_remedy", "reason": "One answer for all"}
    assert_refused(one_customer, "wrong_proposals", submission(one_customer, two, **whole))
    assert_refused(one_customer, "wrong_proposals", submission(one_customer, none, no()))


def test_unknown_review(database):
    assert_refused(database, "not_found", ReviewSubmission(**VALID | {"review_id": 99}, decisions=[no()]))


# --- What an approval needs ---------------------------------------------------


def with_unsound_evidence(database):
    return opened(database, [BOTH_ITEMS], "SS-1056", agent=FakeAgent(proposals=[BOTH_ITEMS]))


def with_completed_remedy(database):
    database.record_action(refund("HM-LMP-01", 3_598, "SS-1056", "T-0"))
    return claimed(database, LAMPS | {"reason": "safety"}, "T-1")


def with_unclear_order(database):
    return opened(database, [UNCLEAR], "SS-1056")


def settled_before(database):
    decide(database, claimed(database, LAMPS, "T-0"), by_hand(outcome="settled_outside"))
    return claimed(database, LAMPS, "T-1")


def rejected_in_a_newer_review(database):
    older = claimed(database, LAMPS, "T-1")
    decide(database, claimed(database, LAMPS, "T-2"), no())
    return older


@pytest.mark.parametrize("make, today, blocker", [
    (with_unsound_evidence, TODAY, "evidence_problems"),
    (with_completed_remedy, TODAY, "already_completed"),
    (with_unclear_order, TODAY, "order_not_confirmed"),
    (settled_before, TODAY, "settled_outside"),
    (rejected_in_a_newer_review, TODAY, "decided_in_newer_review"),
    (lambda db: claimed(db, LAMPS, "T-1"), LATER, "prohibited"),
    (lambda db: claimed(db, LAMPS | {"reason": "safety"}, "T-1"), TODAY, "other_objection"),
])  # fmt: skip
def test_final_blocker_cannot_be_approved(database, make, today, blocker):
    """Also not by reconsidering. Every other decision is still possible."""
    review_id = make(database)
    for again in (None, 2):
        submitted = submission(database, review_id, yes(again=again), today=today)
        assert blocker in assert_refused(database, "blocked", submitted, today)
    assert decide(database, review_id, no(), today=today).view.review.closed_at


def test_policy_is_asked_again_at_the_moment_of_the_decision(database, monkeypatch):
    """The reviewer saw a permitted proposal. Even with the right fingerprint, that is not enough."""
    review_id = claimed(database, LAMPS, "T-1")
    assert show(database, review_id).proposals[0].could_be_approved
    submitted = submission(database, review_id, yes()).model_copy(
        update={"fingerprint": show(database, review_id, today=LATER).fingerprint}
    )
    assert "prohibited" in assert_refused(database, "blocked", submitted, LATER)


def test_two_remedies_for_one_item_cannot_both_be_approved(database):
    agent = FakeAgent(looks_up("SS-1056"), proposals=[LAMPS, LAMP_REPLACEMENT], decision="escalate")
    review_id = opened(database, [], "SS-1056", agent=agent)
    message = assert_refused(database, "conflict", submission(database, review_id, yes(1), yes(2)))
    assert "Proposals 1 and 2 exclude each other" in message
    decide(database, review_id, yes(2), no(1))
    assert remedies(database) == [("replacement", "SS-1056", "HM-LMP-01", 0, "completed")]


@pytest.mark.parametrize("claim, returned, is_over", [
    (LAMPS, 2_499, False),  # together exactly what the order cost
    (LAMPS, 2_500, True),
    (LAMP_REPLACEMENT, 2_499, False),
    (LAMP_REPLACEMENT, 2_500, True),  # the goods count with their price
])  # fmt: skip
def test_order_never_returns_more_than_it_cost(database, claim, returned, is_over):
    database.record_action(refund("EL-BUD-01", returned, "SS-1056", "T-0"))
    submitted = submission(database, claimed(database, claim, "T-1"), yes())
    if is_over:
        message = assert_refused(database, "over_order_value", submitted)
        assert "₹6,098" in message and "₹6,097" in message
    else:
        assert decide_review(submitted, database=database, today=TODAY)


def test_earlier_replacement_counts_with_its_price(database):
    database.record_action(
        NewAction(ticket_id="T-0", action_type="replacement", order_id="SS-1056", sku="HM-LMP-01", reason="x")
    )
    review_id = claimed(database, EARBUDS, "T-1")
    sql("UPDATE order_items SET unit_price_inr = 1 WHERE sku = 'EL-BUD-01'")(database)
    assert decide(database, review_id, yes())  # 3,598 + 1 is exactly the price of the order
    assert database.total_returned_inr("SS-1056") == 1


# --- Stale reviews ------------------------------------------------------------


@pytest.mark.parametrize("change", [
    sql("UPDATE order_items SET unit_price_inr = 1 WHERE sku = 'HM-LMP-01'"),
    sql("UPDATE orders SET customer_email = 'new@example.com' WHERE order_id = 'SS-1056'"),
    lambda db: decide(db, claimed(db, EARBUDS, "T-5"), yes()),
    lambda db: decide(db, claimed(db, LAMPS, "T-5"), no()),
    lambda db: decide(db, opened(db, [], "SS-1056", ticket_id="T-5", triage=CRITICAL), outcome="referred", reason="x"),
], ids=["price", "owner", "other item refunded", "rejected elsewhere", "order decided elsewhere"])  # fmt: skip
@pytest.mark.parametrize("decision", [yes(), no(), by_hand()], ids=["approve", "reject", "manual"])
def test_review_that_changed_must_be_looked_at_again(database, change, decision):
    review_id = claimed(database, LAMPS, "T-1")
    submitted = submission(database, review_id, decision)
    change(database)
    assert "Look at it again" in assert_refused(database, "stale", submitted)
    assert decide(database, review_id, no()).view.review.closed_at  # after looking again


def test_other_ways_to_be_stale(database, monkeypatch):
    review_id = claimed(database, LAMPS, "T-1")
    submitted = submission(database, review_id, yes())
    assert_refused(database, "stale", submitted, LATER)  # a rule depends on the date
    assert_refused(database, "stale", submitted.model_copy(update={"fingerprint": "0" * 64}))  # invented
    monkeypatch.setattr(rules, "REFUND_AUTO_APPROVE_LIMIT_INR", 1)  # a business rule changed
    assert_refused(database, "stale", submitted)


def test_fingerprint_of_another_review_does_not_fit(database):
    first, second = claimed(database, LAMPS, "T-1"), claimed(database, LAMPS, "T-2")
    assert_refused(database, "stale", submission(database, first, yes()).model_copy(update={"review_id": second}))


# --- Reconsidering ------------------------------------------------------------


@pytest.mark.parametrize("before", [no(), by_hand(), by_hand(outcome="no_remedy")], ids=["rejected", "referred", "no remedy"])
def test_whole_story_of_a_reconsidered_decision(database, before):
    """Decided against, asked again, reconsidered, recorded once. Both decisions stay."""
    first = claimed(database, LAMPS, "T-1")
    decide(database, first, before)
    audit = database.get_review(first)
    # Policy allows it, but the automatic path does not go against a person.
    assert types(run(database, "T-2", [LAMPS], "SS-1056")) == ["escalation"] and remedies(database) == []
    [second] = [r.review_id for r in database.list_open_reviews()]
    [item] = show(database, second).proposals
    assert item.needs_reconsideration and not item.could_be_approved

    message = assert_refused(database, "reconsideration", submission(database, second, yes()))
    assert f"reconsidering review {first}" in message
    for wrong in (second, 1, 99):
        assert_refused(database, "reconsideration", submission(database, second, yes(again=wrong)))
    [item] = decide(database, second, yes(again=first)).view.proposals
    assert (item.stored.reconsiders_review_id, item.stored.reconsideration_reason) == (first, "A photo arrived")
    assert remedies(database) == [("refund", "SS-1056", "HM-LMP-01", 3_598, "completed")]
    assert database.get_review(first) == audit

    assert types(run(database, "T-3", [LAMPS], "SS-1056")) == [] and len(remedies(database)) == 1


def test_only_the_latest_decision_can_be_reconsidered(database):
    first, second = claimed(database, LAMPS, "T-1"), claimed(database, LAMPS, "T-2")
    decide(database, first, no())
    decide(database, second, by_hand())
    third = claimed(database, LAMPS, "T-3")
    assert_refused(database, "reconsideration", submission(database, third, yes(again=first)))
    assert decide(database, third, yes(again=second))


def test_nothing_to_reconsider(database):
    decide(database, claimed(database, EARBUDS, "T-1"), no())  # about another item
    review_id = claimed(database, LAMPS, "T-2")
    assert "no earlier decision" in assert_refused(database, "reconsideration", submission(database, review_id, yes(again=2)))
    assert decide(database, review_id, yes())


# --- Repeated and simultaneous submissions ------------------------------------


def test_the_same_submission_again_gives_the_saved_result(one_customer):
    review_id = opened(one_customer, [BOTH_ITEMS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    submitted = submission(one_customer, review_id, yes(1), no(2))
    first = decide_review(submitted, database=one_customer, today=TODAY)
    rows = all_rows(one_customer)
    turned = submitted.model_copy(update={"decisions": submitted.decisions[::-1]})
    for again in (submitted, turned):
        repeated = decide_review(again, database=one_customer, today=LATER)  # also on another day
        assert repeated.already_decided and repeated.view == first.view
    assert all_rows(one_customer) == rows


@pytest.mark.parametrize("changes", [
    {"reviewer_name": "Ravi"}, {"fingerprint": "0" * 64}, {"decisions": [no()]}, {"decisions": [by_hand()]},
    {"decisions": [yes() | {"reason": "Other words"}]}, {"decisions": [yes(again=1)]}, {"decisions": [yes(), no(2)]},
    {"decisions": [], "outcome": "referred", "reason": "x"},
], ids=str)  # fmt: skip
def test_another_submission_for_a_closed_review_is_refused(database, changes):
    review_id = claimed(database, LAMPS, "T-1")
    submitted = submission(database, review_id, yes())
    decide_review(submitted, database=database, today=TODAY)
    other = ReviewSubmission(**submitted.model_dump() | changes)
    message = assert_refused(database, "already_closed", other)
    assert "already closed with another decision. This one was not saved." in message


def test_repeated_outcome_of_a_review_without_proposals(database):
    review_id = opened(database, [], "SS-1042", triage=CRITICAL)
    submitted = submission(database, review_id, outcome="referred", reason="Informed")
    decide_review(submitted, database=database, today=TODAY)
    assert decide_review(submitted, database=database, today=TODAY).already_decided
    assert_refused(database, "already_closed", ReviewSubmission(**submitted.model_dump() | {"outcome": "no_remedy"}))


def attempt(database, submitted):
    def call():
        try:
            return decide_review(submitted, database=database, today=TODAY)
        except ReviewRefusedError as refusal:
            return refusal

    return call


@pytest.mark.parametrize("round_", range(3))
def test_several_reviewers_at_the_same_time(database, journal_mode, round_):  # noqa: F811
    """One decides. The same submission gets the same result, and the others are told."""
    review_id = claimed(database, LAMPS, "T-1")
    asha = submission(database, review_id, yes())
    others = [submission(database, review_id, d, reviewer_name=n) for d, n in ((no(), "Ravi"), (yes(), "Meera"))]
    results = together(*(attempt(database, s) for s in (asha, asha, *others)))
    [decided] = [r for r in results if not isinstance(r, Exception) and not r.already_decided]
    for result in results:
        if isinstance(result, Exception):
            assert result.code == RefusalCode.ALREADY_CLOSED
        else:
            assert result.view == decided.view
    stored = decided.view.review
    assert len(remedies(database)) == (stored.reviewer_name != "Ravi")
    assert sum(isinstance(r, Exception) for r in results) == (2 if stored.reviewer_name == "Asha" else 3)


def test_two_reviews_of_one_item_at_the_same_time(database, journal_mode):  # noqa: F811
    """The second approval no longer fits what its reviewer saw."""
    ids = [claimed(database, LAMPS, ticket_id) for ticket_id in ("T-1", "T-2")]
    results = together(*(attempt(database, submission(database, i, yes())) for i in ids))
    [refusal] = [r for r in results if isinstance(r, Exception)]
    assert refusal.code == RefusalCode.STALE
    assert len(remedies(database)) == 1 and len(database.list_open_reviews()) == 1


# --- Nothing is saved in part -------------------------------------------------

WRITES = 7  # BEGIN, the link, the action, the decision, the review, its escalation, COMMIT


def test_number_of_statements_that_write(database, monkeypatch):
    submitted = submission(database, claimed(database, LAMPS, "T-1"), yes())
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", watch_statements(fail, WRITES))
        with pytest.raises(DatabaseError):
            decide_review(submitted, database=database, today=TODAY)
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", watch_statements(fail, WRITES + 1))
        assert decide_review(submitted, database=database, today=TODAY)


@pytest.mark.parametrize("statements", range(1, WRITES + 1))
def test_failure_at_any_step_changes_nothing(database, monkeypatch, caplog, statements):
    submitted = submission(database, claimed(database, LAMPS, "T-1"), yes())
    before = all_rows(database)
    caplog.set_level("INFO")
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", watch_statements(fail, statements))
        with pytest.raises(DatabaseError, match="disk I/O error"):
            decide_review(submitted, database=database, today=TODAY)
    assert all_rows(database) == before and "decided" not in caplog.text
    assert not decide_review(submitted, database=database, today=TODAY).already_decided


def test_failure_after_saving_but_before_the_end_changes_nothing(database, monkeypatch):
    submitted = submission(database, claimed(database, LAMPS, "T-1"), yes())
    before = all_rows(database)
    monkeypatch.setattr(review_decision, "DecisionResult", lambda **kwargs: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        decide_review(submitted, database=database, today=TODAY)
    assert all_rows(database) == before


@pytest.mark.parametrize("decision", [yes(), no()], ids=["approve", "reject"])
def test_database_without_all_protections_is_refused(database, decision):
    """As before "--upgrade" has been run."""
    submitted = submission(database, claimed(database, LAMPS, "T-1"), decision)
    as_older_version(database, 33)
    before = all_rows(database)
    with pytest.raises(DatabaseError, match="--upgrade"):
        decide_review(submitted, database=database, today=TODAY)
    assert all_rows(database) == before
    database.upgrade()
    assert decide_review(submitted, database=database, today=TODAY)


# --- Privacy, and separate from the agent -------------------------------------


def test_logs_and_messages_contain_no_personal_data_or_reasons(database, caplog):
    first = claimed(database, LAMPS, "T-1")
    caplog.set_level("DEBUG")
    caplog.clear()
    told = {"reviewer_name": f"Asha {SECRET}"}
    decide(database, first, no() | {"reason": SECRET}, **told)
    messages = [assert_refused(database, "already_closed", submission(database, first, yes(), fingerprint="0" * 64, **told))]
    second = claimed(database, LAMPS, "T-2")
    messages += [
        assert_refused(database, "reconsideration", submission(database, second, yes() | {"reason": SECRET}, **told)),
        assert_refused(database, "stale", submission(database, second, yes(again=first, why=SECRET), fingerprint="0" * 64, **told)),
        assert_refused(database, "wrong_proposals", submission(database, second, no(2) | {"reason": SECRET}, **told)),
    ]
    decide(database, second, yes(again=first, why=SECRET), **told)
    about_reviews = [r.getMessage() for r in caplog.records if r.name == "app.review_decision"]
    assert about_reviews == [
        f"Review {first}: decided",
        f"Review {first}: refused (already_closed)",
        f"Review {second}: refused (reconsideration)",
        f"Review {second}: refused (stale)",
        f"Review {second}: refused (wrong_proposals)",
        f"Review {second}: decided",
    ]
    for word in (SECRET, "98765", "Asha", NEHA, "please help"):
        assert word not in caplog.text and not any(word in message for message in messages)


def test_agent_cannot_decide_a_review():
    """No module of the agent, triage or retrieval names it, and running the agent never loads it."""
    app = PROJECT / "app"
    paths = [path for part in ("agent", "triage", "rag") for path in (app / part).rglob("*.py")]
    assert len(paths) > 10
    for path in [*paths, app / "llm.py", app / "review.py", app / "database.py", app / "decision_history.py"]:
        source = path.read_text(encoding="utf-8")
        assert "app.review_decision" not in source and "import review_decision" not in source, path
        assert "decide_review" not in source, path
    program = "import sys, app.agent.workflow, app.agent.executor, app.agent.tools; print('app.review_decision' in sys.modules)"
    loaded = subprocess.run([sys.executable, "-B", "-c", program], cwd=PROJECT, capture_output=True, text=True, check=True)
    assert loaded.stdout.strip() == "False"


def test_deciding_needs_no_model_and_no_network():
    program = "import sys, json, app.review_decision; print(json.dumps(sorted(sys.modules)))"
    loaded = subprocess.run([sys.executable, "-B", "-c", program], cwd=PROJECT, capture_output=True, text=True, check=True)
    names = set(json.loads(loaded.stdout))
    assert not {"app.llm", "app.triage", "app.agent.agent", "app.agent.executor", "openai", "langchain", "httpx", "requests"} & names
