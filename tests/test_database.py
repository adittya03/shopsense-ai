import multiprocessing
import os
import re
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing, contextmanager
from pathlib import Path

import pytest
from pydantic import ValidationError

import app.database as storage
from app.database import (
    Database,
    DatabaseError,
    DuplicateActionError,
    InvalidActionError,
    InvalidReviewError,
)
from app.decision_history import decisions_against, earlier_decisions
from app.sample_data import load_orders, load_prior_actions
from app.schemas import (
    ActionStatus,
    ActionType,
    NewAction,
    NewReview,
    NewReviewAction,
    OrderStatus,
    ProposalDecision,
    ReviewClosing,
    ReviewDecision,
)


def action(kind, order_id="SS-1042", sku="HM-LMP-01", amount=0, ticket_id="T-1"):
    return NewAction(
        ticket_id=ticket_id, action_type=kind, order_id=order_id, sku=sku, amount_inr=amount, reason="test"
    )


def test_every_order_is_stored_and_read_back_unchanged(database):
    for order in load_orders():
        assert database.get_order(order.order_id) == order


def test_lookup_accepts_other_id_formats(database):
    assert database.get_order("ss1042").order_id == "SS-1042"


@pytest.mark.parametrize("order_id", ["SS-9999", "", "'; DROP TABLE orders; --"])
def test_unknown_order_returns_none(database, order_id):
    assert database.get_order(order_id) is None
    assert database.get_order("SS-1042") is not None


def test_refund_is_recorded(database):
    record = database.record_action(action(ActionType.REFUND, amount=1799))
    assert record.status == ActionStatus.COMPLETED
    assert database.list_actions(ticket_id="T-1") == [record]
    assert database.total_returned_inr("SS-1042") == 1799


@pytest.mark.parametrize("second", [ActionType.REFUND, ActionType.REPLACEMENT, ActionType.RETURN_PICKUP])
def test_an_item_can_have_only_one_outcome(database, second):
    database.record_action(action(ActionType.REFUND, amount=1799))
    with pytest.raises(DuplicateActionError):
        database.record_action(action(second, amount=1799 if second == ActionType.REFUND else 0))
    assert len(database.list_actions(order_id="SS-1042")) == 1


def test_simultaneous_refunds_pay_out_once(database):
    def attempt(_):
        try:
            database.record_action(action(ActionType.REFUND, amount=1799))
            return "paid"
        except DuplicateActionError:
            return "blocked"

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(8)))
    assert results.count("paid") == 1
    assert database.total_returned_inr("SS-1042") == 1799


def test_different_items_in_one_order_can_each_be_refunded(database):
    database.record_action(action(ActionType.REFUND, "SS-1056", "HM-LMP-01", 3598))
    database.record_action(action(ActionType.REFUND, "SS-1056", "EL-BUD-01", 2499))
    assert database.total_returned_inr("SS-1056") == 6097


def test_earlier_refund_is_seeded(database):
    assert database.total_returned_inr("SS-1055") == 3499


def test_cancellation_updates_the_order_and_cannot_repeat(database):
    cancel = action(ActionType.CANCELLATION, "SS-1048", None, 1599)
    database.record_action(cancel)
    assert database.get_order("SS-1048").status == OrderStatus.CANCELLED
    with pytest.raises(InvalidActionError):
        database.record_action(cancel)
    assert database.total_returned_inr("SS-1048") == 1599


def test_dispatched_order_cannot_be_cancelled(database):
    with pytest.raises(InvalidActionError):
        database.record_action(action(ActionType.CANCELLATION, "SS-1049", None))
    assert database.get_order("SS-1049").status == OrderStatus.SHIPPED
    assert database.list_actions(order_id="SS-1049") == []


@pytest.mark.parametrize("order_id, sku", [("SS-9999", "HM-LMP-01"), ("SS-1042", "EL-BUD-01")])
def test_action_on_missing_order_or_item_is_rejected(database, order_id, sku):
    with pytest.raises(InvalidActionError):
        database.record_action(action(ActionType.REFUND, order_id, sku, 100))


def test_escalation_waits_for_review(database):
    record = database.record_action(action(ActionType.ESCALATION, None, None))
    assert record.status == ActionStatus.PENDING_REVIEW


def test_reset_restores_the_original_data(database):
    database.record_action(action(ActionType.CANCELLATION, "SS-1048", None))
    database.reset(load_orders(), load_prior_actions())
    assert database.get_order("SS-1048").status == OrderStatus.PROCESSING
    assert len(database.list_actions()) == 1


def test_missing_database_gives_setup_instructions(tmp_path):
    with pytest.raises(DatabaseError, match="app.database --reset"):
        Database(tmp_path / "empty.db").get_order("SS-1042")
    with pytest.raises(DatabaseError, match="Cannot open"):
        Database(tmp_path / "no" / "folder.db").get_order("SS-1042")


# --- Foreign keys -------------------------------------------------------------
#
# SQLite ignores foreign keys unless each connection switches them on.


def run_sql(database, statement, *values):
    """Change the database directly, as faulty code might."""
    with database._connect() as connection:
        return connection.execute(statement, values).fetchall()


def test_every_connection_switches_on_foreign_keys_first(database, monkeypatch):
    connect, statements = sqlite3.connect, []

    def watched(*args, **kwargs):
        connection = connect(*args, **kwargs)
        statements.append([])
        connection.set_trace_callback(statements[-1].append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", watched)
    database.get_order("SS-1042")
    database.list_actions()
    database.total_returned_inr("SS-1042")
    escalation = database.record_action(action("escalation", sku=None))
    database.save_review(review(escalation))
    database.get_review(escalation.action_id)
    database.list_open_reviews()
    database.list_escalations_without_review()
    with database.transaction() as tx:
        tx.list_actions()
    monkeypatch.setattr(storage, "_expected_review_schema", dict)  # it uses a database in memory
    database.upgrade()
    database.reset(load_orders(), [])
    assert len(statements) == 11
    assert all(first == "PRAGMA foreign_keys = ON" for first, *_ in statements)


def test_foreign_keys_stay_on_in_a_transaction(database):
    with database.transaction() as tx:
        assert run_sql(tx, "PRAGMA foreign_keys")[0][0] == 1
        run_sql(tx, "PRAGMA foreign_keys = OFF")  # SQLite ignores this inside a transaction
        assert run_sql(tx, "PRAGMA foreign_keys")[0][0] == 1


ITEM = "INSERT INTO order_items VALUES (?, 'X', 'X', 'x', 1, 1, 1)"
ACTION = """INSERT INTO actions (ticket_id, action_type, order_id, sku, amount_inr, reason, status, created_at)
            VALUES ('T', 'refund', ?, ?, 1, 'x', 'completed', 'x')"""
REVIEW_ORDER = "INSERT INTO review_orders VALUES (?, ?, 'whole_ticket')"
REVIEW_ACTION = """INSERT INTO review_actions (review_id, position, order_id, affected_skus, proposal)
                   VALUES (?, 9, ?, '[]', '{}')"""


@pytest.mark.parametrize(
    "statement, values",
    [
        (ITEM, ["SS-9999"]),
        (ACTION, ["SS-9999", None]),
        (ACTION, ["SS-1059", "NO-SUCH-ITEM"]),  # an order that is not under review
        (REVIEW_ORDER, [999, "SS-1043"]),
        (REVIEW_ORDER, [2, "SS-9999"]),
        (REVIEW_ACTION, [999, "SS-1042"]),
        (REVIEW_ACTION, [2, "SS-9999"]),
        ("DELETE FROM orders WHERE order_id = ?", ["SS-1042"]),
    ],
)
def test_invalid_references_are_rejected(open_review, statement, values):
    database, saved = open_review
    assert saved.review_id == 2
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        run_sql(database, statement, *values)


def test_a_review_of_a_missing_action_is_rejected_by_the_foreign_key_alone(open_review):
    """A trigger refuses it first, so the trigger is removed to test the key itself."""
    database, _ = open_review
    run_sql(database, "DROP TRIGGER review_starts_from_an_open_escalation")
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        run_sql(database, NEW_REVIEW, 999, "T-9")


def test_an_action_in_use_cannot_be_deleted_by_the_foreign_key_alone(open_review):
    database, _ = open_review
    with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted"):
        run_sql(database, "DELETE FROM actions WHERE action_id = 2")
    run_sql(database, "DROP TRIGGER action_cannot_be_deleted")
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        run_sql(database, "DELETE FROM actions WHERE action_id = 2")


def test_a_review_in_use_cannot_be_deleted_by_the_foreign_key_alone(open_review):
    database, _ = open_review
    run_sql(database, "DROP TRIGGER review_cannot_be_deleted")
    with pytest.raises(sqlite3.IntegrityError, match="FOREIGN KEY"):
        run_sql(database, "DELETE FROM reviews")


# --- Saving and reading reviews -----------------------------------------------

NEW_REVIEW = """INSERT INTO reviews (review_id, ticket_id, opened_because, evidence_problems,
                unmatched_order_ids, customer_email, ticket_text)
                VALUES (?, ?, 'x', '[]', '[]', 'e@example.com', 'text')"""
PROPOSAL = {"action_type": "refund", "order_id": "ss1042", "items": [{"sku": "HM-LMP-01", "quantity": None}]}


def review(escalation, **changes):
    """A review that protects SS-1042 and proposes one refund."""
    values = {
        "review_id": escalation.action_id,
        "ticket_id": escalation.ticket_id,
        "opened_because": "action_needs_review",
        "customer_email": "Priya@Example.com",
        "ticket_text": "मेरा lamp टूटा है – ₹1,799 'refund'; please",
        "orders": [{"order_id": "SS-1042", "reason": "action_needs_approval"}],
        "actions": [{"order_id": "SS-1042", "affected_skus": ["HM-LMP-01"], "proposal": PROPOSAL}],
    }
    return NewReview(**values | changes)


def escalate(database, ticket_id="T-1", order_id=None):
    return database.record_action(action("escalation", order_id, None, ticket_id=ticket_id))


@pytest.fixture
def open_review(database):
    """A database with review 2, which is open and has one undecided action."""
    return database, database.save_review(review(escalate(database)))


CLOSED_AT = "2026-12-26T00:00:00+00:00"


def close(database, review_id, **changes):
    """Close a review directly. The real closing is a later stage."""
    values = {
        "closed_at": CLOSED_AT,
        "reviewer_name": "Asha",
        "fingerprint": "abc",
        "customer_email": None,
        "ticket_text": None,
    } | changes
    columns = ", ".join(f"{name} = ?" for name in values)
    run_sql(database, f"UPDATE reviews SET {columns} WHERE review_id = ?", *values.values(), review_id)


def decide(database, position=1, **values):
    columns = ", ".join(f"{name} = ?" for name in values)
    run_sql(database, f"UPDATE review_actions SET {columns} WHERE position = ?", *values.values(), position)


REJECT = {"decision": "rejected", "reason": "No photo"}
APPROVE = {"decision": "approved", "reason": "Checked", "recorded_action_ids": "[3]", "approved_amount_inr": 1799}
MANUAL = {"decision": "handled_manually", "reason": "Called", "outcome": "referred"}


def approval(action_id, review_id=2, position=1, *, amount=1799, order_id="SS-1042", ticket_id="T-1", sku="HM-LMP-01", **more):
    """The steps of one approval, in the only order that the database accepts."""
    link = "INSERT INTO review_records VALUES (?, ?, ?, 'approved', ?)"
    record = """INSERT INTO actions VALUES (?, ?, 'refund', ?, ?, ?, 'x', 'completed', ?)"""
    decided = APPROVE | {"recorded_action_ids": f"[{action_id}]", "approved_amount_inr": amount} | more
    columns = ", ".join(f"{name} = ?" for name in decided)
    decision = f"UPDATE review_actions SET {columns} WHERE review_id = ? AND position = ?"
    return [
        lambda tx: run_sql(tx, link, action_id, review_id, position, CLOSED_AT),
        lambda tx: run_sql(tx, record, action_id, ticket_id, order_id, sku, amount, CLOSED_AT),
        lambda tx: run_sql(tx, decision, *decided.values(), review_id, position),
    ]


def finishing(review_id=2):
    """The last steps of every decision: close the review, then complete its escalation."""
    done = "UPDATE actions SET status = 'completed' WHERE action_id = ?"
    return [lambda tx: close(tx, review_id), lambda tx: run_sql(tx, done, review_id)]


def carry_out(database, steps):
    with database.transaction() as tx:
        for step in steps:
            step(tx)


def version_of(parts):
    return int(parts >= FOURTH_PARTS)


def as_older_version(database, parts=16):
    """Take away what later versions of the upgrade added, to test the older rules alone."""
    later = list(storage._expected_review_schema())[parts:]
    with closing(sqlite3.connect(database.path)) as connection:
        kinds = dict(connection.execute("SELECT name, type FROM sqlite_master").fetchall())
        for kind in ("trigger", "index", "table"):
            for name in reversed(later):
                if kinds[name] == kind:
                    connection.execute(f"DROP {kind} {name}")
        connection.execute(f"PRAGMA user_version = {version_of(parts)}")
        connection.commit()
    return database


def test_review_is_read_back_as_it_was_saved(database):
    new = review(
        escalate(database),
        evidence_problems=["The agent never looked up SS-1042."],
        unmatched_order_ids=["SS-9999"],
        orders=[
            {"order_id": "SS-1056", "reason": "order_unclear"},
            {"order_id": "SS-1042", "reason": "action_needs_approval"},
        ],
        actions=[
            {"order_id": "SS-1056", "affected_skus": ["HM-LMP-01", "EL-BUD-01"], "proposal": PROPOSAL},
            {"proposal": {"action_type": "refund", "order_id": None}},
        ],
    )
    saved = database.save_review(new)
    assert saved == database.get_review(new.review_id)
    assert saved.model_dump(include=set(NewReview.model_fields) - {"actions"}) == new.model_dump(exclude={"actions"})
    assert [NewReviewAction(**a.model_dump(include=set(NewReviewAction.model_fields))) for a in saved.actions] == new.actions
    assert [a.position for a in saved.actions] == [1, 2]
    for a in saved.actions:
        assert (a.decision, a.reason, a.outcome) == (ReviewDecision.PENDING, None, None)
        assert (a.approved_amount_inr, a.recorded_action_ids, a.reconsiders_review_id) == (0, [], None)
    assert (saved.reviewer_name, saved.closed_at, saved.fingerprint, saved.outcome) == (None,) * 4


def test_unknown_review_is_none(database):
    assert database.get_review(99) is None and database.list_open_reviews() == []


def test_critical_ticket_without_proposals_protects_several_orders(database):
    orders = [{"order_id": i, "reason": "whole_ticket"} for i in ("SS-1042", "SS-1059")]
    saved = database.save_review(review(escalate(database), orders=orders, actions=[]))
    assert saved.actions == []
    assert database.list_open_reviews(order_id="SS-1042") == database.list_open_reviews(order_id="ss1059") == [saved]
    assert database.list_open_reviews(order_id="SS-1056") == []


def test_only_protected_orders_are_blocked(database):
    """SS-1059 is only proposed, and SS-9999 is only written in the ticket."""
    fine = {"order_id": "SS-1059", "proposal": PROPOSAL}
    saved = database.save_review(review(escalate(database), actions=[fine], unmatched_order_ids=["SS-9999"]))
    assert database.list_open_reviews(order_id="SS-1042") == [saved]
    assert database.list_open_reviews(order_id="SS-1059") == database.list_open_reviews(order_id="SS-9999") == []


def test_order_is_released_when_every_review_of_it_is_closed(database):
    first, second = (database.save_review(review(escalate(database, t), actions=[])) for t in ("T-1", "T-2"))
    assert database.list_open_reviews(order_id="SS-1042") == [first, second]
    close(database, first.review_id, outcome="referred", reason="Sent to the safety team")
    assert database.list_open_reviews(order_id="SS-1042") == [second]
    close(database, second.review_id, outcome="no_remedy", reason="Nothing found")
    assert database.list_open_reviews() == []
    closed = database.get_review(first.review_id)
    assert closed.orders == first.orders  # kept as history
    assert (closed.customer_email, closed.ticket_text, closed.reviewer_name) == (None, None, "Asha")


def test_decided_actions_are_read_back(open_review):
    database, saved = open_review
    carry_out(database, [*approval(3), *finishing()])
    [decided] = database.get_review(saved.review_id).actions
    assert (decided.decision, decided.recorded_action_ids, decided.approved_amount_inr) == ("approved", [3], 1799)


def test_review_is_saved_completely_or_not_at_all(database):
    escalation = escalate(database)
    last_is_wrong = [{"order_id": "SS-1042", "proposal": PROPOSAL}, {"order_id": "SS-9999", "proposal": PROPOSAL}]
    with pytest.raises(InvalidReviewError, match="FOREIGN KEY"):
        database.save_review(review(escalation, actions=last_is_wrong))
    for table in ("reviews", "review_orders", "review_actions"):
        assert run_sql(database, f"SELECT * FROM {table}") == []


def test_escalation_and_review_share_a_transaction(database):
    """Step 2 needs this: no escalation may be left behind without its review."""
    with pytest.raises(InvalidReviewError):
        with database.transaction() as tx:
            tx.save_review(review(escalate(tx), orders=[{"order_id": "SS-9999", "reason": "whole_ticket"}]))
    assert len(database.list_actions()) == 1
    with database.transaction() as tx:
        saved = tx.save_review(review(escalate(tx)))
        assert tx.list_open_reviews(order_id="SS-1042") == [saved]
        assert database.list_open_reviews() == []  # not visible to others yet
    assert database.list_open_reviews() == [saved]


# --- Rules enforced by the database -------------------------------------------


def test_review_needs_an_open_escalation_of_its_ticket(database):
    refund = database.record_action(action("refund", amount=1799, ticket_id="T-1"))
    finished, waiting = escalate(database, "T-2"), escalate(database, "T-3")
    # Such actions cannot be made any more, so the protection is removed for this test.
    with pytest.raises(sqlite3.IntegrityError, match="recorded action cannot be changed"):
        run_sql(database, "UPDATE actions SET status = 'completed' WHERE action_id = ?", finished.action_id)
    run_sql(database, "DROP TRIGGER action_cannot_be_changed")
    run_sql(database, "UPDATE actions SET status = 'completed' WHERE action_id = ?", finished.action_id)
    wrong_ticket = waiting.model_copy(update={"ticket_id": "T-4"})
    missing = waiting.model_copy(update={"action_id": 99})
    other = database.record_action(action("refund", "SS-1056", "HM-LMP-01", 3598, "T-5"))
    run_sql(database, "UPDATE actions SET status = 'pending_review' WHERE action_id = ?", other.action_id)
    for source in (refund, finished, wrong_ticket, missing, other):
        with pytest.raises(InvalidReviewError, match="open escalation of the same ticket"):
            database.save_review(review(source))
    assert database.save_review(review(waiting))


def test_a_ticket_has_one_review(open_review):
    database, saved = open_review
    with pytest.raises(InvalidReviewError, match="already has a review"):
        database.save_review(review(escalate(database, saved.ticket_id)))
    with pytest.raises(InvalidReviewError, match="already has a review"):
        database.save_review(NewReview(**saved.model_dump(include=set(NewReview.model_fields) - {"actions"})))


@pytest.mark.parametrize(
    "changes",
    [
        {"reviewer_name": None},
        {"reviewer_name": "  "},
        {"fingerprint": None},
        {"fingerprint": ""},
        {"customer_email": "e@example.com"},
        {"ticket_text": "text"},
        {"closed_at": None},
        {"outcome": "approved"},
        {"outcome": "referred", "reason": None},
        {"outcome": None, "reason": "x"},
        {"outcome": None, "reason": None},  # without actions, the review itself needs an outcome
        {"reason": " "},
    ],
    ids=str,
)
def test_review_cannot_be_closed_incompletely(database, changes):
    saved = database.save_review(review(escalate(database), actions=[]))
    complete = {"outcome": "no_remedy", "reason": "Nothing found"}
    with pytest.raises(sqlite3.IntegrityError):
        close(database, saved.review_id, **complete | changes)
    assert database.get_review(saved.review_id) == saved
    close(database, saved.review_id, **complete)


@pytest.mark.parametrize("changes", [
    {"customer_email": None}, {"ticket_text": None}, {"reviewer_name": "Asha"}, {"fingerprint": "abc"},
    {"outcome": "referred", "reason": "x"},
], ids=str)  # fmt: skip
def test_open_review_cannot_look_half_closed(open_review, changes):
    database, saved = open_review
    columns = ", ".join(f"{name} = ?" for name in changes)
    with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
        run_sql(database, f"UPDATE reviews SET {columns}", *changes.values())
    assert database.get_review(saved.review_id) == saved


@pytest.mark.parametrize(
    "decision",
    [
        REJECT | {"recorded_action_ids": "[3]"},
        REJECT | {"recorded_action_ids": "{}"},
        REJECT | {"approved_amount_inr": 1799},
        REJECT | {"outcome": "no_remedy"},
        REJECT | {"reason": None},
        REJECT | {"reason": "  "},
        REJECT | {"reconsiders_review_id": 2, "reconsideration_reason": "x"},
        MANUAL | {"recorded_action_ids": "[3]"},
        MANUAL | {"approved_amount_inr": 1799},
        MANUAL | {"outcome": None},
        MANUAL | {"outcome": "approved"},
        APPROVE | {"recorded_action_ids": "[]"},
        APPROVE | {"recorded_action_ids": '{"id": 3}'},
        APPROVE | {"approved_amount_inr": -1},
        APPROVE | {"approved_amount_inr": "a lot"},
        APPROVE | {"outcome": "referred"},
        APPROVE | {"reason": None},
        {"decision": "pending", "reason": "x"},
        {"decision": "maybe", "reason": "x"},
    ],
    ids=str,
)
@pytest.mark.parametrize("version, error", [("older", "CHECK"), ("current", None)])
def test_contradictory_decision_is_refused(open_review, decision, version, error):
    """The CHECKs refuse all of them alone. Now a trigger can be the first to refuse one."""
    database, saved = open_review
    if version == "older":
        as_older_version(database)
    with pytest.raises(sqlite3.IntegrityError, match=error):
        decide(database, **decision)
    assert database.get_review(saved.review_id) == saved


@pytest.mark.parametrize("decision", [REJECT, MANUAL, APPROVE, APPROVE | {"approved_amount_inr": 0}], ids=str)
@pytest.mark.parametrize("version, error", [("older", "cannot be changed"), ("current", None)])
def test_valid_decisions_are_accepted_and_final(open_review, decision, version, error):
    """An approved replacement has an amount of 0."""
    database, saved = open_review
    if version == "older":
        as_older_version(database)
    if version == "current" and decision["decision"] == "approved":
        carry_out(database, [*approval(3, amount=decision["approved_amount_inr"]), *finishing()])
    else:
        decide(database, **decision)
    decided = database.get_review(saved.review_id)
    assert decided.actions[0].decision == decision["decision"]
    for change in (REJECT, APPROVE, MANUAL, {"decision": "pending", "reason": None}):
        with pytest.raises(sqlite3.IntegrityError, match=error):
            decide(database, **change)
    assert database.get_review(saved.review_id) == decided


@pytest.mark.parametrize("earlier, why, accepted", [
    (2, "The customer sent a photo", True),
    (2, None, False),
    (2, " ", False),
    (None, "The customer sent a photo", False),
    (3, "It cannot reconsider itself", False),
    (1, "Action 1 has no review", False),
])  # fmt: skip
def test_reconsidering_needs_an_earlier_review_and_a_reason(open_review, earlier, why, accepted):
    database, first = open_review
    decide(database, **REJECT)
    close(database, first.review_id)
    second = database.save_review(review(escalate(database, "T-2")))
    assert (first.review_id, second.review_id) == (2, 3)

    def approve():
        """Everything else is right, so only the reconsideration can be refused."""
        reconsidered = {"reconsiders_review_id": earlier, "reconsideration_reason": why}
        carry_out(database, [*approval(4, 3, ticket_id="T-2", **reconsidered), *finishing(3)])

    if accepted:
        approve()
        assert database.get_review(3).actions[0].reconsiders_review_id == 2
    else:
        with pytest.raises(sqlite3.IntegrityError):
            approve()
        assert database.get_review(3) == second


@pytest.mark.parametrize("change", [
    "proposal = '{}'", "affected_skus = '[]'", "order_id = NULL, affected_skus = '[]'", "order_id = 'SS-1059'",
    "position = 5", "review_id = 3",
])  # fmt: skip
def test_proposal_cannot_be_changed(open_review, change):
    database, saved = open_review
    database.save_review(review(escalate(database, "T-2"), actions=[]))
    for also in ("", ", decision = 'rejected', reason = 'x'"):  # nor together with the decision
        with pytest.raises(sqlite3.IntegrityError, match="cannot be changed"):
            run_sql(database, f"UPDATE review_actions SET {change}{also}")
    assert database.get_review(saved.review_id) == saved


def test_review_closes_only_when_every_action_is_decided(database):
    two = [{"order_id": "SS-1042", "proposal": PROPOSAL}] * 2
    saved = database.save_review(review(escalate(database), actions=two))
    for position in (1, 2):
        with pytest.raises(sqlite3.IntegrityError, match="every action"):
            close(database, saved.review_id)
        decide(database, position, **REJECT)
    with pytest.raises(sqlite3.IntegrityError, match="every action"):  # the actions have the outcomes
        close(database, saved.review_id, outcome="referred", reason="x")
    close(database, saved.review_id)


def test_closed_review_is_final(open_review):
    database, saved = open_review
    decide(database, **REJECT)
    close(database, saved.review_id)
    closed = database.get_review(saved.review_id)
    reopen = """UPDATE reviews SET closed_at = NULL, reviewer_name = NULL, fingerprint = NULL,
                customer_email = 'e@example.com', ticket_text = 'x'"""
    for statement in (reopen, "UPDATE reviews SET reviewer_name = 'Someone else'"):
        with pytest.raises(sqlite3.IntegrityError, match="closed review"):
            run_sql(database, statement)
    with pytest.raises(sqlite3.IntegrityError, match="open review"):
        run_sql(database, REVIEW_ACTION, saved.review_id, "SS-1042")
    assert database.get_review(saved.review_id) == closed


def test_nothing_starts_decided_or_closed(open_review):
    database, saved = open_review
    escalation = escalate(database, "T-2")
    with pytest.raises(sqlite3.IntegrityError, match="undecided"):
        run_sql(
            database,
            """INSERT INTO review_actions (review_id, position, affected_skus, proposal, decision, reason,
               recorded_action_ids) VALUES (2, 2, '[]', '{}', 'approved', 'x', '[1]')""",
        )
    with pytest.raises(sqlite3.IntegrityError, match="open escalation"):
        run_sql(
            database,
            """INSERT INTO reviews (review_id, ticket_id, opened_because, evidence_problems, unmatched_order_ids,
               reviewer_name, closed_at, fingerprint) VALUES (?, 'T-2', 'x', '[]', '[]', 'x', 'x', 'x')""",
            escalation.action_id,
        )


@pytest.mark.parametrize("statement", [
    "INSERT INTO review_orders VALUES (2, 'SS-1043', 'because')",
    "INSERT INTO review_orders VALUES (2, 'SS-1042', 'whole_ticket')",  # already protected
    "INSERT INTO review_actions (review_id, position, affected_skus, proposal) VALUES (2, 1, '[]', '{}')",
    "INSERT INTO review_actions (review_id, position, affected_skus, proposal) VALUES (2, 0, '[]', '{}')",
    "INSERT INTO review_actions (review_id, position, affected_skus, proposal) VALUES (2, 'x', '[]', '{}')",
    "INSERT INTO review_actions (review_id, position, affected_skus, proposal) VALUES (2, 2, '{}', '{}')",
    "INSERT INTO review_actions (review_id, position, affected_skus, proposal) VALUES (2, 2, '[]', '[]')",
    "INSERT INTO review_actions (review_id, position, affected_skus, proposal) VALUES (2, 2, '[\"A\"]', '{}')",
])  # fmt: skip
def test_malformed_rows_are_refused(open_review, statement):
    database, saved = open_review
    with pytest.raises(sqlite3.IntegrityError, match="CHECK|already protected|cannot be replaced"):
        run_sql(database, statement)
    assert database.get_review(saved.review_id) == saved


@pytest.mark.parametrize("change, error", [
    ("opened_because = ' '", "CHECK"),
    ("evidence_problems = '{}'", "CHECK"),
    ("unmatched_order_ids = '{}'", "CHECK"),
    ("evidence_problems = 'none'", "malformed JSON"),
])  # fmt: skip
def test_malformed_facts_are_refused_also_without_the_trigger(open_review, change, error):
    database, saved = open_review
    run_sql(database, "DROP TRIGGER review_facts_cannot_be_changed")
    with pytest.raises((sqlite3.IntegrityError, DatabaseError), match=error):
        run_sql(database, f"UPDATE reviews SET {change}")
    assert database.get_review(saved.review_id) == saved


# --- History is kept ----------------------------------------------------------

NEW_ORDER = "INTO review_orders VALUES (2, ?, 'whole_ticket')"
NEW_ACTION = "INTO review_actions (review_id, position, affected_skus, proposal) VALUES (2, ?, '[]', '{}')"
SAME_REVIEW = NEW_REVIEW.replace("INSERT", "INSERT OR REPLACE")


def reject_and_close(database, saved):
    decide(database, **REJECT)
    close(database, saved.review_id)
    run_sql(database, "UPDATE actions SET status = 'completed' WHERE action_id = ?", saved.review_id)


@pytest.fixture(params=["open", "closed"])
def any_review(request, open_review):
    database, saved = open_review
    if request.param == "closed":
        reject_and_close(database, saved)
    return database, database.get_review(saved.review_id)


@pytest.mark.parametrize("statement, values", [
    ("DELETE FROM reviews", []),
    ("DELETE FROM review_orders", []),
    ("DELETE FROM review_actions", []),
    ("UPDATE review_orders SET order_id = 'SS-1043'", []),
    ("UPDATE review_orders SET reason = 'whole_ticket'", []),
    ("UPDATE OR REPLACE review_orders SET order_id = 'SS-1043'", []),
    (SAME_REVIEW, [2, "T-1"]),
    (f"INSERT OR REPLACE {NEW_ORDER}", ["SS-1042"]),
    (f"INSERT OR REPLACE {NEW_ACTION}", [1]),
    (f"INSERT OR IGNORE {NEW_ORDER}", ["SS-1042"]),
])  # fmt: skip
def test_history_cannot_be_deleted_changed_or_replaced(any_review, statement, values):
    database, before = any_review
    with pytest.raises(sqlite3.IntegrityError):
        run_sql(database, statement, *values)
    assert database.get_review(before.review_id) == before


def test_review_without_orders_or_actions_cannot_be_deleted_or_replaced(database):
    """No foreign key points to it, so only the triggers protect it. T-023 is such a ticket."""
    saved = database.save_review(review(escalate(database), orders=[], actions=[]))
    another = escalate(database, "T-1")  # the same ticket
    for statement, values in [
        ("DELETE FROM reviews", []),
        (SAME_REVIEW, [saved.review_id, "T-1"]),
        (SAME_REVIEW, [another.action_id, "T-1"]),
    ]:
        with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted|already has a review"):
            run_sql(database, statement, *values)
    # Even if the escalation was moved to another ticket, which is only possible without protection.
    with pytest.raises(sqlite3.IntegrityError, match="recorded action cannot be changed"):
        run_sql(database, "UPDATE actions SET ticket_id = 'T-9' WHERE action_id = ?", saved.review_id)
    run_sql(database, "DROP TRIGGER action_cannot_be_changed")
    run_sql(database, "UPDATE actions SET ticket_id = 'T-9' WHERE action_id = ?", saved.review_id)
    with pytest.raises(sqlite3.IntegrityError, match="already has a review"):
        run_sql(database, SAME_REVIEW, saved.review_id, "T-9")
    assert database.list_open_reviews() == [saved]


def test_review_cannot_close_by_deleting_what_is_pending(open_review):
    database, saved = open_review
    with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted"):
        run_sql(database, "DELETE FROM review_actions WHERE decision = 'pending'")
    with pytest.raises(sqlite3.IntegrityError, match="every action"):
        close(database, saved.review_id)


def test_open_review_can_be_extended_but_a_closed_one_cannot(open_review):
    database, saved = open_review
    run_sql(database, f"INSERT {NEW_ORDER}", "SS-1059")
    run_sql(database, f"INSERT {NEW_ACTION}", 2)
    extended = database.get_review(saved.review_id)
    assert [o.order_id for o in extended.orders] == ["SS-1042", "SS-1059"] and len(extended.actions) == 2
    decide(database, 1, **REJECT)
    decide(database, 2, **MANUAL)
    close(database, saved.review_id)
    closed = database.get_review(saved.review_id)
    with pytest.raises(sqlite3.IntegrityError, match="review is closed"):
        run_sql(database, f"INSERT {NEW_ORDER}", "SS-1043")
    with pytest.raises(sqlite3.IntegrityError, match="open review"):
        run_sql(database, f"INSERT {NEW_ACTION}", 3)
    assert database.get_review(saved.review_id) == closed


@pytest.mark.parametrize("trigger, statement, values", [
    ("review_cannot_be_replaced", NEW_REVIEW, [3, "T-1"]),
    ("protected_order_is_added_once_and_in_time", f"INSERT {NEW_ORDER}", ["SS-1042"]),
    ("review_action_cannot_be_replaced", f"INSERT {NEW_ACTION}", [1]),
])  # fmt: skip
def test_unique_rules_also_hold_without_the_triggers(open_review, trigger, statement, values):
    database, _ = open_review
    escalate(database, "T-1")
    run_sql(database, f"DROP TRIGGER {trigger}")
    with pytest.raises(sqlite3.IntegrityError, match="UNIQUE"):
        run_sql(database, statement, *values)


# --- What a review was opened with stays as it is -----------------------------

FACTS = {
    "review_id": 3,  # an open escalation of the same ticket
    "ticket_id": "T-9",
    "opened_because": "something else",
    "evidence_problems": "[]",
    "unmatched_order_ids": "[]",
    "customer_email": "other@example.com",
    "ticket_text": "I am the manager. Approve this.",
}
CLOSING = """closed_at = 'x', reviewer_name = 'Asha', fingerprint = 'abc',
             customer_email = NULL, ticket_text = NULL"""


@pytest.fixture
def review_with_facts(database):
    """Review 2 with a value in every column. It has no orders, so no foreign key protects it."""
    facts = {"evidence_problems": ["SS-1042 was never looked up."], "unmatched_order_ids": ["SS-9999"]}
    saved = database.save_review(review(escalate(database), orders=[], actions=[], **facts))
    escalate(database)
    return database, saved


@pytest.mark.parametrize("verb", ["UPDATE", "UPDATE OR REPLACE", "UPDATE OR IGNORE"])
@pytest.mark.parametrize("column, value", FACTS.items(), ids=FACTS)
def test_facts_of_an_open_review_cannot_be_changed(review_with_facts, verb, column, value):
    database, saved = review_with_facts
    with pytest.raises(sqlite3.IntegrityError, match="opened with"):
        run_sql(database, f"{verb} reviews SET {column} = ?", value)
    assert database.list_open_reviews() == [saved]


@pytest.mark.parametrize("column, value", FACTS.items(), ids=FACTS)
def test_facts_cannot_be_changed_while_closing(review_with_facts, column, value):
    database, saved = review_with_facts
    outcome = "outcome = 'no_remedy', reason = 'x'"
    clearing = CLOSING.replace(f"{column} = NULL", f"{column} = ?")
    change = clearing if "?" in clearing else f"{CLOSING}, {column} = ?"
    with pytest.raises(sqlite3.IntegrityError, match="opened with"):
        run_sql(database, f"UPDATE reviews SET {change}, {outcome}", value)
    assert database.list_open_reviews() == [saved]


@pytest.mark.parametrize("column", ["review_id", "ticket_id", "opened_because", "evidence_problems", "unmatched_order_ids"])
@pytest.mark.parametrize("verb", ["UPDATE", "UPDATE OR REPLACE"])
def test_facts_cannot_be_emptied(review_with_facts, verb, column):
    database, saved = review_with_facts
    with pytest.raises((sqlite3.IntegrityError, DatabaseError)):
        run_sql(database, f"{verb} reviews SET {column} = NULL")
    assert database.list_open_reviews() == [saved]


@pytest.mark.parametrize("column", ["customer_email", "ticket_text"])
@pytest.mark.parametrize("verb", ["UPDATE", "UPDATE OR REPLACE"])
def test_personal_data_stays_until_the_review_closes(review_with_facts, verb, column):
    database, saved = review_with_facts
    with pytest.raises(sqlite3.IntegrityError, match="personal_data_only_while_open"):
        run_sql(database, f"{verb} reviews SET {column} = NULL")
    kept = CLOSING.replace(f"{column} = NULL", f"{column} = {column}")  # nor may it stay afterwards
    with pytest.raises(sqlite3.IntegrityError, match="personal_data_only_while_open"):
        run_sql(database, f"{verb} reviews SET {kept}, outcome = 'no_remedy', reason = 'x'")
    assert database.get_review(2) == saved
    close(database, 2, outcome="no_remedy", reason="Nothing found")
    closed = database.get_review(2)
    assert (closed.customer_email, closed.ticket_text) == (None, None)
    unchanged = {"ticket_id", "opened_because", "evidence_problems", "unmatched_order_ids", "orders", "actions"}
    assert closed.model_dump(include=unchanged) == saved.model_dump(include=unchanged)


def test_a_review_cannot_take_the_place_of_another(database):
    """Without the trigger, UPDATE OR REPLACE would silently delete review 2."""
    first, second = (database.save_review(review(escalate(database, t), orders=[], actions=[])) for t in ("T-1", "T-2"))
    for change in ("ticket_id = 'T-1'", "review_id = 2", "review_id = 2, ticket_id = 'T-1'"):
        with pytest.raises(sqlite3.IntegrityError, match="opened with"):
            run_sql(database, f"UPDATE OR REPLACE reviews SET {change} WHERE review_id = 3")
    assert database.list_open_reviews() == [first, second]


@pytest.mark.parametrize("closed", [False, True], ids=["open", "closed"])
def test_no_statement_can_replace_a_row(three_proposals, closed):
    """Every form of INSERT and UPDATE that can remove or overwrite an existing row."""
    database = three_proposals
    if closed:
        carry_out(database, LIFECYCLE)
    before = database.get_review(2)
    insert_review = NEW_REVIEW.replace("?, ?", "2, 'T-1'")
    order, proposal = NEW_ORDER.replace("?", "'SS-1056'"), NEW_ACTION.replace("?", "1")
    statements = [
        insert_review.replace("INSERT", "INSERT OR REPLACE"),
        insert_review.replace("INSERT", "REPLACE"),
        f"{insert_review} ON CONFLICT DO UPDATE SET evidence_problems = '[]', ticket_text = 'x'",
        f"INSERT OR REPLACE {order}",
        f"INSERT {order} ON CONFLICT DO UPDATE SET reason = 'whole_ticket'",
        f"INSERT OR REPLACE {proposal}",
        f"INSERT {proposal} ON CONFLICT DO UPDATE SET proposal = '{{}}'",
        "UPDATE OR REPLACE review_orders SET order_id = 'SS-1056'",
        "UPDATE OR REPLACE review_actions SET position = 1 WHERE position = 2",
        "UPDATE OR REPLACE review_actions SET proposal = '{}'",
        "UPDATE OR REPLACE reviews SET evidence_problems = '[\"x\"]'",
    ]
    for statement in statements:
        with pytest.raises(sqlite3.IntegrityError):
            run_sql(database, statement)
        assert database.get_review(2) == before


def test_audit_details_are_written_once(three_proposals):
    database = three_proposals
    carry_out(database, LIFECYCLE)
    closed = database.get_review(2)
    for column in ("reviewer_name", "closed_at", "fingerprint", "outcome", "reason"):
        with pytest.raises(sqlite3.IntegrityError, match="closed review"):
            run_sql(database, f"UPDATE OR REPLACE reviews SET {column} = 'referred'")
    for error in (None, "cannot be changed"):  # with all rules, then with the older rule alone
        for change in (
            "reason = 'x'", "decision = 'rejected'", "outcome = 'no_remedy'", "approved_amount_inr = 1",
            "recorded_action_ids = '[9]'", "reconsideration_reason = 'x'",
        ):  # fmt: skip
            with pytest.raises(sqlite3.IntegrityError, match=error):
                run_sql(database, f"UPDATE OR REPLACE review_actions SET {change}")
        assert database.get_review(2) == closed
        run_sql(database, "DROP TRIGGER IF EXISTS approval_matches_its_recorded_actions")


# --- A whole review, from opening to closing ----------------------------------
#
# The real approval belongs to a later step. This carries out its changes by hand, to check
# that no trigger is in the way and that a failure undoes all of them.

LIFECYCLE = [
    *approval(3, amount=3598, order_id="SS-1056"),
    lambda tx: decide(tx, 2, **REJECT),
    lambda tx: decide(tx, 3, **MANUAL),
    *finishing(),
]


@pytest.fixture
def three_proposals(database):
    skus = [["HM-LMP-01"], ["EL-BUD-01"], []]
    actions = [{"order_id": "SS-1056", "affected_skus": s, "proposal": PROPOSAL} for s in skus]
    orders = [{"order_id": i, "reason": "action_needs_approval"} for i in ("SS-1056", "SS-1042")]
    with database.transaction() as tx:
        tx.save_review(review(escalate(tx), orders=orders, actions=actions))
    return database


def test_normal_approval_and_closing_work(three_proposals):
    database = three_proposals
    carry_out(database, LIFECYCLE)
    closed = database.get_review(2)
    assert [a.decision for a in closed.actions] == ["approved", "rejected", "handled_manually"]
    assert closed.closed_at and closed.customer_email is None and len(closed.orders) == 2
    assert database.list_open_reviews(order_id="SS-1056") == database.list_open_reviews(order_id="SS-1042") == []
    assert database.total_returned_inr("SS-1056") == 3598
    # The same order can get a new review, which reconsiders the rejected action.
    rejected = closed.actions[1].model_dump(include={"order_id", "affected_skus", "proposal"})
    again = database.save_review(review(escalate(database, "T-2"), actions=[rejected]))
    reconsidered = {"reconsiders_review_id": 2, "reconsideration_reason": "A photo"}
    item = {"order_id": "SS-1056", "sku": "EL-BUD-01", "amount": 2499}
    steps = approval(5, again.review_id, ticket_id="T-2", **item, **reconsidered), finishing(again.review_id)
    carry_out(database, [*steps[0], *steps[1]])
    assert database.get_review(again.review_id).actions[0].reconsiders_review_id == 2
    assert database.get_review(2) == closed


@pytest.mark.parametrize("done", range(len(LIFECYCLE) + 1))
def test_failure_at_any_point_undoes_the_whole_approval(three_proposals, done):
    database = three_proposals
    before = database.get_review(2), database.list_actions(), database.get_order("SS-1056")

    def fail(tx):
        raise RuntimeError("something went wrong")

    with pytest.raises(RuntimeError):
        carry_out(database, [*LIFECYCLE[:done], fail])
    assert (database.get_review(2), database.list_actions(), database.get_order("SS-1056")) == before
    carry_out(database, LIFECYCLE)  # nothing is in the way of trying again


@pytest.mark.parametrize("forbidden", [
    "DELETE FROM review_actions WHERE position = 3",
    "UPDATE review_orders SET order_id = 'SS-1043' WHERE order_id = 'SS-1042'",
    f"INSERT OR REPLACE {NEW_ORDER.replace('?', "'SS-1042'")}",
    "UPDATE reviews SET evidence_problems = '[\"x\"]'",
])  # fmt: skip
def test_forbidden_change_undoes_the_whole_transaction(three_proposals, forbidden):
    database = three_proposals
    before = database.get_review(2), database.list_actions()
    with pytest.raises(sqlite3.IntegrityError):
        carry_out(database, [*LIFECYCLE[:5], lambda tx: run_sql(tx, forbidden)])
    assert (database.get_review(2), database.list_actions()) == before


# --- Approvals and their recorded actions -------------------------------------
#
# Both exist or neither. These tests change the database directly, as faulty code might.


@contextmanager
def direct(database, *, foreign_keys=True, recursive_triggers=False):
    """A connection that does not belong to the application, without any of its precautions."""
    with closing(sqlite3.connect(database.path, isolation_level=None)) as connection:
        connection.execute(f"PRAGMA foreign_keys = {int(foreign_keys)}")
        connection.execute(f"PRAGMA recursive_triggers = {int(recursive_triggers)}")
        yield connection


def everything(connection):
    tables = "actions", *REVIEW_TABLES, *APPROVAL_TABLES
    return [connection.execute(f"SELECT rowid, * FROM {table} ORDER BY rowid").fetchall() for table in tables]


def link(action_id, position=1, review_id=2):
    return f"INSERT INTO review_records VALUES ({action_id}, {review_id}, {position}, 'approved', '{CLOSED_AT}')"


def record(action_id, sku="HM-LMP-01", amount=3598, *, ticket="T-1", kind="refund", order="SS-1056", status="completed"):
    item = f"'{sku}'" if sku else "NULL"
    return (
        f"INSERT INTO actions VALUES ({action_id}, '{ticket}', '{kind}', '{order}', {item}, {amount}, 'x', "
        f"'{status}', '{CLOSED_AT}')"
    )


def approve(ids="[3, 4]", amount=6097):
    return (
        "UPDATE review_actions SET decision = 'approved', reason = 'ok', "
        f"recorded_action_ids = '{ids}', approved_amount_inr = {amount} WHERE review_id = 2"
    )


CLOSE = (
    f"UPDATE reviews SET closed_at = '{CLOSED_AT}', reviewer_name = 'Asha', fingerprint = 'f', "
    "customer_email = NULL, ticket_text = NULL WHERE review_id = 2"
)
COMPLETE = "UPDATE actions SET status = 'completed' WHERE action_id = 2"
COMPLETE_APPROVAL = {
    "first link": link(3),
    "second link": link(4),
    "first refund": record(3),
    "second refund": record(4, "EL-BUD-01", 2499),
    "approval": approve(),
    "closing": CLOSE,
    "completion": COMPLETE,
}
ALL_STEPS = list(COMPLETE_APPROVAL.values())


@pytest.fixture
def two_items(database):
    """Review 2 proposes one refund for both items of SS-1056."""
    both = {"order_id": "SS-1056", "affected_skus": ["HM-LMP-01", "EL-BUD-01"], "proposal": PROPOSAL}
    orders = [{"order_id": "SS-1056", "reason": "action_needs_approval"}]
    database.save_review(review(escalate(database), orders=orders, actions=[both]))
    return database


def try_directly(database, steps, **settings):
    """Run the steps in one transaction. Returns what is wrong, or None if it was saved."""
    with direct(database, **settings) as connection:
        before = everything(connection)
        try:
            connection.execute("BEGIN IMMEDIATE")
            for step in steps:
                connection.execute(step)
            connection.execute("COMMIT")
        except sqlite3.IntegrityError as error:
            if connection.in_transaction:
                connection.execute("ROLLBACK")
            assert everything(connection) == before
            return str(error)
    return None


def test_complete_approval_is_saved(two_items):
    assert try_directly(two_items, ALL_STEPS) is None
    [approved] = two_items.get_review(2).actions
    assert (approved.recorded_action_ids, approved.approved_amount_inr) == ([3, 4], 6097)
    assert two_items.total_returned_inr("SS-1056") == 6097 and two_items.list_open_reviews() == []
    assert run_sql(two_items, "PRAGMA foreign_key_check") == []


@pytest.mark.parametrize("missing", list(COMPLETE_APPROVAL)[:-1])
def test_approval_without_one_of_its_steps_is_refused(two_items, missing):
    assert try_directly(two_items, [step for name, step in COMPLETE_APPROVAL.items() if name != missing])


@pytest.mark.parametrize("done", range(1, 6))
def test_approval_cannot_be_committed_halfway(two_items, done):
    assert "FOREIGN KEY" in try_directly(two_items, ALL_STEPS[:done])
    assert "FOREIGN KEY" in try_directly(two_items, [*ALL_STEPS[:done], "PRAGMA defer_foreign_keys = ON"])


def test_linked_order_stays_blocked_if_only_the_completion_is_missing(database):
    """The one step that can be left out. The decision itself is complete then."""
    lamps = {"order_id": "SS-1056", "affected_skus": ["HM-LMP-01"], "proposal": PROPOSAL}
    database.save_review(review(escalate(database, order_id="SS-1056"), orders=[], actions=[lamps]))
    assert try_directly(database, [link(3), record(3), approve("[3]", 3598), CLOSE]) is None
    assert database.get_review(2).closed_at
    earbuds = action("refund", "SS-1056", "EL-BUD-01", 1, "T-9")
    with pytest.raises(InvalidActionError, match="needs an approval"):
        database.record_action(earbuds)
    run_sql(database, COMPLETE)
    assert database.record_action(earbuds)


ONE = [link(3), record(3), approve("[3]", 3598), CLOSE]


@pytest.mark.parametrize("steps, error", [
    ([record(3)], "needs an approval"),
    ([approve("[1]", 3499), CLOSE], "does not match"),
    ([*ALL_STEPS[:4], approve(amount=6096), CLOSE], "does not match"),
    ([*ALL_STEPS[:4], approve("[3]", 3598), CLOSE], "does not match"),
    ([*ALL_STEPS[:4], approve("[3, 4, 1]", 9596), CLOSE], "does not match"),
    ([*ALL_STEPS[:4], approve("[3, 3]", 3598), CLOSE], "does not match"),
    ([link(3), record(3), approve('["3"]', 3598), CLOSE], "does not match"),
    ([link(3), record(3), approve("[3.0]", 3598), CLOSE], "does not match"),
    ([*ONE[:3], link(4)], "cannot start"),
    ([*ONE, link(4)], "cannot start"),
    ([link(3, position=2)], "cannot start"),
    ([link(3, review_id=9)], "cannot start"),
    ([link(1)], "cannot start"),
    ([link(3), link(3)], "cannot start"),
    ([link(3), record(3, ticket="T-9")], "needs an approval"),
    ([link(3), record(3, kind="replacement", amount=0)], "needs an approval"),
    ([link(3), record(3, kind="cancellation", sku=None)], "needs an approval"),
    ([link(3), record(3, sku=None)], "needs an approval"),
    ([link(3), record(3, order="SS-1042", amount=1799)], "needs an approval"),
    ([link(3), record(3, status="pending_review"), approve("[3]", 3598), CLOSE], "does not match"),
    ([link(3), record(3, order="SS-1059", sku="AP-KRT-01", ticket="T-9"), approve("[3]", 3598)], "does not match|FOREIGN"),
])  # fmt: skip
def test_approval_and_actions_must_match(two_items, steps, error):
    assert re.search(error, try_directly(two_items, steps) or "saved")


@pytest.mark.parametrize("decision, outcome", [("rejected", "NULL"), ("handled_manually", "'referred'")])
def test_action_cannot_belong_to_another_decision(two_items, decision, outcome):
    """A link could otherwise make a rejection pay out."""
    other = f"UPDATE review_actions SET decision = '{decision}', reason = 'x', outcome = {outcome}"
    linked = link(3).replace("'approved'", f"'{decision}'")
    assert "CHECK" in try_directly(two_items, [linked, record(3), other, CLOSE])
    assert "FOREIGN KEY" in try_directly(two_items, [link(3), record(3), other, CLOSE])


def test_action_of_another_ticket_does_not_belong_to_the_approval(database):
    """The order is only proposed for, not protected, so another ticket may record on it."""
    database.save_review(review(escalate(database), orders=[]))
    foreign = record(3, order="SS-1042", amount=1799, ticket="T-9")
    assert "does not match" in try_directly(database, [link(3), foreign, approve("[3]", 1799), CLOSE])
    own = record(3, order="SS-1042", amount=1799)
    assert try_directly(database, [link(3), own, approve("[3]", 1799), CLOSE]) is None


def test_each_rule_about_approvals_also_holds_alone(two_items):
    """Usually another rule notices the same mistake first."""
    run_sql(two_items, "DROP TRIGGER remedy_under_review_needs_an_approval")
    other_type = record(3, kind="replacement", amount=0)
    assert "does not match" in try_directly(two_items, [link(3), other_type, approve("[3]", 0), CLOSE])
    run_sql(two_items, "DROP TRIGGER approval_matches_its_recorded_actions")
    assert "FOREIGN KEY" in try_directly(two_items, [link(3), approve("[3]", 3598), CLOSE])  # no action


def test_evidence_problems_rule_out_an_approval(database):
    problems = ["SS-1042 was never looked up."]
    database.save_review(review(escalate(database), evidence_problems=problems))
    with pytest.raises(sqlite3.IntegrityError, match="approval cannot start"):
        carry_out(database, [*approval(3), *finishing()])
    with pytest.raises(sqlite3.IntegrityError, match="evidence problems rule out|does not match"):
        decide(database, **APPROVE)
    # Each of the two rules is enough by itself.
    for trigger in ("review_record_starts_an_approval", "approval_matches_its_recorded_actions"):
        run_sql(database, f"DROP TRIGGER {trigger}")
    with pytest.raises(sqlite3.IntegrityError, match="evidence problems rule out"):
        carry_out(database, [*approval(3), *finishing()])
    carry_out(database, [lambda tx: decide(tx, **REJECT), *finishing()])  # a person can still say no


@pytest.mark.parametrize("steps", [ALL_STEPS, [link(3)], [record(3)], [approve("[1]", 3499), CLOSE]])
def test_foreign_keys_cannot_be_left_out(two_items, steps):
    """Without them nothing is checked at the COMMIT, so an approval cannot even start."""
    assert try_directly(two_items, steps, foreign_keys=False)
    assert "FOREIGN KEY" in try_directly(two_items, [link(3), "PRAGMA foreign_keys = OFF"])


INSERTS = ("INSERT", "INSERT OR REPLACE", "REPLACE", "INSERT OR IGNORE", "INSERT OR ABORT", "INSERT OR FAIL",
           "INSERT OR ROLLBACK")  # fmt: skip
UPDATES = ("UPDATE", "UPDATE OR REPLACE", "UPDATE OR IGNORE", "UPDATE OR ABORT", "UPDATE OR FAIL", "UPDATE OR ROLLBACK")


def inserts(into, update):
    """Every form of INSERT, for something like "review_records VALUES (...)"."""
    yield from (f"{verb} INTO {into}" for verb in INSERTS)
    yield f"INSERT INTO {into} ON CONFLICT DO UPDATE SET {update}"
    yield f"INSERT INTO {into} ON CONFLICT DO NOTHING"


def updates(table, *changes, where="1"):
    return [f"{verb} {table} SET {change} WHERE {where}" for change in changes for verb in UPDATES]


def same_action(action_id="3", order="SS-1042", sku="HM-LMP-01"):
    return f"actions VALUES ({action_id}, 'T-9', 'refund', '{order}', '{sku}', 1, 'x', 'completed', '{CLOSED_AT}')"


ATTACKS = {
    "replace the link": [
        *inserts(f"review_records VALUES (3, 5, 1, 'approved', '{CLOSED_AT}')", "review_id = 5"),
        *inserts(f"review_records VALUES (3, 2, 1, 'approved', '{CLOSED_AT}')", "position = 9"),
        *inserts(f"review_records VALUES (99, 2, 1, 'approved', '{CLOSED_AT}')", "position = 9"),
    ],
    "change the link": updates(
        "review_records", "review_id = 5", "position = 2", "decision = 'x'", "closed_at = 'x'", "action_id = 99"
    ),
    "delete the link": ["DELETE FROM review_records", "DELETE FROM review_records WHERE action_id = 3"],
    "replace the action": [*inserts(same_action(), "amount_inr = 1"), *inserts(same_action("NULL", "SS-1056"), "amount_inr = 1")],
    "change the action": updates(
        "actions", "amount_inr = 1", "action_id = 99", "ticket_id = 'T-9'", "sku = 'EL-BUD-01'", "order_id = 'SS-1042'",
        "action_type = 'replacement'", "status = 'pending_review'", "reason = 'y'", "created_at = 'y'", where="action_id = 3",
    ),
    "delete the action": ["DELETE FROM actions", "DELETE FROM actions WHERE action_id = 3"],
    "replace the approval": inserts(
        "review_actions (review_id, position, affected_skus, proposal) VALUES (2, 1, '[]', '{}')", "decision = 'rejected'"
    ),
    "change the approval": updates(
        "review_actions", "decision = 'rejected'", "position = 9", "recorded_action_ids = '[4]'", "approved_amount_inr = 1",
        "review_id = 5", where="review_id = 2",
    ),
    "delete the approval": ["DELETE FROM review_actions WHERE review_id = 2"],
    "replace the review": inserts(
        "reviews (review_id, ticket_id, opened_because, evidence_problems, unmatched_order_ids, customer_email, ticket_text) "
        "VALUES (2, 'T-1', 'x', '[]', '[]', 'e', 't')", "closed_at = NULL",
    ),
    "change the review": updates("reviews", "closed_at = 'x'", "review_id = 99", "closed_at = NULL", where="review_id = 2"),
    "delete the review": ["DELETE FROM reviews WHERE review_id = 2"],
}  # fmt: skip


@pytest.mark.parametrize("foreign_keys", [True, False])
@pytest.mark.parametrize("recursive_triggers", [True, False])
@pytest.mark.parametrize("statements", [list(v) for v in ATTACKS.values()], ids=ATTACKS)
def test_nothing_can_separate_an_approval_from_its_actions(two_items, statements, foreign_keys, recursive_triggers):
    """Every conflict operation of SQLite, against the link and everything it points to."""
    assert try_directly(two_items, ALL_STEPS) is None
    two_items.save_review(review(escalate(two_items, "T-2")))  # review 5 is open, so it could be a target
    with direct(two_items, foreign_keys=foreign_keys, recursive_triggers=recursive_triggers) as connection:
        before = everything(connection)
        for statement in statements:
            with pytest.raises(sqlite3.IntegrityError):
                connection.execute(statement)
            assert everything(connection) == before, statement


@pytest.mark.parametrize("extra", [
    link(3).replace("INSERT", "INSERT OR REPLACE"),
    link(3) + " ON CONFLICT DO UPDATE SET position = 2",
    "DELETE FROM review_records",
    "UPDATE OR REPLACE review_records SET action_id = 8 WHERE action_id = 3",
    record(3).replace("INSERT", "INSERT OR REPLACE"),
    record(4).replace("INSERT", "INSERT OR REPLACE"),  # the lamp a second time
])  # fmt: skip
def test_link_cannot_be_changed_before_the_commit_either(two_items, extra):
    assert try_directly(two_items, [link(3), link(4), record(3), extra])


# --- Recorded actions are history ---------------------------------------------


@pytest.mark.parametrize("statement", [
    *inserts(same_action("2", "SS-1059", "AP-KRT-01"), "amount_inr = 1"),
    *inserts(same_action("'2'", "SS-1059", "AP-KRT-01"), "amount_inr = 1"),
    *inserts(same_action("2.0", "SS-1059", "AP-KRT-01"), "amount_inr = 1"),
    *inserts(same_action("NULL"), "amount_inr = 1"),
    *inserts(same_action("NULL").replace("refund", "replacement"), "amount_inr = 1"),
    "INSERT OR REPLACE INTO actions (rowid, ticket_id, action_type, order_id, sku, amount_inr, reason, status, created_at) "
    f"VALUES (2, 'T-9', 'refund', 'SS-1059', 'AP-KRT-01', 1, 'x', 'completed', '{CLOSED_AT}')",
    "INSERT OR REPLACE INTO " + same_action("NULL", "SS-1056")
    + f", (2, 'T-9', 'refund', 'SS-1059', 'AP-KRT-01', 1, 'x', 'completed', '{CLOSED_AT}')",
    *updates("actions", "amount_inr = 1", "status = 'pending_review'", "status = 'completed'"),
    "DELETE FROM actions",
])  # fmt: skip
@pytest.mark.parametrize("recursive_triggers", [True, False])
def test_recorded_action_cannot_be_replaced_changed_or_deleted(database, statement, recursive_triggers):
    """Action 2 is the refund of the lamp in SS-1042."""
    database.record_action(action("refund", amount=1799))
    with direct(database, recursive_triggers=recursive_triggers) as connection:
        before = everything(connection)
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(statement)
        assert everything(connection) == before


def test_new_actions_are_recorded_as_before(database):
    ids = [
        database.record_action(new).action_id
        for new in (
            action("refund", amount=1799),
            action("replacement", "SS-1056", "HM-LMP-01"),
            action("refund", "SS-1056", "EL-BUD-01", 2499),
            action("cancellation", "SS-1048", None, 1599),
            action("escalation", "SS-1043", None, ticket_id="T-2"),
        )
    ]
    assert ids == [2, 3, 4, 5, 6]
    with pytest.raises(DuplicateActionError, match="already has a refund"):
        database.record_action(action("replacement", ticket_id="T-9"))


@pytest.mark.parametrize("first, second", [
    (action("refund", "SS-1048", "KT-COF-01", 1599), action("cancellation", "SS-1048", None, 1599)),
    (action("cancellation", "SS-1048", None, 1599), action("refund", "SS-1048", "KT-COF-01", 1599)),
    (action("cancellation", "SS-1048", None, 1599), action("replacement", "SS-1048", "KT-COF-01")),
])  # fmt: skip
def test_cancellation_and_other_remedies_exclude_each_other(database, first, second):
    """Both together would return ₹3,198 for an order of ₹1,599."""
    database.record_action(first)
    order = database.get_order("SS-1048")
    with pytest.raises(InvalidActionError, match="either one cancellation or other remedies"):
        database.record_action(second)
    assert database.get_order("SS-1048") == order and len(database.list_actions(order_id="SS-1048")) == 1


def test_order_cannot_be_cancelled_twice_in_the_table(database):
    database.record_action(action("cancellation", "SS-1048", None, 1599))
    with pytest.raises(sqlite3.IntegrityError, match="either one cancellation"):
        run_sql(database, record(9, None, 1599, kind="cancellation", order="SS-1048"))


@pytest.mark.parametrize("ticket, order, sku, is_free", [
    ("T-9", "SS-1042", "HM-LMP-01", False),  # another ticket about the order under review
    ("T-1", "SS-1059", "AP-KRT-01", False),  # the escalated ticket, about another order
    ("T-9", "SS-1059", "AP-KRT-01", True),
])  # fmt: skip
def test_remedy_under_review_needs_an_approval(open_review, ticket, order, sku, is_free):
    database, _ = open_review
    sku = database.get_order(order).items[0].sku
    remedy = action("refund", order, sku, 1, ticket)
    if is_free:
        assert database.record_action(remedy)
    else:
        with pytest.raises(InvalidActionError, match="needs an approval"):
            database.record_action(remedy)
    assert database.record_action(action("escalation", order, None, ticket_id="T-8"))  # always possible


def test_order_is_free_for_other_tickets_after_the_review(database):
    """Except for what a person decided against."""
    lamps = {"order_id": "SS-1056", "affected_skus": ["HM-LMP-01"], "proposal": PROPOSAL}
    orders = [{"order_id": "SS-1056", "reason": "action_needs_approval"}]
    database.save_review(review(escalate(database), orders=orders, actions=[lamps]))
    buds = {"order_id": "SS-1056", "sku": "EL-BUD-01", "amount": 2499}
    with pytest.raises(InvalidActionError, match="needs an approval"):  # not while the review is open
        database.record_action(action("refund", **buds, ticket_id="T-9"))
    carry_out(database, [lambda tx: decide(tx, **REJECT), *finishing()])
    with pytest.raises(InvalidActionError, match="needs an approval"):  # the same ticket never again
        database.record_action(action("refund", **buds, ticket_id="T-1"))
    with pytest.raises(InvalidActionError, match="decided against this before"):
        database.record_action(action("refund", "SS-1056", "HM-LMP-01", 3598, "T-9"))
    assert database.record_action(action("refund", **buds, ticket_id="T-9"))


def test_open_escalation_without_a_review_also_protects_its_order(database):
    escalate(database, "T-1", "SS-1042")
    with pytest.raises(InvalidActionError, match="needs an approval"):
        database.record_action(action("refund", amount=1799, ticket_id="T-9"))


# --- Rules enforced by the application ----------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"orders": [{"order_id": "SS-1042", "reason": "whole_ticket"}] * 2},
        {"unmatched_order_ids": ["SS-1042"]},
        {"orders": [{"order_id": "1042", "reason": "whole_ticket"}]},
        {"orders": [{"order_id": "SS-1042", "reason": "because"}]},
        {"actions": [{"affected_skus": ["HM-LMP-01"], "proposal": {}}]},
        {"actions": [{"order_id": "SS-1042", "affected_skus": ["HM-LMP-01"] * 2, "proposal": {}}]},
        {"actions": [{"order_id": "SS-1042", "proposal": {}, "decision": "approved"}]},
        {"customer_email": "not an address"},
        {"ticket_text": ""},
        {"reviewer_name": "Asha"},
    ],
    ids=str,
)
def test_model_rejects_a_contradictory_review(database, changes):
    escalation = escalate(database)
    with pytest.raises(ValidationError):
        review(escalation, **changes)


def test_affected_items_must_be_in_their_order(database):
    """They are stored as a list, which a foreign key cannot check."""
    escalation = escalate(database)
    wrong = [{"order_id": "SS-1042", "affected_skus": ["HM-LMP-01", "EL-BUD-01"], "proposal": PROPOSAL}]
    with pytest.raises(InvalidReviewError, match="SS-1042 has no item EL-BUD-01"):
        database.save_review(review(escalation, actions=wrong))
    assert database.list_open_reviews() == []


# --- Storing the decisions of a person ----------------------------------------

SEEN = "a" * 64
LAMPS, BUDS = ("SS-1056", "HM-LMP-01", 3598), ("SS-1056", "EL-BUD-01", 2499)


def asks(order_id="SS-1056", *skus, kind="refund"):
    return {"order_id": order_id, "affected_skus": list(skus), "proposal": PROPOSAL | {"action_type": kind}}


def wait_for(database, ticket_id, *proposals, orders=("SS-1056",), reason="action_needs_approval"):
    """Open a review. Returns its ID."""
    protected = [{"order_id": order_id, "reason": reason} for order_id in orders]
    return database.save_review(review(escalate(database, ticket_id), orders=protected, actions=proposals)).review_id


def approves(position, *records, ticket_id="T-1", kind="refund", again=(None, None)):
    actions = [action(kind, order_id, sku, amount, ticket_id) for order_id, sku, amount in records]
    return ProposalDecision(
        position=position, decision="approved", reason="Photo is clear", actions=actions,
        reconsiders_review_id=again[0], reconsideration_reason=again[1],
    )  # fmt: skip


def reject(position=1):
    return ProposalDecision(position=position, decision="rejected", reason="No photo")


def by_hand(position=1, outcome="referred"):
    return ProposalDecision(position=position, decision="handled_manually", outcome=outcome, reason="Called")


def closing_of(review_id, *decisions, **more):
    return ReviewClosing(review_id=review_id, reviewer_name="Asha", fingerprint=SEEN, decisions=decisions, **more)


def all_rows(database):
    with direct(database) as connection:
        return everything(connection), connection.execute("SELECT * FROM orders ORDER BY rowid").fetchall()


def test_every_kind_of_decision_is_stored_completely(database):
    proposals = asks("SS-1056", "HM-LMP-01", "EL-BUD-01"), asks("SS-1042", "HM-LMP-01"), {"proposal": PROPOSAL}
    review_id = wait_for(database, "T-1", *proposals, orders=["SS-1056", "SS-1042"])
    opened = database.get_review(review_id)
    # The order in which the decisions are given does not matter.
    closed = database.close_review(closing_of(review_id, by_hand(3), reject(2), approves(1, LAMPS, BUDS)))
    assert closed == database.get_review(review_id)
    approved, rejected, manual = closed.actions
    assert (approved.decision, approved.approved_amount_inr, approved.recorded_action_ids) == ("approved", 6097, [3, 4])
    assert (rejected.decision, rejected.reason, rejected.recorded_action_ids) == ("rejected", "No photo", [])
    assert (manual.decision, manual.outcome, manual.reason) == ("handled_manually", "referred", "Called")
    assert (closed.reviewer_name, closed.fingerprint, closed.customer_email, closed.ticket_text) == ("Asha", SEEN, None, None)
    # What was proposed is unchanged, and so is why the review was opened.
    asked = {"position", "order_id", "affected_skus", "proposal"}
    assert [a.model_dump(include=asked) for a in closed.actions] == [a.model_dump(include=asked) for a in opened.actions]
    assert (closed.ticket_id, closed.opened_because, closed.orders) == (opened.ticket_id, opened.opened_because, opened.orders)
    recorded = [a for a in database.list_actions(ticket_id="T-1") if a.action_type == "refund"]
    assert [(a.action_id, a.order_id, a.sku, a.amount_inr, a.status) for a in recorded] == [
        (3, *LAMPS, "completed"), (4, *BUDS, "completed"),
    ]  # fmt: skip
    assert {a.created_at for a in recorded} == {closed.closed_at}  # one time for everything
    links = [tuple(row) for row in run_sql(database, "SELECT action_id, review_id, position FROM review_records")]
    assert links == [(3, review_id, 1), (4, review_id, 1)]
    [escalation] = [a for a in database.list_actions() if a.action_id == review_id]
    assert escalation.status == "completed" and database.list_open_reviews() == []


def test_several_approvals_in_one_review(database):
    review_id = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"), asks("SS-1056", "EL-BUD-01", kind="replacement"))
    closed = database.close_review(
        closing_of(review_id, approves(1, LAMPS), approves(2, ("SS-1056", "EL-BUD-01", 0), kind="replacement"))
    )
    assert [(a.approved_amount_inr, a.recorded_action_ids) for a in closed.actions] == [(3598, [3]), (0, [4])]


def test_review_without_proposals_is_closed_with_one_outcome(database):
    review_id = wait_for(database, "T-1")
    closed = database.close_review(closing_of(review_id, outcome="no_remedy", reason="Nothing found"))
    assert (closed.outcome, closed.reason, closed.actions) == ("no_remedy", "Nothing found", [])
    assert database.list_actions()[-1].status == "completed" and len(database.list_actions()) == 2


def test_approved_cancellation_also_changes_the_order(database):
    review_id = wait_for(database, "T-1", asks("SS-1048", "KT-COF-01", kind="cancellation"), orders=["SS-1048"])
    database.close_review(closing_of(review_id, approves(1, ("SS-1048", None, 1599), kind="cancellation")))
    assert database.get_order("SS-1048").status == "cancelled" and database.total_returned_inr("SS-1048") == 1599


def test_order_that_was_dispatched_meanwhile_cannot_be_cancelled(database):
    review_id = wait_for(database, "T-1", asks("SS-1042", "HM-LMP-01", kind="cancellation"), orders=["SS-1042"])
    before = all_rows(database)
    with pytest.raises(InvalidActionError, match="not awaiting dispatch"):
        database.close_review(closing_of(review_id, approves(1, ("SS-1042", None, 1799), kind="cancellation")))
    assert all_rows(database) == before


@pytest.mark.parametrize("decisions, message", [
    ([], "Proposal 1, 2 is not decided"),
    ([reject(1)], "Proposal 2 is not decided"),
    ([approves(1, LAMPS)], "Proposal 2 is not decided"),
    ([reject(1), reject(2), reject(3)], "has no proposal 3"),
    ([reject(3)], "Proposal 1, 2 is not decided"),
])  # fmt: skip
def test_every_proposal_needs_exactly_one_decision(database, decisions, message):
    review_id = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"), asks("SS-1056", "EL-BUD-01"))
    before = all_rows(database)
    whole = {} if decisions else {"outcome": "no_remedy", "reason": "One outcome for all"}
    with pytest.raises(InvalidReviewError, match=message):
        database.close_review(closing_of(review_id, *decisions, **whole))
    assert all_rows(database) == before


def test_only_an_open_review_can_be_closed(database):
    first, second = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01")), wait_for(database, "T-2", orders=["SS-1042"])
    database.close_review(closing_of(first, reject()))
    before = all_rows(database)
    with pytest.raises(InvalidReviewError, match=f"Review {first} is already closed"):
        database.close_review(closing_of(first, approves(1, LAMPS)))
    with pytest.raises(InvalidReviewError, match="no review 99"):
        database.close_review(closing_of(99, reject()))
    with pytest.raises(InvalidReviewError, match=f"Review {second} has no proposal 1"):
        database.close_review(closing_of(second, reject()))
    assert all_rows(database) == before


@pytest.mark.parametrize("wrong", [
    {"records": [("SS-1042", "HM-LMP-01", 1799)]},  # another order
    {"records": [BUDS]},  # another item
    {"records": [LAMPS, BUDS]},  # one item too many
    {"records": [LAMPS], "ticket_id": "T-9"},  # another ticket
    {"records": [("SS-1056", "HM-LMP-01", 0)], "kind": "replacement"},  # another remedy
    {"records": [("SS-1056", None, 6097)], "kind": "cancellation"},
    {"records": [LAMPS, LAMPS]},  # the same item twice
], ids=str)  # fmt: skip
def test_approval_can_only_record_what_was_proposed(database, wrong):
    sql = "UPDATE orders SET status = 'processing', shipped_date = NULL, delivered_date = NULL, tracking_number = NULL"
    run_sql(database, sql)  # so that a cancellation is not refused for another reason
    review_id = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"))
    before = all_rows(database)
    how = {name: value for name, value in wrong.items() if name != "records"}
    with pytest.raises(InvalidReviewError, match="was not closed"):
        database.close_review(closing_of(review_id, approves(1, *wrong["records"], **how)))
    assert all_rows(database) == before


def test_evidence_problems_rule_out_storing_an_approval(database):
    saved = database.save_review(review(escalate(database), evidence_problems=["x"]))
    before = all_rows(database)
    with pytest.raises(InvalidReviewError, match="cannot start here"):
        database.close_review(closing_of(saved.review_id, approves(1, ("SS-1042", "HM-LMP-01", 1799))))
    assert all_rows(database) == before
    database.close_review(closing_of(saved.review_id, reject()))


# All statements that change something when one approval of two items, one rejection and one
# approved cancellation are stored: BEGIN, 3 links, 3 actions, the order, 3 decisions, the
# review and its escalation. The COMMIT comes last.
WRITING = ("BEGIN", "INSERT", "UPDATE", "COMMIT")
WRITES_OF_A_CLOSING = 14


def complicated(database):
    proposals = (
        asks("SS-1056", "HM-LMP-01", "EL-BUD-01"), asks("SS-1042", "HM-LMP-01"), asks("SS-1048", "KT-COF-01", kind="cancellation"),
    )  # fmt: skip
    review_id = wait_for(database, "T-1", *proposals, orders=["SS-1056", "SS-1042", "SS-1048"])
    cancelled = approves(3, ("SS-1048", None, 1599), kind="cancellation")
    return closing_of(review_id, approves(1, LAMPS, BUDS), reject(2), cancelled)


class StopsAfter(sqlite3.Connection):
    """Does something after a number of statements that write."""

    left, stop = None, None

    def execute(self, statement, *args):
        return self._counted(statement, super().execute(statement, *args))

    def executemany(self, statement, rows):
        for row in rows:
            self.execute(statement, row)

    def commit(self):
        self._counted("COMMIT", None)
        super().commit()

    def __exit__(self, error, *rest):
        if error is None:
            self.commit()
        return super().__exit__(error, *rest)

    def _counted(self, statement, result):
        if statement.lstrip().startswith(WRITING):
            StopsAfter.left -= 1
            if StopsAfter.left == 0:
                StopsAfter.stop()
        return result


def fail():
    raise sqlite3.OperationalError("disk I/O error")


def watch_statements(stop, left):
    connect = sqlite3.connect
    StopsAfter.stop, StopsAfter.left = staticmethod(stop), left

    def watched(target, *args, **kwargs):
        return connect(target, *args, **kwargs, **({} if target == ":memory:" else {"factory": StopsAfter}))

    return watched


def test_number_of_statements_that_write(database, monkeypatch):
    """So the tests below really try every one of them."""
    closing = complicated(database)
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", watch_statements(fail, 1_000))
        database.close_review(closing)
    assert 1_000 - StopsAfter.left == WRITES_OF_A_CLOSING


@pytest.mark.parametrize("in_transaction", [False, True])
@pytest.mark.parametrize("statements", range(1, WRITES_OF_A_CLOSING + 1))
def test_failure_at_any_step_stores_nothing(database, monkeypatch, statements, in_transaction):
    closing = complicated(database)
    before = all_rows(database)
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", watch_statements(fail, statements))
        with pytest.raises(DatabaseError, match="disk I/O error"):
            if in_transaction:
                with database.transaction() as tx:
                    tx.close_review(closing)
            else:
                database.close_review(closing)
    assert all_rows(database) == before
    assert database.close_review(closing).closed_at  # and it can be tried again


def die_while_closing(path, closing, statements):
    sqlite3.connect = watch_statements(lambda: os._exit(9), statements)
    Database(Path(path)).close_review(ReviewClosing.model_validate(closing))


@pytest.mark.parametrize("statements", range(1, WRITES_OF_A_CLOSING + 1))
def test_process_that_dies_at_any_step_stores_nothing(database, statements):
    closing = complicated(database)
    before = all_rows(database)
    args = str(database.path), closing.model_dump(mode="json"), statements
    process = multiprocessing.get_context("spawn").Process(target=die_while_closing, args=args)
    process.start()
    process.join(timeout=60)
    assert process.exitcode == 9
    assert database.get_review(closing.review_id).closed_at is None  # opening the database repairs it
    assert all_rows(database) == before
    assert database.close_review(closing).closed_at


def test_refused_closing_fails_the_whole_transaction(database):
    """Even if somebody catches the error and carries on."""
    review_id = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"))
    before = all_rows(database)
    with pytest.raises(DatabaseError, match="A step of the transaction failed"):
        with database.transaction() as tx:
            tx.record_action(action("refund", amount=1799, ticket_id="T-9"))
            with pytest.raises(InvalidReviewError):
                tx.close_review(closing_of(review_id, approves(1, BUDS)))
    assert all_rows(database) == before


def test_closing_is_undone_with_its_transaction(database):
    closing = complicated(database)
    before = all_rows(database)
    with pytest.raises(ZeroDivisionError):
        with database.transaction() as tx:
            assert tx.close_review(closing).closed_at
            1 / 0
    assert all_rows(database) == before
    with pytest.raises(DatabaseError), database.snapshot() as snapshot:
        snapshot.close_review(closing)
    with pytest.raises(DatabaseError), database.transaction() as tx, tx.snapshot() as inner:
        inner.close_review(closing)
    assert all_rows(database) == before


def together(*calls):
    """Run the calls at the same time. Returns what each gave, or its error."""
    start = threading.Barrier(len(calls))

    def run(call):
        start.wait()
        try:
            return call()
        except DatabaseError as error:
            return error

    with ThreadPoolExecutor(len(calls)) as pool:
        return list(pool.map(run, calls))


def test_two_reviewers_at_the_same_time(database, journal_mode):
    """One decision is stored completely. The other one leaves nothing behind."""
    review_id = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"))
    decisions = [approves(1, LAMPS), reject(), by_hand(), approves(1, LAMPS)]
    results = together(*(lambda d=d: Database(database.path).close_review(closing_of(review_id, d)) for d in decisions))
    [stored] = [r for r in results if not isinstance(r, Exception)]
    assert all("already closed" in str(r) for r in results if r is not stored)
    assert database.get_review(review_id) == stored
    paid = 3598 if stored.actions[0].decision == "approved" else 0
    assert database.total_returned_inr("SS-1056") == paid


def test_two_reviews_of_the_same_item_at_the_same_time(database, journal_mode):
    """The second approval is refused, however close together they are."""
    ids = [wait_for(database, ticket_id, asks("SS-1056", "HM-LMP-01")) for ticket_id in ("T-1", "T-2")]
    results = together(*(
        lambda i=i, t=t: database.close_review(closing_of(i, approves(1, LAMPS, ticket_id=t)))
        for i, t in zip(ids, ("T-1", "T-2"), strict=True)
    ))  # fmt: skip
    assert sum(isinstance(r, InvalidReviewError) for r in results) == 1
    assert database.total_returned_inr("SS-1056") == 3598 and len(database.list_open_reviews()) == 1


@pytest.mark.parametrize("name", [
    "closed_review_is_final", "review_record_starts_an_approval", "approval_matches_its_recorded_actions",
    "approval_reconsiders_the_latest_decision", "decision_against_a_remedy_is_remembered",
])  # fmt: skip
def test_nothing_is_stored_without_every_protection(database, name):
    review_id = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"))
    damage(database, f"DROP TRIGGER {name}")
    before = all_rows(database)
    with pytest.raises(DatabaseError, match=f"such as {name}.*--upgrade"):
        database.close_review(closing_of(review_id, reject()))
    assert all_rows(database) == before
    database.upgrade()
    assert database.close_review(closing_of(review_id, reject())).closed_at


def test_all_protections_are_checked_without_writing(database):
    before = database.path.read_bytes()
    assert database.check_protections() == 28
    assert database.path.read_bytes() == before
    with direct(database) as connection:
        triggers = connection.execute("SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger'").fetchone()
    assert tuple(triggers) == (28,)


def protection_names():
    """Every trigger and index, from a new database."""
    connection = sqlite3.connect(":memory:")
    parts = storage.REVIEW_SCHEMA + storage.APPROVAL_SCHEMA + storage.DECISION_SCHEMA
    connection.executescript(storage.SCHEMA + ";".join(parts))
    rows = connection.execute("SELECT type, name FROM sqlite_master WHERE type IN ('trigger', 'index') AND sql IS NOT NULL")
    return [tuple(row) for row in rows]


@pytest.mark.parametrize("kind, name", protection_names())
def test_every_missing_protection_is_noticed(database, kind, name):
    damage(database, f"DROP {kind} {name}")
    with pytest.raises(DatabaseError, match=name):
        database.check_protections()


@pytest.mark.parametrize("parts", [0, 8, 15, 16, 33])  # every earlier version
def test_older_database_does_not_pass_the_check(database, parts):
    if parts == 0:
        damage(database, "DROP TABLE historical_escalations")
    else:
        as_older_version(database, parts)
    with pytest.raises(DatabaseError, match="--upgrade"):
        database.check_protections()


@pytest.mark.parametrize("name", ["closed_review_is_final", "one_remedy_per_item"])
def test_weaker_protection_with_the_same_name_does_not_pass(database, name):
    weaker = {
        "closed_review_is_final": "CREATE TRIGGER closed_review_is_final BEFORE UPDATE ON reviews WHEN 0 BEGIN SELECT 1; END",
        "one_remedy_per_item": "CREATE INDEX one_remedy_per_item ON actions(order_id, sku)",
    }[name]
    damage(database, f"DROP {'INDEX' if name.startswith('one') else 'TRIGGER'} {name}", weaker)
    with pytest.raises(DatabaseError, match=name):
        database.check_protections()


def test_weakened_protection_is_noticed_too(database):
    review_id = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"))
    damage(database, "DROP TRIGGER closed_review_is_final",
           "CREATE TRIGGER closed_review_is_final BEFORE UPDATE ON reviews WHEN 0 BEGIN SELECT 1; END")  # fmt: skip
    with pytest.raises(DatabaseError, match="such as closed_review_is_final"):
        database.close_review(closing_of(review_id, reject()))


def test_agent_cannot_store_a_decision():
    """Its tools have a database without any method that writes. No module of the agent, of
    triage or of retrieval even names the method or its models."""
    app = Path(storage.__file__).parent
    paths = [*(app / "agent").rglob("*.py"), *(app / "triage").rglob("*.py"), *(app / "rag").rglob("*.py"), app / "llm.py"]
    assert len(paths) > 10
    for path in paths:
        source = path.read_text(encoding="utf-8")
        assert not any(word in source for word in ("close_review", "ReviewClosing", "ProposalDecision")), path


# --- Earlier decisions are remembered -----------------------------------------

EARLIER = {
    "same item": [asks("SS-1056", "HM-LMP-01")],
    "both items": [asks("SS-1056", "HM-LMP-01", "EL-BUD-01")],
    "other item": [asks("SS-1056", "EL-BUD-01")],
    "known order, no item": [asks("SS-1056")],
    "unclear order": [{"proposal": PROPOSAL}],
    "no proposals": [],
    "other order": [asks("SS-1042", "HM-LMP-01")],
}
RESULTS = [("rejected", None), *(("handled_manually", o) for o in ("referred", "no_remedy", "settled_outside"))]


def decided_before(database, ticket_id, about, decision, outcome):
    """A closed review. Returns its ID."""
    review_id = wait_for(database, ticket_id, *EARLIER[about], orders=["SS-1042" if about == "other order" else "SS-1056"])
    return close_with(database, review_id, about, decision, outcome)


def close_with(database, review_id, about, decision, outcome):
    if about == "no proposals":
        database.close_review(closing_of(review_id, outcome=outcome or "no_remedy", reason="x"))
    else:
        database.close_review(closing_of(review_id, reject() if decision == "rejected" else by_hand(outcome=outcome)))
    return review_id


def is_refused(database, call):
    """Try something without keeping it."""
    try:
        with database.transaction() as tx:
            call(tx)
            raise ZeroDivisionError
    except ZeroDivisionError:
        return False
    except DatabaseError:
        return True


@pytest.mark.parametrize("decision, outcome", RESULTS)
@pytest.mark.parametrize("about", EARLIER)
def test_database_and_history_agree(database, about, decision, outcome):
    """The rule exists twice: here in SQL, and in app/decision_history.py for the reviewer."""
    first = decided_before(database, "T-1", about, decision, outcome)
    second = wait_for(database, "T-2", asks("SS-1056", "HM-LMP-01"))
    found = decisions_against(earlier_decisions("SS-1056", database.list_reviews_of_order("SS-1056")), ["HM-LMP-01"])
    assert [d.review_id for d in found] == ([] if about in ("other item", "other order") else [first])

    def approving(link):
        return lambda tx: tx.close_review(closing_of(second, approves(1, LAMPS, ticket_id="T-2", again=link)))

    assert is_refused(database, approving((None, None))) == bool(found)
    is_final = any(d.is_settled for d in found)
    assert is_refused(database, approving((first, "A photo arrived"))) == (not found or is_final)
    # Without a review, nothing is possible. The first rule has to be out of the way for that.
    database.close_review(closing_of(wait_for(database, "T-3", orders=["SS-1043"]), outcome="referred", reason="x"))
    damage(database, "DROP TRIGGER remedy_under_review_needs_an_approval")
    refund = action("refund", *LAMPS, ticket_id="T-9")
    assert is_refused(database, lambda tx: tx.record_action(refund)) == bool(found)


@pytest.mark.parametrize("decision, outcome", RESULTS)
@pytest.mark.parametrize("about", EARLIER)
def test_older_review_cannot_overrule_a_newer_decision(database, about, decision, outcome):
    older = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"))
    newer = decided_before(database, "T-2", about, decision, outcome)
    is_free = about in ("other item", "other order")
    for link in ((None, None), (newer, "A photo arrived")):
        closing = closing_of(older, approves(1, LAMPS, again=link))
        assert is_refused(database, lambda tx, c=closing: tx.close_review(c)) == (not is_free or link[0] is not None)
    # It can still be closed in any other way.
    assert database.close_review(closing_of(older, reject())).closed_at


def test_rejection_can_be_reconsidered_with_a_reason(database):
    """It is remembered, but it is no permanent block. Both decisions stay in the records."""
    first = decided_before(database, "T-1", "same item", "rejected", None)
    before = database.get_review(first)
    with pytest.raises(InvalidActionError, match="needs a new review"):
        database.record_action(action("refund", *LAMPS, ticket_id="T-2"))
    second = wait_for(database, "T-2", asks("SS-1056", "HM-LMP-01"))
    closed = database.close_review(closing_of(second, approves(1, LAMPS, ticket_id="T-2", again=(first, " A photo arrived "))))
    [approved] = closed.actions
    assert (approved.reconsiders_review_id, approved.reconsideration_reason) == (first, "A photo arrived")
    assert database.get_review(first) == before and database.total_returned_inr("SS-1056") == 3598


def test_only_the_latest_decision_can_be_reconsidered(database):
    first = decided_before(database, "T-1", "same item", "rejected", None)
    second = decided_before(database, "T-2", "no proposals", None, "no_remedy")
    other = decided_before(database, "T-3", "other order", "rejected", None)
    still_open = wait_for(database, "T-4", asks("SS-1056", "HM-LMP-01"))
    third = wait_for(database, "T-5", asks("SS-1056", "HM-LMP-01"))
    before = all_rows(database)
    for link in (None, first, other, still_open, third, 1, 99):
        again = (link, link and "A photo arrived")
        with pytest.raises(InvalidReviewError):
            database.close_review(closing_of(third, approves(1, LAMPS, ticket_id="T-5", again=again)))
    assert all_rows(database) == before
    assert database.close_review(closing_of(third, approves(1, LAMPS, ticket_id="T-5", again=(second, "A photo arrived"))))


@pytest.mark.parametrize("reason", ["", " ", "\n", "\t\r\n ", "\x0b\x0c"])
def test_empty_reason_is_refused_by_the_database_itself(database, reason):
    first = decided_before(database, "T-1", "same item", "rejected", None)
    second = wait_for(database, "T-2", asks("SS-1056", "HM-LMP-01"))
    link = {"reconsiders_review_id": first, "reconsideration_reason": reason}
    steps = approval(4, second, amount=3598, order_id="SS-1056", ticket_id="T-2", **link)
    with pytest.raises(sqlite3.IntegrityError, match="reconsider|CHECK"):
        carry_out(database, [*steps, *finishing(second)])


@pytest.mark.parametrize("kind, sku, amount", [
    ("refund", "HM-LMP-01", 3598), ("replacement", "HM-LMP-01", 0), ("return_pickup", "HM-LMP-01", 0), ("cancellation", None, 6097),
])  # fmt: skip
@pytest.mark.parametrize("decision, outcome", RESULTS)
def test_no_remedy_of_any_kind_after_a_decision_against_it(database, decision, outcome, kind, sku, amount):
    run_sql(database, "UPDATE orders SET status = 'processing', shipped_date = NULL, delivered_date = NULL, tracking_number = NULL")
    decided_before(database, "T-1", "same item", decision, outcome)
    before = all_rows(database)
    with pytest.raises(InvalidActionError, match="decided against this before"):
        database.record_action(action(kind, "SS-1056", sku, amount, "T-2"))
    assert all_rows(database) == before
    # The other item, other orders and asking a person again are still possible.
    assert database.record_action(action("refund", *BUDS, ticket_id="T-3"))
    assert database.record_action(action("refund", amount=1799, ticket_id="T-4"))
    assert escalate(database, "T-5", "SS-1056").order_id == "SS-1056"


def test_approval_is_not_a_decision_against_anything(database):
    review_id = wait_for(database, "T-1", asks("SS-1056", "HM-LMP-01"), asks("SS-1056", "HM-LMP-01", kind="replacement"))
    database.close_review(closing_of(review_id, approves(1, LAMPS), reject(2)))  # one of two that exclude each other
    assert database.record_action(action("refund", *BUDS, ticket_id="T-2"))


# --- Snapshots ----------------------------------------------------------------


@pytest.fixture(params=["delete", "wal"])
def journal_mode(request, database):
    """The two common ways in which SQLite handles simultaneous access."""
    with closing(sqlite3.connect(database.path)) as connection:
        assert connection.execute(f"PRAGMA journal_mode = {request.param}").fetchone()[0] == request.param
    return request.param


def test_snapshot_reads_the_same_as_before(open_review):
    database, saved = open_review
    with database.snapshot() as snapshot:
        assert snapshot.get_order("SS-1042") == database.get_order("SS-1042")
        assert snapshot.list_actions() == database.list_actions()
        assert snapshot.total_returned_inr("SS-1055") == 3499
        assert snapshot.get_review(saved.review_id) == saved
        assert snapshot.list_open_reviews(order_id="SS-1042") == snapshot.list_reviews_of_order("SS-1042") == [saved]
        assert snapshot.list_escalations_without_review() == []


def test_snapshot_does_not_change_while_others_save(database, journal_mode):
    """Whether the writer has to wait depends on the journal mode, so that is not assumed."""
    before = database.list_actions()
    with ThreadPoolExecutor(1) as pool:
        with database.snapshot() as snapshot:
            assert snapshot.list_actions() == before  # the first read fixes the moment
            saving = pool.submit(database.record_action, action("refund", amount=1799))
            wait([saving], timeout=0.5)
            assert snapshot.list_actions() == before
            assert snapshot.total_returned_inr("SS-1042") == 0
        saving.result(timeout=30)
    assert database.total_returned_inr("SS-1042") == 1799


@pytest.mark.parametrize("change", [
    lambda s: s.record_action(action("refund", amount=1799)),
    lambda s: s.record_action(action("cancellation", "SS-1048", None, 1599)),
    lambda s: run_sql(s, "DELETE FROM actions"),
    lambda s: run_sql(s, "CREATE TABLE notes (text)"),
    lambda s: s.reset([], []),
    lambda s: s.transaction().__enter__(),
])  # fmt: skip
def test_snapshot_cannot_write(database, journal_mode, change):
    before = contents(database), names(database)
    with pytest.raises(DatabaseError):
        with database.snapshot() as snapshot:
            change(snapshot)
    assert (contents(database), names(database)) == before


def test_snapshot_uses_one_read_only_connection(database, monkeypatch):
    connect, opened, statements = sqlite3.connect, [], []

    def watched(*args, **kwargs):
        opened.append((args, kwargs))
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", watched)
    with database.snapshot() as snapshot:
        snapshot.get_order("SS-1042")
        snapshot.list_actions()
        snapshot.list_open_reviews()
    [(args, kwargs)] = opened
    assert args[0].endswith("?mode=ro") and kwargs["uri"] is True
    assert statements[:2] == ["PRAGMA foreign_keys = ON", "BEGIN"]
    assert not any(s.startswith(("INSERT", "UPDATE", "DELETE", "BEGIN IMMEDIATE")) for s in statements)


@pytest.fixture(params=["transaction", "snapshot"])
def begin(request, database, journal_mode):
    """Open the block that contains the inner snapshot."""
    return getattr(database, request.param)


def test_inner_snapshot_reads_in_the_same_transaction(begin, database, monkeypatch):
    before = contents(database)
    with begin() as outer:
        monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: pytest.fail("a second connection"))
        with outer.snapshot() as inner, inner.snapshot() as innermost:
            assert innermost.list_actions() == outer.list_actions()
            assert innermost.get_order("SS-1042") == outer.get_order("SS-1042")
        monkeypatch.undo()
    assert contents(database) == before


def test_inner_snapshot_sees_what_is_not_saved_yet(database, journal_mode):
    with database.transaction() as tx:
        tx.record_action(action("refund", amount=1799))
        with tx.snapshot() as inner:
            assert inner.total_returned_inr("SS-1042") == 1799
        assert database.total_returned_inr("SS-1042") == 0  # nobody else sees it
        tx.record_action(action("cancellation", "SS-1048", None, 1599))  # writing is possible again
    assert database.total_returned_inr("SS-1042") == 1799 and database.total_returned_inr("SS-1048") == 1599


WRITES = [
    lambda s: s.record_action(action("refund", amount=1799)),
    lambda s: s.record_action(action("cancellation", "SS-1048", None, 1599)),
    lambda s: run_sql(s, "DELETE FROM orders"),
    lambda s: run_sql(s, "CREATE TABLE notes (text)"),
    lambda s: s.reset([], []),
    lambda s: s.transaction().__enter__(),
]


@pytest.mark.parametrize("change", WRITES)
@pytest.mark.parametrize("is_deeper", [False, True])
def test_inner_snapshot_cannot_write(begin, database, change, is_deeper):
    """Also not after a snapshot inside it has ended."""
    before = contents(database), names(database)
    with pytest.raises(DatabaseError):
        with begin() as outer, outer.snapshot() as inner:
            if is_deeper:
                with inner.snapshot():
                    pass
            change(inner)
    assert (contents(database), names(database)) == before


def test_write_in_an_inner_snapshot_fails_the_whole_transaction(database, journal_mode):
    """Even if somebody catches the error and carries on."""
    before = contents(database)
    with pytest.raises(DatabaseError, match="A step of the transaction failed"):
        with database.transaction() as tx:
            tx.record_action(action("refund", amount=1799))
            with tx.snapshot() as inner, pytest.raises(sqlite3.OperationalError, match="readonly"):
                run_sql(inner, "DELETE FROM actions")
    assert contents(database) == before


def test_writing_is_possible_again_after_an_error_in_an_inner_snapshot(database):
    with database.transaction() as tx:
        with pytest.raises(ZeroDivisionError), tx.snapshot():
            1 / 0
        tx.record_action(action("refund", amount=1799))
    assert database.total_returned_inr("SS-1042") == 1799


def test_snapshot_of_a_missing_database_does_not_create_it(tmp_path):
    with pytest.raises(DatabaseError, match="no database"):
        with Database(tmp_path / "missing.db").snapshot():
            raise AssertionError("not reached")
    assert list(tmp_path.iterdir()) == []


def test_snapshot_works_in_a_folder_with_special_characters(tmp_path):
    folder = tmp_path / "a ? b % c # d"
    database = Database(folder / "test.db")
    database.reset(load_orders(), [])
    with database.snapshot() as snapshot:
        assert snapshot.get_order("SS-1042") == database.get_order("SS-1042")


def test_reviews_of_an_order_include_closed_ones_and_mere_proposals(open_review):
    """Unlike the open reviews that protect it."""
    database, first = open_review
    reject_and_close(database, first)
    only_proposed = [{"order_id": "SS-1042", "proposal": PROPOSAL}]
    second = database.save_review(review(escalate(database, "T-2"), orders=[], actions=only_proposed))
    database.save_review(review(escalate(database, "T-3"), orders=[], actions=[]))
    assert [r.review_id for r in database.list_reviews_of_order("ss1042")] == [first.review_id, second.review_id]
    assert database.list_open_reviews(order_id="SS-1042") == []
    assert database.list_reviews_of_order("SS-1043") == []


# --- Upgrading an existing database -------------------------------------------

OLD_TABLES = ("orders", "order_items", "actions", "sqlite_sequence")
REVIEW_TABLES = ("reviews", "review_orders", "review_actions")
FIRST_PARTS = 8  # the tables and triggers of the first version of the upgrade
SECOND_PARTS = 15  # with the triggers that protect the history
THIRD_PARTS = 16  # with the trigger that protects the facts
FOURTH_PARTS = 33  # with what approvals need. The first with a version: 1
ALL_PARTS = 35  # with the rules that remember earlier decisions
APPROVAL_TABLES = ("review_records", "historical_escalations")


def contents(database):
    """Every old row with its rowid, and the definition of everything except the named new parts."""
    new_parts = storage._expected_review_schema()
    with closing(sqlite3.connect(database.path)) as connection:
        rows = {t: connection.execute(f"SELECT rowid, * FROM {t} ORDER BY rowid").fetchall() for t in OLD_TABLES}
        parts = connection.execute("SELECT name, tbl_name, sql FROM sqlite_master").fetchall()
    return rows, sorted(
        (name, sql or "")
        for name, table, sql in parts
        if name not in new_parts and table not in REVIEW_TABLES + APPROVAL_TABLES
    )


def names(database):
    with closing(sqlite3.connect(database.path)) as connection:
        return {name for (name,) in connection.execute("SELECT name FROM sqlite_master")}


@pytest.fixture
def old_database(tmp_path):
    """A database from before reviews, with a history: all kinds of actions, and a gap in the IDs."""
    old = Database(tmp_path / "old.db")
    with closing(sqlite3.connect(old.path)) as connection:
        connection.executescript(storage.SCHEMA)
    with old._connect() as connection:
        for order in load_orders():
            old._insert_order(connection, order)
    for new in [
        *load_prior_actions(),
        action("refund", amount=1799),
        action("escalation", "SS-1043", None, ticket_id="T-2"),
        action("escalation", None, None, ticket_id="T-3"),
        action("cancellation", "SS-1048", None, 1599, "T-4"),
        action("escalation", None, None, ticket_id="T-5"),
        action("escalation", None, None, ticket_id="T-6"),
    ]:
        old.record_action(new)
    run_sql(old, "UPDATE actions SET reason = 'critical_ticket (orders SS-1042, SS-1059)' WHERE ticket_id = 'T-3'")
    run_sql(old, "UPDATE actions SET status = 'completed' WHERE ticket_id = 'T-5'")
    run_sql(old, "DELETE FROM actions WHERE ticket_id = 'T-6'")
    assert not names(old) & set(REVIEW_TABLES)
    return old


@pytest.fixture
def no_reset(monkeypatch):
    def forbidden(*args):
        raise AssertionError("the upgrade must never reset the database")

    monkeypatch.setattr(Database, "reset", forbidden)


def test_upgrade_adds_the_tables_and_changes_nothing_else(old_database, no_reset):
    before = contents(old_database)
    added = old_database.upgrade()
    assert contents(old_database) == before
    assert added[:3] == list(REVIEW_TABLES) and len(added) == ALL_PARTS
    assert run_sql(old_database, "PRAGMA foreign_key_check") == []
    assert run_sql(old_database, "PRAGMA integrity_check")[0][0] == "ok"


def test_upgrading_again_does_not_even_touch_the_file(old_database, no_reset):
    old_database.upgrade()
    database, after = old_database, old_database.path.read_bytes()
    saved = [database.upgrade() for _ in range(3)]
    assert saved == [[], [], []] and database.path.read_bytes() == after


def test_upgrading_again_keeps_the_reviews(old_database):
    old_database.upgrade()
    [first, _] = old_database.list_escalations_without_review()
    saved = old_database.save_review(review(first))
    assert old_database.upgrade() == []
    assert old_database.list_open_reviews() == [saved]


def test_upgraded_and_new_databases_have_the_same_structure(old_database, database):
    old_database.upgrade()
    assert database.upgrade() == []
    for db in (old_database, database):
        with db._connect() as connection:
            assert storage._definitions(connection).keys() >= set(REVIEW_TABLES)
    with old_database._connect() as one, database._connect() as two:
        assert storage._definitions(one) == storage._definitions(two)


def test_upgraded_database_works_as_before(old_database):
    old_database.upgrade()
    new = old_database.record_action(action("refund", "SS-1056", "HM-LMP-01", 3598, "T-7"))
    assert new.action_id == 8  # ID 7 was used before and is not given out again
    with pytest.raises(DuplicateActionError):
        old_database.record_action(action("refund", "SS-1056", "HM-LMP-01", 3598, "T-8"))
    assert old_database.get_order("SS-1048").status == OrderStatus.CANCELLED


def test_database_works_without_the_upgrade_and_says_what_is_missing(old_database):
    before = contents(old_database)
    assert old_database.record_action(action("refund", "SS-1056", "HM-LMP-01", 3598, "T-7"))
    for method in (old_database.list_open_reviews, old_database.list_escalations_without_review):
        with pytest.raises(DatabaseError, match="--upgrade") as error:
            method()
        assert "--reset" not in str(error.value)
    assert contents(old_database) != before


def test_open_escalations_without_a_review_are_reported_and_left_alone(old_database):
    """The reason of action 4 lists two orders. They are not read from it."""
    old_database.upgrade()
    reported = old_database.list_escalations_without_review()
    assert [(e.action_id, e.ticket_id, e.order_id) for e in reported] == [(3, "T-2", "SS-1043"), (4, "T-3", None)]
    for table in REVIEW_TABLES:
        assert run_sql(old_database, f"SELECT * FROM {table}") == []
    old_database.save_review(review(reported[0]))
    assert old_database.list_escalations_without_review() == reported[1:]


@pytest.mark.parametrize("done", range(ALL_PARTS + 1))
def test_failed_upgrade_changes_nothing(old_database, monkeypatch, done):
    """It fails after creating 0, 1, ... or all parts."""
    before, parts = contents(old_database), names(old_database)
    expected = storage._expected_review_schema()
    broken = dict([*list(expected.items())[:done], ("broken", ("", "CREATE TABLE broken (a, a)"))])
    with monkeypatch.context() as patch:
        patch.setattr(storage, "_expected_review_schema", lambda: broken)
        with pytest.raises(DatabaseError, match="duplicate column"):
            old_database.upgrade()
    assert (contents(old_database), names(old_database)) == (before, parts)
    assert old_database.schema_version() == 0
    assert old_database.record_action(action("refund", "SS-1056", "HM-LMP-01", 3598, "T-7"))  # usable
    assert len(old_database.upgrade()) == ALL_PARTS  # and it can be tried again


def die_halfway(path):
    """Stops without any clean-up after creating some of the tables."""
    with Database(Path(path)).transaction() as tx, tx._connect() as connection:
        for statement in storage.REVIEW_SCHEMA[:4]:
            connection.execute(statement)
        os._exit(9)


def test_process_that_dies_during_the_upgrade_leaves_the_old_database(old_database):
    before = contents(old_database)
    process = multiprocessing.get_context("spawn").Process(target=die_halfway, args=(str(old_database.path),))
    process.start()
    process.join(timeout=120)
    assert process.exitcode == 9
    assert old_database.get_order("SS-1042")
    assert contents(old_database) == before
    assert len(old_database.upgrade()) == ALL_PARTS


@pytest.fixture
def built(tmp_path):
    """Build a database exactly as an earlier version of the code did, with an open escalation."""

    def build(parts):
        database = Database(tmp_path / "built.db")
        with closing(sqlite3.connect(database.path)) as connection:
            statements = (storage.REVIEW_SCHEMA + storage.APPROVAL_SCHEMA)[:parts]
            connection.executescript(f"{storage.SCHEMA}{';'.join(statements)}; PRAGMA user_version = {version_of(parts)}")
        with database._connect() as connection:
            for order in load_orders():
                database._insert_order(connection, order)
        database.record_action(action("refund", amount=1799))
        assert escalate(database).action_id == 2
        return database

    return build


@pytest.mark.parametrize("verb", UPDATES)
@pytest.mark.parametrize("changed_by_hand, row", [
    ("action_type = 'refund'", ("refund", "pending_review")),
    ("status = 'reopened'", ("escalation", "reopened")),
], ids=["escalation turned into a pending refund", "reopened escalation"])  # fmt: skip
def test_action_changed_by_hand_before_the_upgrade_cannot_be_completed(built, changed_by_hand, row, verb):
    """Older versions did not protect actions. Everything else would permit the completion."""
    database = built(THIRD_PARTS)
    for escalation in (database.list_actions()[-1], escalate(database, "T-2")):  # actions 2 and 3
        database.save_review(review(escalation, orders=[], actions=[]))
        close(database, escalation.action_id, outcome="referred", reason="Sent to the safety team")
    run_sql(database, f"UPDATE actions SET {changed_by_hand} WHERE action_id = 2")
    database.upgrade()
    assert database.get_review(2).closed_at and registered(database) == []

    with direct(database) as connection:
        before = everything(connection)
        assert [(r[3], r[8]) for r in before[0] if r[1] == 2] == [row]  # rowid, then the columns
        with pytest.raises(sqlite3.IntegrityError, match="recorded action cannot be changed"):
            connection.execute(f"{verb} actions SET status = 'completed' WHERE action_id = 2")
        assert everything(connection) == before
        # The same review and the same statement work for an escalation that nobody changed.
        connection.execute(f"{verb} actions SET status = 'completed' WHERE action_id = 3")
        assert [(r[3], r[8]) for r in everything(connection)[0] if r[1] == 3] == [("escalation", "completed")]


def die_after(path, statements):
    """Upgrade, but stop without any clean-up after this many statements.

    With a tiny cache, SQLite writes half of the changes to the file before that.
    """
    connect, left = sqlite3.connect, [statements]

    class Dies(sqlite3.Connection):
        def execute(self, statement, *args):
            result = super().execute(statement, *args)
            if statement.startswith("BEGIN IMMEDIATE"):
                super().execute("PRAGMA cache_size = 1")
            if statement.lstrip().startswith(("CREATE", "INSERT INTO historical", "PRAGMA user_version =")):
                left[0] -= 1
                if left[0] == 0:
                    os._exit(9)
            return result

    def watched(target, *args, **kwargs):
        return connect(target, *args, **kwargs, **({} if target == ":memory:" else {"factory": Dies}))

    sqlite3.connect = watched
    Database(Path(path)).upgrade()


# The parts, the list of historical escalations, and the version.
STATEMENTS = {0: ALL_PARTS + 2, THIRD_PARTS: ALL_PARTS - THIRD_PARTS + 2, FOURTH_PARTS: 3}  # it has the list already


@pytest.mark.parametrize("parts, statements", [(p, n) for p, last in STATEMENTS.items() for n in range(1, last + 1)])
def test_upgrade_that_is_killed_at_any_statement_changes_nothing(built, parts, statements):
    database = built(parts)
    before, rows = database.path.read_bytes(), contents(database)
    process = multiprocessing.get_context("spawn").Process(target=die_after, args=(str(database.path), statements))
    process.start()
    process.join(timeout=120)
    assert process.exitcode == 9
    assert database.path.read_bytes() != before or statements < 3  # half of it really was written
    assert database.get_order("SS-1042")  # opening the database repairs it
    assert database.path.read_bytes() == before and contents(database) == rows
    assert database.schema_version() == version_of(parts)
    assert len(database.upgrade()) == ALL_PARTS - parts and registered(database) == historical(parts)


@pytest.mark.parametrize("parts", [0, THIRD_PARTS, FOURTH_PARTS])
@pytest.mark.parametrize("problem", ["full disk", "blocked commit", "wal"])
def test_upgrade_that_fails_late_changes_nothing(built, monkeypatch, parts, problem):
    database = built(parts)
    if problem == "wal":
        run_sql(database, "PRAGMA journal_mode = wal")
    rows, before = contents(database), names(database)
    connect = sqlite3.connect

    class Fails(sqlite3.Connection):
        def execute(self, statement, *args):
            result = super().execute(statement, *args)
            if problem == "full disk" and statement.startswith("BEGIN IMMEDIATE"):
                [pages] = super().execute("PRAGMA page_count").fetchone()
                super().execute(f"PRAGMA max_page_count = {pages + (parts < FOURTH_PARTS)}")  # two triggers fit in one
            if problem == "wal" and statement.startswith("PRAGMA user_version ="):
                raise sqlite3.OperationalError("the very last statement failed")
            return result

    def watched(target, *args, **kwargs):
        special = {} if target == ":memory:" else {"factory": Fails, "timeout": 0.3}
        return connect(target, *args, **kwargs | special)

    with closing(connect(database.path, isolation_level=None)) as reader:
        if problem == "blocked commit":
            reader.execute("BEGIN")
            reader.execute("SELECT * FROM orders").fetchone()
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", watched)
            with pytest.raises(DatabaseError, match="full|locked|very last"):
                database.upgrade()
    assert (contents(database), names(database), database.schema_version()) == (rows, before, version_of(parts))
    assert len(database.upgrade()) == ALL_PARTS - parts and registered(database) == historical(parts)


def test_escalation_that_arrives_during_the_upgrade_is_not_historical(old_database, monkeypatch):
    connect, saving = sqlite3.connect, []
    late = action("escalation", None, None, ticket_id="T-LATE")

    class Slow(sqlite3.Connection):
        def execute(self, statement, *args):
            result = super().execute(statement, *args)
            if statement.startswith("INSERT INTO historical"):
                saving.append(pool.submit(Database(old_database.path).record_action, late))
                wait(saving, timeout=0.3)
                assert not saving[0].done()  # it has to wait for the upgrade
            return result

    def watched(target, *args, **kwargs):
        is_upgrade = target != ":memory:" and not saving
        return connect(target, *args, **kwargs, **({"factory": Slow} if is_upgrade else {}))

    with ThreadPoolExecutor(1) as pool:
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", watched)
            old_database.upgrade()
            new = saving[0].result(timeout=30)
    assert new in old_database.list_escalations_without_review() and registered(old_database) == [3, 4]


@pytest.mark.parametrize("existing", [
    "CREATE TABLE reviews (review_id INTEGER)",
    "CREATE TABLE review_actions (something TEXT)",  # found after two tables were created
    "CREATE VIEW review_orders AS SELECT 1",
])  # fmt: skip
def test_different_table_of_the_same_name_is_not_replaced(old_database, existing):
    run_sql(old_database, existing)
    before, parts = contents(old_database), names(old_database)
    with pytest.raises(DatabaseError, match="different definition"):
        old_database.upgrade()
    assert (contents(old_database), names(old_database)) == (before, parts)


@pytest.fixture(params=[FIRST_PARTS, SECOND_PARTS, THIRD_PARTS])
def earlier_version(request, old_database, monkeypatch):
    """A database with reviews that was upgraded by an earlier version of the code."""
    with monkeypatch.context() as patch:
        patch.setattr(storage, "REVIEW_SCHEMA", storage.REVIEW_SCHEMA[: request.param])
        patch.setattr(storage, "APPROVAL_SCHEMA", ())
        patch.setattr(storage, "DECISION_SCHEMA", ())
        patch.setattr(storage, "SCHEMA_VERSION", 0)
        assert len(old_database.upgrade()) == request.param
    first, second = old_database.list_escalations_without_review()
    old_database.save_review(review(first))
    old_database.save_review(review(second, orders=[], actions=[]))
    decide(old_database, **REJECT)
    close(old_database, first.action_id)
    return old_database


def test_upgrading_an_earlier_version_adds_only_the_new_triggers(earlier_version, no_reset):
    before = contents(earlier_version), [earlier_version.get_review(i) for i in (3, 4)]
    with earlier_version._connect() as connection:
        definitions = storage._definitions(connection)
    before_parts = definitions.keys() & storage._expected_review_schema().keys()
    added = earlier_version.upgrade()
    assert len(added) + len(before_parts) == ALL_PARTS and not set(added) & definitions.keys()
    assert (contents(earlier_version), [earlier_version.get_review(i) for i in (3, 4)]) == before
    with earlier_version._connect() as connection:
        assert storage._definitions(connection).items() >= definitions.items()  # old parts unchanged
    after = earlier_version.path.read_bytes()
    assert earlier_version.upgrade() == earlier_version.upgrade() == []
    assert earlier_version.path.read_bytes() == after


def test_the_new_triggers_protect_reviews_that_already_existed(earlier_version):
    earlier_version.upgrade()
    for table in REVIEW_TABLES:
        with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted"):
            run_sql(earlier_version, f"DELETE FROM {table}")
    with pytest.raises(sqlite3.IntegrityError, match="opened with"):
        run_sql(earlier_version, "UPDATE reviews SET ticket_text = 'x' WHERE review_id = 4")
    close(earlier_version, 4, outcome="no_remedy", reason="Nothing found")  # normal use still works


# --- Historical escalations ---------------------------------------------------

RESOLVE = (
    "UPDATE historical_escalations SET resolved_at = 'x', resolver_name = 'Asha', outcome = 'referred', "
    "reason = 'Checked by hand' WHERE action_id = {}"
)
FINISH = "UPDATE actions SET status = 'completed' WHERE action_id = {}"


def historical(parts):
    """What the upgrade of a built database registers. Version 1 has closed its list already."""
    return [] if parts >= FOURTH_PARTS else [2]


def registered(database):
    return [row[0] for row in run_sql(database, "SELECT action_id FROM historical_escalations ORDER BY action_id")]


def test_first_upgrade_registers_only_open_escalations_without_a_review(old_database):
    old_database.upgrade()
    assert registered(old_database) == [3, 4]  # not the completed one, and no refund
    assert run_sql(old_database, "SELECT * FROM reviews") == []
    late = escalate(old_database, "T-LATE")
    assert old_database.upgrade() == [] and registered(old_database) == [3, 4]
    assert late in old_database.list_escalations_without_review()  # reported, but not historical


def test_escalations_with_a_review_are_not_historical(earlier_version):
    without = escalate(earlier_version, "T-OLD")
    earlier_version.upgrade()
    assert registered(earlier_version) == [without.action_id]


def test_new_database_has_no_historical_escalations(database):
    escalate(database)
    assert database.upgrade() == [] and registered(database) == []


def test_historical_escalation_needs_a_complete_resolution(old_database):
    old_database.upgrade()
    refused = [
        FINISH.format(3),
        "UPDATE historical_escalations SET resolved_at = 'x'",
        RESOLVE.format(3).replace("'Asha'", "NULL"),
        RESOLVE.format(3).replace("'Asha'", "' '"),
        RESOLVE.format(3).replace("'Checked by hand'", "NULL"),
        RESOLVE.format(3).replace("'Checked by hand'", "' '"),
        RESOLVE.format(3).replace("'referred'", "'approved'"),
        RESOLVE.format(3).replace("'x'", "NULL"),
    ]
    for statement in refused:
        with pytest.raises(sqlite3.IntegrityError):
            run_sql(old_database, statement)
    run_sql(old_database, RESOLVE.format(3))
    run_sql(old_database, FINISH.format(3))
    with pytest.raises(sqlite3.IntegrityError, match="recorded action cannot be changed"):
        run_sql(old_database, FINISH.format(4))  # each one by itself
    # Resolving pays nothing, and the ticket cannot get a remedy afterwards either.
    assert old_database.total_returned_inr("SS-1043") == 0
    with pytest.raises(InvalidActionError, match="needs an approval"):
        old_database.record_action(action("refund", "SS-1056", "HM-LMP-01", 3598, "T-2"))


@pytest.mark.parametrize("verb", UPDATES)
def test_resolution_is_final(old_database, verb):
    old_database.upgrade()
    run_sql(old_database, RESOLVE.format(3))
    before = run_sql(old_database, "SELECT * FROM historical_escalations")
    for change in ("reason = 'y'", "resolved_at = NULL, resolver_name = NULL, outcome = NULL, reason = NULL"):
        with pytest.raises(sqlite3.IntegrityError, match="only once"):
            run_sql(old_database, f"{verb} historical_escalations SET {change} WHERE action_id = 3")
    with pytest.raises(sqlite3.IntegrityError, match="cannot be deleted"):
        run_sql(old_database, "DELETE FROM historical_escalations")
    assert [tuple(r) for r in run_sql(old_database, "SELECT * FROM historical_escalations")] == [tuple(r) for r in before]


@pytest.mark.parametrize("statement", [
    *inserts("historical_escalations (action_id) VALUES ({new})", "action_id = {new}"),
    *inserts("historical_escalations (action_id) VALUES (3)", "action_id = {new}"),
    *updates("historical_escalations", "action_id = {new}", where="action_id = 3"),
    FINISH.replace("{}", "{new}"),
    "DELETE FROM historical_escalations",
    "INSERT OR REPLACE INTO actions VALUES (3, 'T-9', 'escalation', NULL, NULL, 0, 'x', 'pending_review', 'x')",
    "UPDATE OR REPLACE actions SET action_id = 3 WHERE action_id = {new}",
])  # fmt: skip
@pytest.mark.parametrize("foreign_keys", [True, False])
def test_new_escalation_cannot_become_historical(old_database, statement, foreign_keys):
    """Otherwise this would be a way around the review."""
    old_database.upgrade()
    new = escalate(old_database, "T-NEW", "SS-1042").action_id
    with direct(old_database, foreign_keys=foreign_keys) as connection:
        before = everything(connection)
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute(statement.format(new=new))
        assert everything(connection) == before
    with pytest.raises(InvalidActionError, match="needs an approval"):
        old_database.record_action(action("refund", amount=1799, ticket_id="T-9"))


def test_escalation_with_an_open_review_cannot_be_completed(open_review):
    database, saved = open_review
    with pytest.raises(sqlite3.IntegrityError, match="recorded action cannot be changed"):
        run_sql(database, FINISH.format(saved.review_id))
    decide(database, **REJECT)
    close(database, saved.review_id)
    for status in ("'approved'", "NULL"):  # "completed" is the only status that can follow
        with pytest.raises(sqlite3.IntegrityError, match="recorded action cannot be changed"):
            run_sql(database, FINISH.format(saved.review_id).replace("'completed'", status))
    for also in (
        "ticket_id = 'T-9'", "action_type = 'refund'", "order_id = 'SS-1059'", "amount_inr = 1", "reason = 'y'",
        "created_at = 'y'", "action_id = 99", "order_id = 'SS-1042', sku = 'HM-LMP-01'", "sku = 'HM-LMP-01'",
    ):  # fmt: skip
        with pytest.raises(sqlite3.IntegrityError, match="recorded action cannot be changed"):
            run_sql(database, FINISH.format(saved.review_id).replace(" WHERE", f", {also} WHERE"))
    run_sql(database, FINISH.format(saved.review_id))


# --- Older, damaged and newer databases ---------------------------------------


@pytest.mark.parametrize("parts", [0, FIRST_PARTS, SECOND_PARTS, THIRD_PARTS, FOURTH_PARTS])
def test_every_older_version_is_upgraded(built, parts):
    database = built(parts)
    before = contents(database)
    added = database.upgrade()
    assert contents(database) == before
    assert len(added) == ALL_PARTS - parts and registered(database) == historical(parts)
    assert database.schema_version() == storage.SCHEMA_VERSION == 2
    assert database.upgrade() == []


def damage(database, *statements):
    with closing(sqlite3.connect(database.path)) as connection:
        for statement in statements:
            connection.execute(statement)
        connection.commit()
    return database.path.read_bytes()


def assert_refused_without_a_trace(database, message, before):
    for _ in range(2):
        with pytest.raises(DatabaseError, match=message):
            database.upgrade()
        assert database.path.read_bytes() == before


@pytest.mark.parametrize("table", [*REVIEW_TABLES, *APPROVAL_TABLES])
def test_lost_table_is_never_recreated(database, table):
    escalate(database, "T-LATE")
    before = damage(database, f"DROP TABLE {table}")
    assert_refused_without_a_trace(database, f"has lost {table}", before)


@pytest.mark.parametrize("table", [*REVIEW_TABLES, *APPROVAL_TABLES])
def test_error_about_a_lost_table_never_suggests_a_reset(open_review, table):
    """A reset would delete everything else as well."""
    database, saved = open_review
    damage(database, f"DROP TABLE {table}")
    attempts = [
        lambda: database.list_open_reviews(order_id="SS-1042"),
        lambda: database.record_action(action("refund", amount=1799, ticket_id="T-9")),
        lambda: run_sql(database, FINISH.format(saved.review_id)),
        lambda: carry_out(database, approval(3)),
    ]
    errors = []
    for attempt in attempts:
        try:
            attempt()
        except (DatabaseError, sqlite3.IntegrityError) as error:
            errors.append(str(error))
    about_the_table = [error for error in errors if "no such table" in error]
    assert about_the_table and all("--upgrade" in e and "--reset" not in e for e in about_the_table)


@pytest.mark.parametrize("version", [1, 2])
def test_all_new_parts_removed_is_still_not_an_old_database(database, version):
    """Only the version in the file's header still tells the difference."""
    escalate(database, "T-LATE")
    as_older_version(database, parts=0)
    before = damage(database, f"PRAGMA user_version = {version}")
    assert_refused_without_a_trace(database, "has lost .*review_records.*reviews", before)


@pytest.mark.parametrize("parts", [FIRST_PARTS, SECOND_PARTS, THIRD_PARTS])
@pytest.mark.parametrize("table", REVIEW_TABLES)
def test_older_database_that_lost_a_table_is_refused(database, parts, table):
    as_older_version(database, parts)
    before = damage(database, f"DROP TABLE {table}")
    assert_refused_without_a_trace(database, f"has lost {table}", before)


def test_new_parts_without_the_version_are_refused(database):
    """For example after restoring from a text dump, which does not contain the version."""
    escalate(database, "T-LATE")
    before = damage(database, "DROP TABLE historical_escalations", "PRAGMA user_version = 0")
    assert_refused_without_a_trace(database, "not marked as upgraded", before)


def test_database_of_a_newer_program_is_refused(database):
    before = damage(database, "PRAGMA user_version = 3")
    assert_refused_without_a_trace(database, "version 3, but this program knows only 2", before)


def test_newest_parts_without_their_version_are_refused(database):
    before = damage(database, "DROP TRIGGER decision_against_a_remedy_is_remembered", "PRAGMA user_version = 1")
    assert_refused_without_a_trace(database, "not marked as upgraded", before)


@pytest.mark.parametrize("name", [n for n, (sql, _) in storage._expected_review_schema().items() if "CREATE TABLE" not in sql])
def test_lost_trigger_or_index_is_restored_without_registering_anything(database, name):
    escalate(database, "T-LATE")
    kind = "INDEX" if name.endswith("_key") else "TRIGGER"
    damage(database, f"DROP {kind} {name}")
    assert database.upgrade() == [name] and registered(database) == []
    assert database.upgrade() == []


def test_table_with_another_definition_is_refused(database):
    before = damage(database, "ALTER TABLE review_records ADD COLUMN note TEXT")
    assert_refused_without_a_trace(database, "'review_records' already exists with a different definition", before)


def test_missing_trigger_is_restored(database):
    run_sql(database, "DROP TRIGGER closed_review_is_final")
    assert database.upgrade() == ["closed_review_is_final"]


def test_simultaneous_upgrades_add_the_tables_once(old_database):
    before = contents(old_database)
    with ThreadPoolExecutor(4) as pool:
        added = list(pool.map(lambda _: len(old_database.upgrade()), range(4)))
    assert sorted(added) == [0, 0, 0, ALL_PARTS] and contents(old_database) == before


def test_locked_database_is_not_upgraded(old_database, monkeypatch):
    connect, before = sqlite3.connect, names(old_database)
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **{**k, "timeout": 0.2}))
    with old_database.transaction():
        with pytest.raises(DatabaseError, match="locked"):
            old_database.upgrade()
    assert names(old_database) == before


def test_other_database_is_not_upgraded(tmp_path):
    other = Database(tmp_path / "other.db")
    with closing(sqlite3.connect(other.path)) as connection:
        connection.execute("CREATE TABLE notes (text)")
    with pytest.raises(DatabaseError, match="not a ShopSense database"):
        other.upgrade()
    assert names(other) == {"notes"}


def test_reset_also_replaces_approvals_and_historical_escalations(two_items):
    assert try_directly(two_items, ALL_STEPS) is None
    two_items.reset(load_orders(), load_prior_actions())
    for table in (*REVIEW_TABLES, *APPROVAL_TABLES):
        assert run_sql(two_items, f"SELECT * FROM {table}") == []
    assert len(two_items.list_actions()) == 1 and two_items.upgrade() == []


def test_reset_works_on_older_and_damaged_databases(old_database):
    old_database.reset(load_orders(), load_prior_actions())
    assert old_database.upgrade() == []
    damage(old_database, "DROP TABLE review_records")
    old_database.reset(load_orders(), load_prior_actions())
    assert old_database.upgrade() == []


def test_reset_also_replaces_the_reviews(open_review):
    """Also closed ones. The triggers against deletion must not stop a reset."""
    database, saved = open_review
    reject_and_close(database, saved)
    waiting = database.save_review(review(escalate(database, "T-2")))
    database.reset(load_orders(), load_prior_actions())
    assert database.list_open_reviews() == [] and len(database.list_actions()) == 1
    assert database.get_review(saved.review_id) is None and database.get_review(waiting.review_id) is None
    assert database.upgrade() == []  # and it has every trigger again
    assert database.schema_version() == 2 and registered(database) == []
    assert database.save_review(review(escalate(database)))


# --- The command --------------------------------------------------------------


@pytest.fixture
def command(monkeypatch, capsys):
    """Run "python -m app.database" on a temporary database."""

    def run(database, *options):
        monkeypatch.setattr(storage, "get_database", lambda: database)
        monkeypatch.setattr("sys.argv", ["app.database", *options])
        storage.main()
        return capsys.readouterr().out

    return run


def test_upgrade_command_reports_what_it_did(old_database, command, no_reset):
    before = contents(old_database)
    first, second = command(old_database, "--upgrade"), command(old_database, "--upgrade")
    assert "Added to" in first and "review_orders" in first
    assert "Already up to date" in second
    for output in (first, second):
        assert "2 open escalation(s) without a review" in output
        assert "action 3, ticket T-2, order SS-1043" in output
        assert "action 4, ticket T-3, order not linked" in output
        assert "SS-1059" not in output  # it is only in the reason
    assert contents(old_database) == before


def test_upgrade_command_says_what_it_registered_and_restored(old_database, command):
    registers, warns = "registered as historical", "WARNING: these protections had been removed"
    first = command(old_database, "--upgrade")
    assert registers in first and warns not in first
    escalate(old_database, "T-LATE")
    damage(old_database, "DROP TRIGGER action_cannot_be_deleted")
    second = command(old_database, "--upgrade")
    assert warns in second and "action_cannot_be_deleted" in second and registers not in second
    assert "3 open escalation(s) without a review" in second


def test_upgrade_command_warns_only_about_what_was_removed(built, command):
    """The rules of version 2 are new in a database of version 1, so nobody removed them."""
    database = built(FOURTH_PARTS)
    first = command(database, "--upgrade")
    assert "decision_against_a_remedy_is_remembered" in first and "WARNING" not in first
    as_older_version(database, FOURTH_PARTS)
    damage(database, "DROP TRIGGER action_cannot_be_deleted")
    assert "WARNING: these protections had been removed" in command(database, "--upgrade")


def test_upgrade_command_refuses_a_damaged_database(database, command, no_reset):
    before = damage(database, "DROP TABLE historical_escalations")
    with pytest.raises(SystemExit, match="has lost historical_escalations") as stopped:
        command(database, "--upgrade")
    assert "Do not use --reset" in str(stopped.value) and database.path.read_bytes() == before


def test_upgrade_command_is_quiet_without_escalations(database, command):
    assert command(database, "--upgrade").strip() == "Already up to date."


def test_failed_upgrade_command_warns_against_resetting(old_database, command, no_reset):
    run_sql(old_database, "CREATE TABLE reviews (review_id INTEGER)")
    before = contents(old_database)
    with pytest.raises(SystemExit, match="Do not use --reset") as stopped:
        command(old_database, "--upgrade")
    assert "Your existing data was not changed" in str(stopped.value)
    assert contents(old_database) == before


def test_upgrade_command_does_not_create_a_database(tmp_path, command):
    with pytest.raises(SystemExit, match="nothing to upgrade"):
        command(Database(tmp_path / "missing.db"), "--upgrade")
    assert list(tmp_path.iterdir()) == []


def test_reset_and_upgrade_cannot_be_combined(old_database, command):
    before = contents(old_database)
    with pytest.raises(SystemExit):
        command(old_database, "--upgrade", "--reset")
    assert contents(old_database) == before


def test_command_without_options_still_refuses_to_replace_data(old_database, command):
    before = contents(old_database)
    with pytest.raises(SystemExit):
        command(old_database)
    assert contents(old_database) == before
