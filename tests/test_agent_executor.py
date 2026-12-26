"""Tests for recording actions: database transactions, and executing a decision.

Offline: only temporary databases are used, and "executing" means writing a row to one of
them. Some tests start separate Python processes, because a lock that works only between
threads would not protect the API and the command from each other.
"""

import multiprocessing
import os
import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import business_rules as rules
from app.agent import __main__ as command
from app.agent import agent, executor, tools, workflow
from app.agent.actions import Handling, plan_actions
from app.agent.decisions import ActionProposal, TicketDecision, check_proposals
from app.agent.executor import ExecutionResult, execute_decision
from app.agent.policy_rules import PolicyVerdict
from app.agent.tools import ReadOnlyDatabase
from app.database import Database, DatabaseError, DuplicateActionError, InvalidActionError
from app.llm import LLMUnavailableError
from app.schemas import ActionStatus, ActionType, Decision, NewAction, Ticket
from tests.test_agent_actions import BUYER, decided, orders_of
from tests.test_agent_decisions import custom_database
from tests.test_agent_tools import ORDERS, TICKETS, TODAY, FakeRetriever, passage, proposal, ticket_about
from tests.test_database import as_older_version
from tests.test_agent_workflow import FakeAgent, FakeClassifier, checks, looks_up, request_in, triaged

LIMIT = rules.REFUND_AUTO_APPROVE_LIMIT_INR
NEHA = "neha.gupta@example.com"  # owns SS-1056
LAMPS = proposal(order_id="SS-1056", items=[("HM-LMP-01", 2)])  # ₹3,598
EARBUDS = proposal(order_id="SS-1056", items=[("EL-BUD-01", 1)])  # ₹2,499, together over the limit


# --- Helpers ------------------------------------------------------------------


def new_ticket(ticket_id, *order_ids, email):
    text = f"About {' and '.join(order_ids)}, please help."
    return ticket_about(text, email).model_copy(update={"ticket_id": ticket_id})


def run(database, ticket_id, claims, *order_ids, email=None, today=TODAY, **kwargs):
    """Decide a ticket with the real workflow, then execute the decision."""
    ticket = new_ticket(ticket_id, *order_ids, email=email or ORDERS[order_ids[0]].customer_email)
    decision = decided(database, ticket, claims, order_ids=order_ids, **kwargs)
    return execute_decision(ticket, decision, database=database, today=today)


def types(result):
    return [record.action_type.value for record in result.records]


def rows(database, ticket_id):
    return database.list_actions(ticket_id=ticket_id)


def note(ticket_id="T-1", **changes):
    """An escalation, the simplest valid action."""
    return NewAction(ticket_id=ticket_id, action_type="escalation", reason="x", **changes)


def refund(sku="HM-LMP-01", amount=1_799, order_id="SS-1042", ticket_id="T-1"):
    return NewAction(
        ticket_id=ticket_id, action_type="refund", order_id=order_id, sku=sku, amount_inr=amount, reason="x"
    )


def owned_by_one_customer(database):
    with database._connect() as connection:
        connection.execute("UPDATE orders SET customer_email = ?", (BUYER,))


@pytest.fixture
def impatient(monkeypatch):
    """Wait 0.3 seconds for a lock, not 10."""
    connect = sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: connect(*a, **{**k, "timeout": 0.3}))
    return connect


# --- Database.transaction -----------------------------------------------------


def test_transaction_saves_every_step_at_the_end(database):
    with database.transaction() as tx:
        tx.record_action(refund())
        tx.record_action(note())
        assert len(tx.list_actions(ticket_id="T-1")) == 2  # visible inside
        assert rows(database, "T-1") == []  # but not to anybody else yet
    assert len(rows(database, "T-1")) == 2


@pytest.mark.parametrize("error", [TypeError("a bug"), DatabaseError("ours"), KeyboardInterrupt()])
def test_any_error_undoes_every_step(database, error):
    with pytest.raises(type(error)) as caught:
        with database.transaction() as tx:
            tx.record_action(refund())
            tx.record_action(NewAction(ticket_id="T-1", action_type="cancellation", order_id="SS-1048", reason="x"))
            raise error
    assert caught.value is error
    assert rows(database, "T-1") == []
    assert database.get_order("SS-1048") == ORDERS["SS-1048"]  # the order's status too


@pytest.mark.parametrize(
    "second, error",
    [
        (refund(), DuplicateActionError),
        (refund(sku="NO-SUCH-ITEM"), InvalidActionError),
        (NewAction(ticket_id="T-1", action_type="cancellation", order_id="SS-1049", reason="x"), InvalidActionError),
    ],
    ids=["duplicate", "unknown item", "already dispatched"],
)
def test_failing_second_step_undoes_the_first(database, second, error):
    with pytest.raises(error):
        with database.transaction() as tx:
            tx.record_action(refund())
            tx.record_action(second)
    assert rows(database, "T-1") == []


def test_an_error_that_is_caught_inside_still_saves_nothing(database):
    """Carrying on after a failed step must not save the half that worked."""
    with pytest.raises(DatabaseError, match="nothing was saved"):
        with database.transaction() as tx:
            tx.record_action(refund())
            try:
                tx.record_action(refund())
            except DuplicateActionError:
                pass
            tx.record_action(note())
    assert rows(database, "T-1") == []


def test_every_operation_uses_the_same_connection(database, monkeypatch):
    opened, statements = [], []
    connect = sqlite3.connect

    def watched(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        opened.append(connection)
        return connection

    monkeypatch.setattr(sqlite3, "connect", watched)
    with database.transaction() as tx:
        used = []
        for _ in range(2):
            with tx._connect() as connection:
                used.append(connection)
        tx.get_order("SS-1042")
        tx.list_actions()
        tx.total_returned_inr("SS-1042")
        tx.record_action(refund())
    assert len(opened) == 1 and used == [opened[0], opened[0]]
    # One BEGIN before the first read, one COMMIT after the last write.
    assert statements[1] == "BEGIN IMMEDIATE" and statements[-1] == "COMMIT"
    assert sum(s.startswith(("BEGIN", "COMMIT", "ROLLBACK")) for s in statements) == 2
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


def test_executing_a_decision_uses_one_connection_for_everything(database, monkeypatch):
    """Is it recorded, the orders, the policy check, the history, and the records."""
    ticket = new_ticket("T-1", "SS-1042", email=ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    opened, connect = [], sqlite3.connect

    def watched(path, *args, **kwargs):
        opened.append(path)
        return connect(path, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", watched)
    assert types(execute_decision(ticket, decision, database=database, today=TODAY)) == ["refund"]
    # Checking policy uses temporary in-memory databases for the planned records, if any.
    assert [path for path in opened if str(path) == str(database.path)] == [database.path]


def test_methods_give_the_same_answers_inside_a_transaction(database):
    with database.transaction() as tx:
        for order_id in [*ORDERS, "ss1042", "SS-9999"]:
            inside = tx.get_order(order_id), tx.list_actions(order_id=order_id), tx.total_returned_inr(order_id)
            assert inside == (
                database.get_order(order_id),
                database.list_actions(order_id=order_id),
                database.total_returned_inr(order_id),
            )


def test_transaction_cannot_reset_or_contain_another(database):
    for misuse in (lambda tx: tx.reset([], []), lambda tx: tx.transaction().__enter__()):
        with pytest.raises(DatabaseError):
            with database.transaction() as tx:
                tx.record_action(note())
                misuse(tx)
        assert rows(database, "T-1") == []
    assert len(database.list_actions()) == 1  # the demo data is still there


def test_transaction_does_not_create_a_missing_database(tmp_path):
    with pytest.raises(DatabaseError, match="no database"):
        with Database(tmp_path / "missing.db").transaction():
            raise AssertionError("not reached")
    assert list(tmp_path.iterdir()) == []


def test_second_writer_gives_up_and_a_reader_does_not_wait(database, impatient):
    with database.transaction() as tx:
        tx.record_action(note())
        assert ReadOnlyDatabase(database.path).get_order("SS-1042") == ORDERS["SS-1042"]
        with pytest.raises(DatabaseError, match="locked"):
            with database.transaction():
                raise AssertionError("not reached")
        with pytest.raises(DatabaseError, match="locked"):
            database.record_action(note("T-2"))
    assert len(rows(database, "T-1")) == 1 and rows(database, "T-2") == []


# --- Executing one decision ---------------------------------------------------


def test_permitted_refund_is_recorded(database):
    result = run(database, "T-1", [proposal()], "SS-1042")
    [record] = result.records
    assert (record.action_type, record.amount_inr, record.status) == ("refund", 1_799, ActionStatus.COMPLETED)
    assert not result.already_recorded and result.plan.decision == Decision.RESOLVE
    assert rows(database, "T-1") == result.records


def test_cancellation_also_changes_the_order(database):
    run(database, "T-1", [proposal("cancellation", "SS-1048", None)], "SS-1048")
    assert database.get_order("SS-1048").status == "cancelled"


def test_nothing_is_recorded_while_the_customer_must_answer(database):
    result = run(database, "T-1", [proposal(order_id="SS-1056", items=[("HM-LMP-01", None)])], "SS-1056")
    assert result.plan.decision == Decision.ASK_CUSTOMER
    assert result.records == [] and rows(database, "T-1") == []


@pytest.mark.parametrize("triage, linked", [(triaged(urgency="critical"), "SS-1042"), (LLMUnavailableError("x"), "SS-1042")])
def test_ticket_that_was_not_investigated_is_handed_to_a_person(database, triage, linked):
    """The order is found in the ticket's text, also if triage failed."""
    [record] = run(database, "T-1", [], "SS-1042", triage=triage).records
    assert (record.action_type, record.order_id, record.status) == ("escalation", linked, ActionStatus.PENDING_REVIEW)


def test_another_customers_order_is_not_named(database):
    critical = triaged(urgency="critical")
    [record] = run(database, "T-1", [], "SS-1043", email="stranger@example.com", triage=critical).records
    assert record.order_id is None and "SS-1043" not in record.reason


def test_decision_for_another_ticket_is_a_programming_error(database):
    ticket = new_ticket("T-1", "SS-1042", email=ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    other = ticket.model_copy(update={"ticket_id": "T-2"})
    with pytest.raises(ValueError, match="T-1, not T-2"):
        execute_decision(other, decision, database=database, today=TODAY)
    assert len(database.list_actions()) == 1


@pytest.mark.parametrize("ticket_id", TICKETS)
def test_every_sample_ticket_is_recorded_as_expected_and_only_once(database, ticket_id):
    ticket, expected = TICKETS[ticket_id], TICKETS[ticket_id].expected
    cited = [f"{doc}#x" for doc in expected.source_doc_ids if doc != "support-escalation-guide"]
    decision = workflow.TicketWorkflow(
        FakeClassifier(triaged(expected.primary_intent, urgency=expected.urgency)),
        FakeRetriever([passage(chunk_id) for chunk_id in cited]),
        FakeAgent(*[looks_up(i) for i in expected.order_ids], proposals=request_in(ticket_id), cited=cited),
        database,
        TODAY,
    ).decide(ticket)
    first = execute_decision(ticket, decision, database=database, today=TODAY)
    assert [record.action_type for record in first.records] == expected.action_types
    assert sum(record.amount_inr for record in first.records) == expected.amount_inr
    after = database.list_actions()
    assert len(after) == 1 + len(expected.action_types)  # one was there before
    assert not any("@" in record.reason for record in first.records)

    second = execute_decision(ticket, decision, database=database, today=TODAY)
    assert second.records == first.records
    assert second.already_recorded == bool(first.records)
    assert database.list_actions() == after


# --- Running a ticket again ---------------------------------------------------


def test_repeated_escalation_is_recorded_once(database):
    results = [run(database, "T-1", [proposal(order_id="SS-1043")], "SS-1043") for _ in range(3)]
    assert [r.already_recorded for r in results] == [False, True, True]
    assert results[0].records == results[1].records == results[2].records
    assert types(results[0]) == ["escalation"] and len(rows(database, "T-1")) == 1


def test_a_ticket_cannot_be_repeated_until_the_answer_is_yes(database):
    """The model may answer differently each time. The first record stands."""
    unsure = FakeAgent(looks_up("SS-1042"), decision="escalate", proposals=[proposal()])
    first = run(database, "T-1", [], "SS-1042", agent=unsure)
    second = run(database, "T-1", [proposal()], "SS-1042")
    assert types(first) == types(second) == ["escalation"]
    assert database.total_returned_inr("SS-1042") == 0


def test_a_recorded_refund_is_not_followed_by_an_escalation(database):
    run(database, "T-1", [proposal()], "SS-1042")
    result = run(database, "T-1", [], "SS-1042", triage=triaged(urgency="critical"))
    assert result.already_recorded and types(result) == ["refund"]


def test_the_same_claim_on_a_new_ticket_is_refused_by_policy(database):
    run(database, "T-1", [proposal()], "SS-1042")
    result = run(database, "T-2", [proposal()], "SS-1042")
    assert result.plan.actions[0].handling == Handling.PROHIBITED
    assert result.records == [] and database.total_returned_inr("SS-1042") == 1_799


# --- Something changed since the decision -------------------------------------


def held_after(database, ticket_id, claims, *order_ids, change, email=None, today=TODAY):
    """Decide, then let something happen, then execute."""
    ticket = new_ticket(ticket_id, *order_ids, email=email or ORDERS[order_ids[0]].customer_email)
    decision = decided(database, ticket, claims, order_ids=order_ids)
    assert decision.permitted_actions
    change(database)
    return execute_decision(ticket, decision, database=database, today=today)


def sql(statement):
    def change(database):
        with database._connect() as connection:
            connection.execute(statement)

    return change


def without_protection(statement):
    """Make a change to an action that the database refuses, to test the code behind it."""

    def change(database):
        with pytest.raises(sqlite3.IntegrityError, match="recorded action cannot be changed"):
            sql(statement)(database)
        sql("DROP TRIGGER action_cannot_be_changed")(database)
        sql(statement)(database)
        assert database.upgrade() == ["action_cannot_be_changed"]

    return change


@pytest.mark.parametrize(
    "claims, order_id, change",
    [
        ([proposal()], "SS-1042", lambda db: db.record_action(refund(ticket_id="T-0"))),
        ([EARBUDS], "SS-1056", lambda db: db.record_action(refund("HM-LMP-01", 3_598, "SS-1056", "T-0"))),
        ([proposal()], "SS-1042", sql("UPDATE order_items SET unit_price_inr = 1800 WHERE order_id = 'SS-1042'")),
        ([proposal()], "SS-1042", sql("UPDATE orders SET customer_email = 'new@example.com' WHERE order_id = 'SS-1042'")),
        (
            [proposal("cancellation", "SS-1048", None)],
            "SS-1048",
            sql("UPDATE orders SET status = 'shipped', shipped_date = '2026-12-23', tracking_number = 'X' "
                "WHERE order_id = 'SS-1048'"),
        ),
    ],
    ids=["already refunded", "limit used up", "other amount", "other owner", "dispatched"],
)  # fmt: skip
def test_changed_policy_result_is_escalated(database, claims, order_id, change):
    result = held_after(database, "T-1", claims, order_id, change=change)
    assert types(result) == ["escalation"]
    assert "different result than when the ticket was decided" in result.records[0].reason
    assert result.plan.actions[0].handling == Handling.NEEDS_APPROVAL


def test_a_changed_verdict_alone_is_a_change(database):
    ticket = new_ticket("T-1", "SS-1042", email=ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    [before] = decision.permitted_actions
    now = before.model_copy(
        update={"result": before.result.model_copy(update={"verdict": PolicyVerdict.NEEDS_REVIEW})}
    )
    plan = plan_actions(decision, orders_of(database, ticket, ["SS-1042"]), rechecked=[now])
    assert [record.action_type for record in plan.records] == [ActionType.ESCALATION]


def test_other_items_for_the_same_total_are_a_change(database):
    ticket = new_ticket("T-1", "SS-1042", email=ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    [before] = decision.permitted_actions
    [item] = before.result.approved_items
    other = before.result.model_copy(update={"approved_items": [item.model_copy(update={"sku": "OTHER"})]})
    now = before.model_copy(update={"result": other})
    plan = plan_actions(decision, orders_of(database, ticket, ["SS-1042"]), rechecked=[now])
    assert [record.action_type for record in plan.records] == [ActionType.ESCALATION]


@pytest.mark.parametrize(
    "claim, order_id",
    [(proposal("cancellation", "SS-1048", None), "SS-1048"), (proposal(), "SS-1042")],
    ids=["cancellation", "refund"],
)
@pytest.mark.parametrize("difference", [1, -1])
def test_a_changed_amount_alone_is_a_change(database, monkeypatch, claim, order_id, difference):
    """The verdict and the approved items are the same, and only the total differs.

    PolicyResult itself rejects such a total, so the test has to go around that check. The
    executor must not depend on it: a cancellation records the total, not the item amounts.
    """
    check = executor.check_proposals

    def other_total(*args, **kwargs):
        [now] = check(*args, **kwargs)
        total = now.result.amount_inr + difference
        return [now.model_copy(update={"result": now.result.model_copy(update={"amount_inr": total})})]

    monkeypatch.setattr(executor, "check_proposals", other_total)
    result = held_after(database, "T-1", [claim], order_id, change=lambda db: None)
    assert types(result) == ["escalation"] and result.records[0].amount_inr == 0
    assert "different result than when the ticket was decided" in result.records[0].reason
    assert database.get_order(order_id) == ORDERS[order_id]  # not cancelled
    assert database.total_returned_inr(order_id) == 0


@pytest.mark.parametrize(
    "change",
    [
        "UPDATE order_items SET unit_price_inr = 1600 WHERE order_id = 'SS-1048'",  # was ₹1,599
        "UPDATE orders SET payment_method = 'cod' WHERE order_id = 'SS-1048'",  # nothing to return
    ],
    ids=["other price", "nothing was paid"],
)
def test_cancellation_whose_amount_really_changed_is_escalated(database, change):
    claim = proposal("cancellation", "SS-1048", None)
    result = held_after(database, "T-1", [claim], "SS-1048", change=sql(change))
    assert types(result) == ["escalation"]
    assert database.get_order("SS-1048").status == "processing"


def test_window_that_closed_in_the_meantime_is_escalated(database):
    """SS-1042 was delivered on 20 December, so 27 December is the last day."""
    nothing = lambda db: None  # noqa: E731
    late = held_after(database, "T-1", [proposal()], "SS-1042", change=nothing, today=date(2026, 12, 28))
    assert types(late) == ["escalation"]


def test_a_message_that_only_counts_days_is_not_a_change(database):
    """"9 days late" becomes "10 days late" after midnight. The outcome is the same."""
    claim = proposal("refund", "SS-1046", "late_delivery")
    result = held_after(
        database, "T-1", [claim], "SS-1046", change=lambda db: None, today=TODAY + timedelta(days=1)
    )
    assert types(result) == ["refund"]


# --- Open reviews -------------------------------------------------------------


def test_new_ticket_cannot_take_part_of_a_claim_under_review(database):
    """T-015 asks for ₹6,097, which a person must review. The lamps alone would be allowed."""
    assert types(run(database, "T-1", [LAMPS, EARBUDS], "SS-1056")) == ["escalation"]
    result = run(database, "T-2", [LAMPS], "SS-1056")
    assert types(result) == ["escalation"]
    assert result.records[0].reason == "SS-1056 is waiting for a person's review"
    assert database.total_returned_inr("SS-1056") == 0


@pytest.mark.parametrize(
    "claim", [proposal(), proposal("replacement"), proposal("return_pickup", reason="unwanted", meets_return_condition=True)]
)
def test_open_review_holds_every_kind_of_action_on_its_order(database, claim):
    database.record_action(note("T-0", order_id="SS-1042"))
    assert types(run(database, "T-1", [claim], "SS-1042")) == ["escalation"]


def test_open_review_does_not_block_other_orders_of_the_same_customer(database):
    owned_by_one_customer(database)
    run(database, "T-1", [LAMPS, EARBUDS], "SS-1056", email=BUYER)
    assert types(run(database, "T-2", [proposal()], "SS-1042", email=BUYER)) == ["refund"]
    assert types(run(database, "T-3", [LAMPS], "SS-1056", email=BUYER)) == ["escalation"]


def test_in_one_ticket_only_the_order_under_review_needs_approval(database):
    """The other action is fine, but a ticket is never carried out in part."""
    owned_by_one_customer(database)
    database.record_action(note("T-0", order_id="SS-1056"))
    result = run(database, "T-1", [LAMPS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    assert [a.handling for a in result.plan.actions] == [Handling.NEEDS_APPROVAL, Handling.RECOMMENDED]
    assert types(result) == ["escalation"]


def test_escalated_ticket_puts_only_the_affected_order_under_review(database):
    """SS-1056 is under review. A ticket about it and SS-1042 waits, but SS-1042 stays free."""
    owned_by_one_customer(database)
    run(database, "T-1", [LAMPS, EARBUDS], "SS-1056", email=BUYER)

    both = run(database, "T-2", [LAMPS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    assert [a.handling for a in both.plan.actions] == [Handling.NEEDS_APPROVAL, Handling.RECOMMENDED]
    [review] = both.records  # nothing was carried out in part
    assert (review.action_type, review.order_id) == ("escalation", "SS-1056")
    assert "SS-1042" not in review.reason

    assert types(run(database, "T-3", [proposal()], "SS-1042", email=BUYER)) == ["refund"]
    assert types(run(database, "T-4", [LAMPS], "SS-1056", email=BUYER)) == ["escalation"]
    assert database.total_returned_inr("SS-1056") == 0


HELD = {
    "faulty but not delivered": ([proposal(order_id="SS-1048", reason="faulty")], "SS-1048"),
    "policy review": ([proposal(order_id="SS-1056", items=[("HM-LMP-01", 2), ("EL-BUD-01", 1)])], "SS-1056"),
    "safety report": ([proposal(order_id="SS-1056", reason="safety")], "SS-1056"),
    "limit together": ([LAMPS, EARBUDS], "SS-1056"),
}


@pytest.mark.parametrize("order_ids_reversed", [False, True])
@pytest.mark.parametrize("claims, affected", HELD.values(), ids=HELD)
def test_every_kind_of_review_names_only_its_own_order(database, claims, affected, order_ids_reversed):
    owned_by_one_customer(database)
    order_ids = [affected, "SS-1042"][:: -1 if order_ids_reversed else 1]
    [review] = run(database, "T-1", [*claims, proposal()], *order_ids, email=BUYER).records
    assert (review.action_type, review.order_id) == ("escalation", affected)
    assert "SS-1042" not in review.reason
    assert types(run(database, "T-2", [proposal()], "SS-1042", email=BUYER)) == ["refund"]


def test_two_affected_orders_are_both_named_and_the_third_is_not(database):
    owned_by_one_customer(database)
    for number, order_id in enumerate(["SS-1056", "SS-1059"]):
        database.record_action(note(f"T-0{number}", order_id=order_id))
    claims = [LAMPS, proposal(), proposal(order_id="SS-1059", reason="faulty")]
    [review] = run(database, "T-1", claims, "SS-1056", "SS-1042", "SS-1059", email=BUYER).records
    assert review.order_id is None
    assert review.reason.endswith("(orders SS-1056, SS-1059)") and "SS-1042" not in review.reason
    assert types(run(database, "T-2", [proposal()], "SS-1042", email=BUYER)) == ["refund"]


def test_changed_action_puts_only_its_own_order_under_review(database):
    owned_by_one_customer(database)
    earlier = refund("HM-LMP-01", 3_598, "SS-1056", "T-0")
    result = held_after(
        database, "T-1", [LAMPS, proposal()], "SS-1056", "SS-1042",
        change=lambda db: db.record_action(earlier), email=BUYER,
    )  # fmt: skip
    assert [(r.action_type, r.order_id) for r in result.records] == [("escalation", "SS-1056")]
    assert types(run(database, "T-2", [proposal()], "SS-1042", email=BUYER)) == ["refund"]


def test_order_that_now_belongs_to_somebody_else_is_not_named(database):
    """And the customer's other order does not take its place."""
    owned_by_one_customer(database)
    moved = sql("UPDATE orders SET customer_email = 'new@example.com' WHERE order_id = 'SS-1056'")
    result = held_after(
        database, "T-1", [LAMPS, proposal()], "SS-1056", "SS-1042", change=moved, email=BUYER
    )
    [review] = result.records
    assert review.order_id is None and "SS-" not in review.reason
    assert types(run(database, "T-2", [proposal()], "SS-1042", email=BUYER)) == ["refund"]


@pytest.mark.parametrize("order_id", [None, "", "SS-9999"], ids=["none", "empty", "unknown order"])
def test_safety_report_without_a_known_order_puts_every_order_under_review(database, order_id):
    """Nobody knows yet which order it is about, so none may be treated as unaffected."""
    owned_by_one_customer(database)
    report = proposal(order_id=order_id, reason="safety")
    [review] = run(database, "T-1", [report], "SS-1042", "SS-1059", "SS-9999", email=BUYER).records
    assert review.reason == "action_needs_review (orders SS-1042, SS-1059)"
    assert types(run(database, "T-2", [proposal()], "SS-1042", email=BUYER)) == ["escalation"]


@pytest.mark.parametrize("third, named", [
    (proposal(order_id="SS-1059", reason="faulty"), "SS-1042, SS-1059"),  # allowed, but now in doubt
    (proposal(order_id="SS-1059", reason="accidental_damage"), None),  # prohibited, so not in question
], ids=["in doubt", "prohibited"])  # fmt: skip
def test_conflicting_actions_name_the_orders_whose_actions_need_approval(database, third, named):
    owned_by_one_customer(database)
    conflict = [proposal(), proposal("replacement")]  # two remedies for the same item
    result = run(database, "T-1", [*conflict, third], "SS-1042", "SS-1059", email=BUYER)
    [review] = result.records
    if named:
        assert review.reason == f"conflicting_actions (orders {named})"
    else:
        assert (review.order_id, review.reason) == ("SS-1042", "conflicting_actions")


def test_contradictory_investigation_means_the_whole_ticket(database):
    """The agent checked one story and proposed another, so nothing it found is reliable."""
    owned_by_one_customer(database)
    agent = FakeAgent(
        looks_up("SS-1042"),
        looks_up("SS-1059"),
        checks(proposal(reason="accidental_damage")),
        proposals=[proposal(reason="arrived_damaged")],
    )
    [review] = run(database, "T-1", [], "SS-1042", "SS-1059", email=BUYER, agent=agent).records
    assert review.reason == "conflicting_actions (orders SS-1042, SS-1059)"


def test_affected_order_is_found_however_the_agent_wrote_its_id(database):
    owned_by_one_customer(database)
    database.record_action(note("T-0", order_id="SS-1056"))
    claims = [LAMPS | {"order_id": "ss1056"}, proposal()]
    [review] = run(database, "T-1", claims, "SS-1056", "SS-1042", email=BUYER).records
    assert review.order_id == "SS-1056"


def test_agent_that_asks_for_a_person_means_the_whole_ticket(database):
    owned_by_one_customer(database)
    unsure = FakeAgent(looks_up("SS-1042"), looks_up("SS-1059"), decision="escalate", proposals=[proposal()])
    [review] = run(database, "T-1", [], "SS-1042", "SS-1059", email=BUYER, agent=unsure).records
    assert review.reason == "agent_escalated (orders SS-1042, SS-1059)"


def test_review_of_several_orders_holds_each_of_them_and_no_other(database):
    """One record cannot be linked to two orders, so its reason lists them."""
    owned_by_one_customer(database)
    critical = triaged(urgency="critical")
    [review] = run(database, "T-1", [], "SS-1042", "SS-1059", email=BUYER, triage=critical).records
    assert review.order_id is None and review.reason == "critical_ticket (orders SS-1042, SS-1059)"
    for ticket_id, claim, expected in [
        ("T-2", proposal(), "escalation"),
        ("T-3", proposal(order_id="SS-1059", reason="faulty"), "escalation"),
        ("T-4", proposal("cancellation", "SS-1048", None), "cancellation"),
    ]:
        assert types(run(database, ticket_id, [claim], claim["order_id"], email=BUYER)) == [expected]


@pytest.mark.parametrize("earlier", [
    note("T-0", order_id="SS-1043"),
    note("T-0"),
    NewAction(ticket_id="T-0", action_type="replacement", order_id="SS-1050", sku="HM-DIF-01", reason="SS-1042"),
], ids=["other order", "no order", "not a review"])  # fmt: skip
def test_unrelated_records_do_not_hold_anything(database, earlier):
    database.record_action(earlier)
    assert types(run(database, "T-1", [proposal()], "SS-1042")) == ["refund"]


def test_only_an_escalation_counts_as_a_review(database):
    """Other actions are never pending today, so this protects a later change."""
    database.record_action(refund(ticket_id="T-0", order_id="SS-1056", amount=3_598))
    without_protection("UPDATE actions SET status = 'pending_review' WHERE ticket_id = 'T-0'")(database)
    small = proposal("replacement", "SS-1056", items=[("EL-BUD-01", 1)])
    assert types(run(database, "T-1", [small], "SS-1056")) == ["replacement"]


def test_a_finished_review_no_longer_holds_the_order(database):
    """Without a closed review, an escalation can be finished only if the protection is removed."""
    database.record_action(note("T-0", order_id="SS-1042"))
    without_protection("UPDATE actions SET status = 'completed' WHERE ticket_id = 'T-0'")(database)
    assert types(run(database, "T-1", [proposal()], "SS-1042")) == ["refund"]


# --- Replacements on earlier tickets ------------------------------------------


@pytest.mark.parametrize("second_price, expected", [(1_000, "replacement"), (1_001, "escalation")])
def test_earlier_replacements_count_towards_the_value(tmp_path, second_price, expected):
    db = custom_database(tmp_path, LIMIT - 1_000, second_price)

    def replace(number):
        return proposal("replacement", "SS-3000", items=[(f"ITEM-{number}", 1)])

    assert types(run(db, "T-1", [replace(0)], "SS-3000", email=BUYER)) == ["replacement"]
    result = run(db, "T-2", [replace(1)], "SS-3000", email=BUYER)
    assert types(result) == [expected]
    if expected == "escalation":
        assert "worth ₹5,001" in result.records[0].reason


def test_replacements_on_other_orders_do_not_count(database):
    owned_by_one_customer(database)
    run(database, "T-1", [proposal("replacement", "SS-1059", "faulty")], "SS-1059", email=BUYER)  # ₹5,000
    assert types(run(database, "T-2", [proposal("replacement")], "SS-1042", email=BUYER)) == ["replacement"]


def test_plan_without_history_works_as_before(database):
    ticket = new_ticket("T-1", "SS-1042", email=ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    orders = orders_of(database, ticket, ["SS-1042"])
    assert plan_actions(decision, orders) == plan_actions(
        decision, orders, history=[], rechecked=decision.permitted_actions
    )
    with pytest.raises(ValueError, match="one result for each"):
        plan_actions(decision, orders, rechecked=[])


# --- Failures: never a result, never a half ticket ----------------------------


@pytest.fixture
def two_refunds(tmp_path):
    """A ticket whose decision permits two refunds, and its database."""
    db = custom_database(tmp_path, 1_000, 2_000)
    claims = [proposal(order_id="SS-3000", items=[(f"ITEM-{n}", 1)]) for n in range(2)]
    ticket = new_ticket("T-1", "SS-3000", email=BUYER)
    decision = decided(db, ticket, claims, order_ids=["SS-3000"])
    assert len(decision.permitted_actions) == 2
    return db, ticket, decision


def attempt(two_refunds, error=DatabaseError):
    """Execute, expecting an error. Returns what is in the database afterwards."""
    db, ticket, decision = two_refunds
    result = None
    with pytest.raises(error):
        result = execute_decision(ticket, decision, database=db, today=TODAY)
    assert result is None  # there is no result that could look like success
    return db.list_actions()


def test_both_records_are_saved_if_nothing_fails(two_refunds):
    db, ticket, decision = two_refunds
    assert types(execute_decision(ticket, decision, database=db, today=TODAY)) == ["refund", "refund"]


@pytest.mark.parametrize("sku", ["ITEM-0", "ITEM-1"])
def test_database_refuses_the_first_or_second_record(two_refunds, sku):
    """A real refusal by SQLite, not a simulated one."""
    db, ticket, decision = two_refunds
    sql(f"CREATE TRIGGER refuse BEFORE INSERT ON actions WHEN NEW.sku = '{sku}' "
        "BEGIN SELECT RAISE(ABORT, 'refused'); END")(db)  # fmt: skip
    assert attempt(two_refunds) == []
    sql("DROP TRIGGER refuse")(db)
    # Nothing is left behind, so the ticket can be executed later.
    assert len(execute_decision(ticket, decision, database=db, today=TODAY).records) == 2


@pytest.mark.parametrize("failing_call", [1, 2])
@pytest.mark.parametrize("error", [DatabaseError("disk error"), RuntimeError("a bug")])
def test_error_while_recording(two_refunds, monkeypatch, failing_call, error):
    calls, original = [], Database.record_action

    def record(self, action):
        calls.append(action)
        if len(calls) == failing_call:
            raise error
        return original(self, action)

    monkeypatch.setattr(Database, "record_action", record)
    assert attempt(two_refunds, type(error)) == []


def test_error_while_checking_policy_again(two_refunds, monkeypatch):
    def broken(*args, **kwargs):
        raise DatabaseError("disk error")

    monkeypatch.setattr(executor, "check_proposals", broken)
    assert attempt(two_refunds) == []


def test_failure_at_the_very_last_moment(two_refunds, impatient):
    """Every record was written, but a long read by another program blocks the COMMIT."""
    db, _, _ = two_refunds
    with closing(impatient(db.path)) as reader:
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM orders").fetchone()
        with pytest.raises(DatabaseError, match="locked"):
            execute_decision(*two_refunds[1:], database=db, today=TODAY)
    assert db.list_actions() == []


def test_locked_database(two_refunds, impatient):
    db, _, _ = two_refunds
    with closing(impatient(db.path)) as other:
        other.execute("BEGIN IMMEDIATE")
        with pytest.raises(DatabaseError, match="locked"):
            execute_decision(*two_refunds[1:], database=db, today=TODAY)
    assert db.list_actions() == []


def test_missing_database_is_not_created(two_refunds, tmp_path):
    missing = Database(tmp_path / "missing.db")
    with pytest.raises(DatabaseError):
        execute_decision(*two_refunds[1:], database=missing, today=TODAY)
    assert not missing.path.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"records": []},
        {"already_recorded": True},
        {"plan": None},
        {"ticket_id": "T-2"},
        {"plan": None, "already_recorded": True, "records": []},
    ],
)
def test_a_result_cannot_claim_something_else(database, change):
    result = run(database, "T-1", [proposal()], "SS-1042")
    with pytest.raises(ValidationError):
        ExecutionResult(**{name: getattr(result, name) for name in ExecutionResult.model_fields} | change)


# --- Threads ------------------------------------------------------------------


def test_the_same_ticket_eight_times_at_once(database):
    ticket = new_ticket("T-1", "SS-1056", email=NEHA)
    decision = decided(database, ticket, [LAMPS], order_ids=["SS-1056"])
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: execute_decision(ticket, decision, database=database, today=TODAY), range(8)))
    assert Counter(r.already_recorded for r in results) == {False: 1, True: 7}
    assert len(rows(database, "T-1")) == 1


# --- Separate processes -------------------------------------------------------

PROCESSES = multiprocessing.get_context("spawn")  # a fresh Python each time, on every system


def execute_in_process(path, ticket, decision, barrier, results):
    """Runs in another process. The pause makes sure that the others arrive meanwhile."""
    plan = executor._plan

    def slow_plan(*args):
        time.sleep(0.3)
        return plan(*args)

    executor._plan = slow_plan
    barrier.wait(timeout=120)
    result = execute_decision(
        Ticket.model_validate_json(ticket),
        TicketDecision.model_validate_json(decision),
        database=Database(Path(path)),
        today=TODAY,
    )
    results.put((os.getpid(), result.already_recorded, types(result)))


def execute_together(database, jobs):
    """Execute every (ticket, decision) in a process of its own, at the same moment."""
    barrier, results = PROCESSES.Barrier(len(jobs)), PROCESSES.Queue()
    processes = [
        PROCESSES.Process(
            target=execute_in_process,
            args=(str(database.path), ticket.model_dump_json(), decision.model_dump_json(), barrier, results),
        )
        for ticket, decision in jobs
    ]
    for process in processes:
        process.start()
    answers = [results.get(timeout=120) for _ in jobs]
    for process in processes:
        process.join(timeout=30)
        assert process.exitcode == 0
    assert len({pid for pid, *_ in answers} | {os.getpid()}) == len(jobs) + 1  # really separate
    return sorted((already, recorded) for _, already, recorded in answers)


def test_two_processes_cannot_pass_the_refund_limit_together(database):
    """₹3,598 and ₹2,499 are each fine, and both decisions were made before either refund."""
    jobs = []
    for ticket_id, claim in [("T-1", LAMPS), ("T-2", EARBUDS)]:
        ticket = new_ticket(ticket_id, "SS-1056", email=NEHA)
        decision = decided(database, ticket, [claim], order_ids=["SS-1056"])
        assert decision.permitted_actions
        jobs.append((ticket, decision))
    assert execute_together(database, jobs) == [(False, ["escalation"]), (False, ["refund"])]
    assert 0 < database.total_returned_inr("SS-1056") <= LIMIT


def test_four_processes_execute_one_ticket_once(database):
    ticket = new_ticket("T-1", "SS-1042", email=ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    answers = execute_together(database, [(ticket, decision)] * 4)
    assert answers == [(False, ["refund"])] + [(True, ["refund"])] * 3
    assert len(rows(database, "T-1")) == 1


def crash_halfway(path):
    """Records one action and dies without any clean-up, like a power cut."""
    with Database(Path(path)).transaction() as tx:
        tx.record_action(refund())
        os._exit(9)


def test_a_process_that_dies_halfway_leaves_nothing(database):
    process = PROCESSES.Process(target=crash_halfway, args=(str(database.path),))
    process.start()
    process.join(timeout=120)
    assert process.exitcode == 9
    assert rows(database, "T-1") == []
    assert types(run(database, "T-1", [proposal()], "SS-1042")) == ["refund"]  # the lock is free


# --- Opening a review ---------------------------------------------------------

PRIYA_EMAIL = ORDERS["SS-1042"].customer_email
BOTH_ITEMS = proposal(order_id="SS-1056", items=[("HM-LMP-01", 2), ("EL-BUD-01", 1)])  # ₹6,097
CRITICAL = triaged(urgency="critical")


def opened(database, result):
    """The review of an executed ticket. Every escalation has exactly one."""
    [escalation] = [record for record in result.records if record.action_type == "escalation"]
    assert database.list_escalations_without_review() == []
    return database.get_review(escalation.action_id)


def protected(review):
    return [(order.order_id, order.reason.value) for order in review.orders]


def everything(database):
    """All rows of all tables, to show that nothing at all was saved."""
    with database._connect() as connection:
        tables = [name for (name,) in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {table: [tuple(row) for row in connection.execute(f"SELECT * FROM {table}")] for table in tables}


def finish(database, review):
    """Reject everything and close the review by hand. The real steps come later."""
    with database.transaction() as tx, tx._connect() as connection:
        connection.execute(
            "UPDATE review_actions SET decision = 'rejected', reason = 'x' WHERE review_id = ?", (review.review_id,)
        )
        outcome = (None, None) if review.actions else ("no_remedy", "x")
        connection.execute(
            """UPDATE reviews SET closed_at = '2026-12-26T00:00:00+00:00', reviewer_name = 'Asha', fingerprint = 'f',
               customer_email = NULL, ticket_text = NULL, outcome = ?, reason = ? WHERE review_id = ?""",
            (*outcome, review.review_id),
        )
        connection.execute("UPDATE actions SET status = 'completed' WHERE action_id = ?", (review.review_id,))


def test_review_keeps_everything_a_person_needs(database):
    ticket = Ticket(
        ticket_id="T-1", customer_email="Neha.Gupta@example.com", subject="Broken – टूटा हुआ",
        body="  Order ss1056 and SS-9999.\nLamps 'broken'; earbuds too!  ",
    )  # fmt: skip
    agent = FakeAgent(proposals=[BOTH_ITEMS | {"order_id": "ss1056"}])  # it looked nothing up
    decision = decided(database, ticket, [], order_ids=["SS-1056"], agent=agent)
    result = execute_decision(ticket, decision, database=database, today=TODAY)
    review = opened(database, result)
    assert (review.review_id, review.ticket_id) == (result.records[0].action_id, "T-1")
    assert review.opened_because == "action_needs_review"
    assert review.evidence_problems == ["The agent never looked up SS-1056."] == decision.evidence_problems
    assert review.unmatched_order_ids == ["SS-9999"]
    assert review.customer_email == NEHA
    assert review.ticket_text == f"{ticket.subject}\n{ticket.body}"  # nothing is trimmed or changed
    assert protected(review) == [("SS-1056", "action_needs_approval")]
    [action] = review.actions
    assert (action.order_id, action.affected_skus) == ("SS-1056", ["HM-LMP-01", "EL-BUD-01"])
    assert action.proposal == decision.actions[0].request.model_dump(mode="json")
    assert (review.closed_at, review.reviewer_name, review.fingerprint, action.decision) == (None, None, None, "pending")


@pytest.mark.parametrize("ticket_id", TICKETS)
def test_sample_ticket_has_a_review_exactly_when_it_is_escalated(database, ticket_id):
    ticket, expected = TICKETS[ticket_id], TICKETS[ticket_id].expected
    cited = [f"{doc}#x" for doc in expected.source_doc_ids if doc != "support-escalation-guide"]
    decision = workflow.TicketWorkflow(
        FakeClassifier(triaged(expected.primary_intent, urgency=expected.urgency)),
        FakeRetriever([passage(chunk_id) for chunk_id in cited]),
        FakeAgent(*[looks_up(i) for i in expected.order_ids], proposals=request_in(ticket_id), cited=cited),
        database,
        TODAY,
    ).decide(ticket)
    for _ in range(2):  # the second time changes nothing
        result = execute_decision(ticket, decision, database=database, today=TODAY)
        reviews = database.list_open_reviews()
        if "escalation" in types(result):
            assert reviews == [opened(database, result)]
            assert [o.order_id for o in reviews[0].orders] == expected.order_ids
        else:
            assert reviews == []


# Later steps check a proposal again, so it must give the same policy result.
KEPT = {
    "over the limit": ([BOTH_ITEMS], ["SS-1056"]),
    "two over the limit": ([LAMPS, EARBUDS], ["SS-1056"]),
    "cancellation": ([proposal("cancellation", "SS-1053", None)], ["SS-1053"]),
    "faulty but not delivered": ([proposal(order_id="SS-1048", reason="faulty")], ["SS-1048"]),
    "conflicting": ([proposal(), proposal("replacement")], ["SS-1042"]),
    "condition": (
        [proposal("return_pickup", reason="unwanted", meets_return_condition=True), BOTH_ITEMS],
        ["SS-1042", "SS-1056"],
    ),
    "payment dispute": ([proposal(reason="payment_dispute")], ["SS-1042"]),
}


@pytest.mark.parametrize("claims, order_ids", KEPT.values(), ids=KEPT)
def test_stored_proposals_give_the_same_policy_result_again(database, claims, order_ids):
    owned_by_one_customer(database)
    result = run(database, "T-1", claims, *order_ids, email=BUYER)
    review = opened(database, result)
    waiting = [p for p in result.plan.actions if p.handling in (Handling.NEEDS_APPROVAL, Handling.RECOMMENDED)]
    stored = [ActionProposal.model_validate(action.proposal) for action in review.actions]
    again = check_proposals(
        stored,
        ticket_order_ids=[action.order_id for action in review.actions],
        customer_email=review.customer_email,
        database=database,
        today=TODAY,
    )
    assert [(c.request, c.result) for c in again] == [(p.action.request, p.action.result) for p in waiting]
    assert len(stored) >= 1


def test_only_actions_that_a_person_could_decide_are_stored(database):
    """The refund for an accident is prohibited, and the pickup waits for the customer."""
    owned_by_one_customer(database)
    prohibited = proposal(order_id="SS-1059", reason="accidental_damage")
    waiting = proposal("return_pickup", "SS-1055", "unwanted")
    claims = [BOTH_ITEMS, prohibited, waiting, proposal()]
    result = run(database, "T-1", claims, "SS-1056", "SS-1059", "SS-1055", "SS-1042", email=BUYER)
    assert {p.handling.value for p in result.plan.actions} >= {"needs_approval", "prohibited", "recommended"}
    review = opened(database, result)
    assert [action.order_id for action in review.actions] == ["SS-1056", "SS-1042"]
    assert protected(review) == [("SS-1056", "action_needs_approval")]  # SS-1042 stays free


def test_each_claim_affects_only_the_items_it_names(database):
    review = opened(database, run(database, "T-1", [LAMPS, EARBUDS], "SS-1056"))
    assert [action.affected_skus for action in review.actions] == [["HM-LMP-01"], ["EL-BUD-01"]]


def test_items_are_all_of_the_order_if_none_are_named(database):
    late = proposal("refund", "SS-1056", "payment_dispute")
    [action] = opened(database, run(database, "T-1", [late], "SS-1056")).actions
    assert action.affected_skus == ["HM-LMP-01", "EL-BUD-01"] and action.proposal["items"] == []


@pytest.mark.parametrize("triage, because", [(CRITICAL, "critical_ticket"), (LLMUnavailableError("x"), "step_failed")])
def test_ticket_without_proposals_protects_all_its_orders(database, triage, because):
    owned_by_one_customer(database)
    review = opened(database, run(database, "T-1", [], "SS-1042", "SS-1059", email=BUYER, triage=triage))
    assert (review.opened_because, review.actions) == (because, [])
    assert protected(review) == [("SS-1042", "whole_ticket"), ("SS-1059", "whole_ticket")]
    for ticket_id, order_id, reason in [("T-2", "SS-1042", "arrived_damaged"), ("T-3", "SS-1059", "faulty")]:
        later = run(database, ticket_id, [proposal(order_id=order_id, reason=reason)], order_id, email=BUYER)
        assert types(later) == ["escalation"]


def test_ticket_without_any_order_still_gets_a_review(database):
    review = opened(database, run(database, "T-1", [], "SS-9999", email=BUYER, triage=CRITICAL))
    assert (review.orders, review.actions, review.unmatched_order_ids) == ([], [], ["SS-9999"])


@pytest.mark.parametrize("order_id", [None, "SS-9999", "SS-1043"], ids=["none", "unknown", "foreign"])
def test_safety_report_with_an_unclear_order(database, order_id):
    """It protects the customer's own orders, and stores no order that was not verified."""
    report = proposal(order_id=order_id, reason="safety", items=[("HM-LMP-01", 1)])
    result = run(database, "T-1", [report], "SS-1042", "SS-9999", "SS-1043", email=PRIYA_EMAIL)
    review = opened(database, result)
    assert protected(review) == [("SS-1042", "order_unclear")]
    assert review.unmatched_order_ids == ["SS-9999", "SS-1043"]
    [action] = review.actions
    assert (action.order_id, action.affected_skus) == (None, [])
    assert (action.proposal["order_id"], action.proposal["items"], action.proposal["reason"]) == (None, [], "safety")


@pytest.mark.parametrize("triage", [CRITICAL, LLMUnavailableError("x"), None], ids=["critical", "failed", "safety"])
def test_a_stranger_cannot_block_an_order(database, triage):
    claims = [proposal(reason="safety")] if triage is None else []
    result = run(database, "T-1", claims, "SS-1042", email="stranger@example.com", triage=triage)
    review = opened(database, result)
    assert (review.orders, review.unmatched_order_ids) == ([], ["SS-1042"])
    assert all(action.order_id is None and action.proposal["order_id"] is None for action in review.actions)
    assert database.list_open_reviews(order_id="SS-1042") == []
    assert types(run(database, "T-2", [proposal()], "SS-1042")) == ["refund"]  # the real owner


def test_unknown_and_foreign_orders_look_the_same(database):
    """Otherwise a review would reveal which orders exist."""
    rows = []
    for number, order_id in enumerate(["SS-1043", "SS-9999"]):
        result = run(database, f"T-{number}", [], order_id, email="stranger@example.com", triage=CRITICAL)
        review = opened(database, result)
        rows.append(review.model_dump(exclude={"review_id", "ticket_id", "ticket_text", "unmatched_order_ids"}))
    assert rows[0] == rows[1]


def test_personal_data_mistaken_for_an_order_id_is_not_kept(database):
    """What stays after the review closes must not contain it. The ticket's text is deleted then."""
    private = ["9876543210", "12 Park Street"]
    ticket = ticket_about(f"SS-1042 smokes! Call {private[0]}, {private[1]}. My ID is SS-9999", PRIYA_EMAIL)
    report = proposal(order_id=private[0], reason="safety", items=[(private[1], 1)])
    second = proposal(order_id="SS-1042", reason="safety", items=[(private[1], 1), ("HM-LMP-01", 1)])
    triage = triaged(order_ids=[*private, "SS-9999"])
    decision = decided(database, ticket, [report, second], order_ids=["SS-1042"], triage=triage)
    review = opened(database, execute_decision(ticket, decision, database=database, today=TODAY))
    assert review.unmatched_order_ids == ["SS-9999"]
    assert [action.affected_skus for action in review.actions] == [[], ["HM-LMP-01"]]
    finish(database, review)
    left = str(everything(database)["reviews"] + everything(database)["review_actions"])
    assert not any(text in left for text in [*private, PRIYA_EMAIL])


def test_order_that_changed_its_owner_is_not_stored(database):
    move = sql("UPDATE orders SET customer_email = 'new@example.com' WHERE order_id = 'SS-1042'")
    review = opened(database, held_after(database, "T-1", [proposal()], "SS-1042", change=move))
    assert (review.orders, review.unmatched_order_ids) == ([], ["SS-1042"])
    assert review.actions[0].order_id is None and review.actions[0].proposal["order_id"] is None
    assert "different result" in review.opened_because


def test_a_reason_that_mentions_an_order_does_not_block_it(database):
    database.record_action(
        NewAction(ticket_id="T-0", action_type="escalation", reason="critical_ticket (orders SS-1042, SS-1059)")
    )
    assert types(run(database, "T-1", [proposal()], "SS-1042")) == ["refund"]


def test_order_is_free_again_after_the_review_is_closed(database):
    """Except for what a person decided against. Such a ticket goes to a person again."""
    review = opened(database, run(database, "T-1", [LAMPS | {"reason": "safety"}], "SS-1056"))
    assert types(run(database, "T-2", [EARBUDS], "SS-1056")) == ["escalation"]  # it has to wait
    finish(database, review)
    for waiting in database.list_open_reviews():
        finish(database, waiting)
    result = run(database, "T-3", [LAMPS], "SS-1056")
    assert types(result) == ["escalation"] and result.plan.holds == ["a person decided against this on SS-1056 before"]
    owned_by_one_customer(database)
    assert types(run(database, "T-4", [proposal()], "SS-1042", email=BUYER)) == ["refund"]


@pytest.mark.parametrize("about, claim, expected", [
    ([LAMPS], LAMPS, "escalation"),
    ([LAMPS], proposal("replacement", "SS-1056", items=[("HM-LMP-01", 2)]), "escalation"),  # any remedy
    ([LAMPS], EARBUDS, "refund"),
    ([proposal(order_id=None, reason="safety")], EARBUDS, "escalation"),  # it could have been this order
    ([], EARBUDS, "escalation"),  # a critical ticket about the whole order
])  # fmt: skip
def test_automatic_path_remembers_what_a_person_decided(database, about, claim, expected):
    how = {"agent": FakeAgent(looks_up("SS-1056"), proposals=about, decision="escalate")} if about else {"triage": CRITICAL}
    finish(database, opened(database, run(database, "T-1", [], "SS-1056", **how)))
    result = run(database, "T-2", [claim], "SS-1056")
    assert types(result) == [expected]
    assert len(database.list_open_reviews(order_id="SS-1056")) == (expected == "escalation")
    if expected == "escalation":
        [review] = database.list_open_reviews()
        assert review.actions[0].order_id == "SS-1056" and review.evidence_problems == []


def test_nothing_but_an_escalation_opens_a_review(database):
    assert types(run(database, "T-1", [proposal()], "SS-1042")) == ["refund"]
    asked = run(database, "T-2", [proposal(order_id="SS-1056", items=[("HM-LMP-01", None)])], "SS-1056")
    refused = run(database, "T-3", [proposal()], "SS-1042")  # it was refunded already
    assert asked.records == refused.records == [] and database.list_open_reviews() == []


def test_repeated_ticket_keeps_its_first_review(database):
    first = opened(database, run(database, "T-1", [BOTH_ITEMS], "SS-1056"))
    again = run(database, "T-1", [], "SS-1056", triage=CRITICAL)  # another decision this time
    assert again.already_recorded and database.list_open_reviews() == [first]


def test_old_escalation_gets_no_review(database):
    """Its proposal was never stored, so it would have to be guessed."""
    old = database.record_action(note("T-1", order_id="SS-1056"))
    result = run(database, "T-1", [BOTH_ITEMS], "SS-1056")
    assert result.already_recorded and database.list_open_reviews() == []
    assert database.list_escalations_without_review() == [old]


REVIEW_PARTS = ["reviews", "review_orders", "review_actions"]


@pytest.mark.parametrize("table", REVIEW_PARTS)
def test_no_escalation_is_saved_without_its_whole_review(database, table):
    before = everything(database)
    sql(f"CREATE TRIGGER refuse BEFORE INSERT ON {table} BEGIN SELECT RAISE(ABORT, 'refused'); END")(database)
    with pytest.raises(DatabaseError, match="refused"):
        run(database, "T-1", [BOTH_ITEMS], "SS-1056")
    assert everything(database) == before
    sql("DROP TRIGGER refuse")(database)
    assert opened(database, run(database, "T-1", [BOTH_ITEMS], "SS-1056"))


@pytest.mark.parametrize("method", ["record_action", "save_review", "list_open_reviews", "list_actions"])
@pytest.mark.parametrize("error", [DatabaseError("disk error"), RuntimeError("a bug")])
def test_failing_step_while_opening_saves_nothing(database, monkeypatch, method, error):
    ticket = new_ticket("T-1", "SS-1056", email=NEHA)
    decision = decided(database, ticket, [BOTH_ITEMS], order_ids=["SS-1056"])
    before, original = everything(database), getattr(Database, method)

    def fails_afterwards(self, *args, **kwargs):
        original(self, *args, **kwargs)
        raise error

    with monkeypatch.context() as patch:
        patch.setattr(Database, method, fails_afterwards)
        with pytest.raises(type(error)):
            execute_decision(ticket, decision, database=database, today=TODAY)
    assert everything(database) == before


def test_database_without_review_tables_saves_nothing(database):
    ticket = new_ticket("T-1", "SS-1056", email=NEHA)
    decision = decided(database, ticket, [BOTH_ITEMS], order_ids=["SS-1056"])
    as_older_version(database, parts=0)  # from before reviews, not one that has lost its tables
    assert not set(REVIEW_PARTS) & everything(database).keys()
    before = everything(database)
    with pytest.raises(DatabaseError, match="--upgrade"):
        execute_decision(ticket, decision, database=database, today=TODAY)
    assert everything(database) == before
    database.upgrade()
    assert opened(database, execute_decision(ticket, decision, database=database, today=TODAY))


def test_opening_uses_one_connection(database, monkeypatch):
    ticket = new_ticket("T-1", "SS-1056", email=NEHA)
    decision = decided(database, ticket, [BOTH_ITEMS], order_ids=["SS-1056"])
    opened_paths, connect = [], sqlite3.connect
    monkeypatch.setattr(sqlite3, "connect", lambda path, *a, **k: opened_paths.append(path) or connect(path, *a, **k))
    execute_decision(ticket, decision, database=database, today=TODAY)
    assert opened_paths.count(database.path) == 1


def test_personal_data_is_not_logged(database, caplog):
    caplog.set_level("DEBUG")
    run(database, "T-1", [BOTH_ITEMS], "SS-1056")
    assert "T-1" in caplog.text and NEHA not in caplog.text and "please help" not in caplog.text


def test_four_processes_open_one_review(database):
    ticket = new_ticket("T-1", "SS-1056", email=NEHA)
    decision = decided(database, ticket, [BOTH_ITEMS], order_ids=["SS-1056"])
    answers = execute_together(database, [(ticket, decision)] * 4)
    assert answers == [(False, ["escalation"])] + [(True, ["escalation"])] * 3
    assert len(database.list_open_reviews()) == 1 and len(rows(database, "T-1")) == 1


def test_review_opened_in_another_process_holds_the_next_ticket(database):
    """Both decisions were made while nothing was under review."""
    owned_by_one_customer(database)
    jobs = []
    for ticket_id, claims, triage in [("T-1", [], CRITICAL), ("T-2", [LAMPS], None)]:
        ticket = new_ticket(ticket_id, "SS-1056", "SS-1042", email=BUYER)
        jobs.append((ticket, decided(database, ticket, claims, order_ids=["SS-1056", "SS-1042"], triage=triage)))
    execute_together(database, jobs)
    reviews = database.list_open_reviews(order_id="SS-1056")
    refunded = database.total_returned_inr("SS-1056")
    # Whoever comes first, the review is complete, and a refund only came before it.
    assert (len(reviews), refunded) in [(2, 0), (1, 3_598)]


def crash_after_the_review(path, ticket, decision):
    """Dies after everything was written, but before it was saved."""
    save = Database.save_review

    def save_and_die(self, review):
        save(self, review)
        os._exit(9)

    Database.save_review = save_and_die
    execute_decision(
        Ticket.model_validate_json(ticket),
        TicketDecision.model_validate_json(decision),
        database=Database(Path(path)),
        today=TODAY,
    )


def test_process_that_dies_while_opening_leaves_nothing(database):
    ticket = new_ticket("T-1", "SS-1056", email=NEHA)
    decision = decided(database, ticket, [BOTH_ITEMS], order_ids=["SS-1056"])
    before = everything(database)
    job = str(database.path), ticket.model_dump_json(), decision.model_dump_json()
    process = PROCESSES.Process(target=crash_after_the_review, args=job)
    process.start()
    process.join(timeout=120)
    assert process.exitcode == 9
    assert everything(database) == before
    assert opened(database, execute_decision(ticket, decision, database=database, today=TODAY))


# --- Separate from the read-only workflow -------------------------------------


def test_nothing_uses_the_executor_by_default():
    for module in (workflow, command, agent, tools):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "executor" not in source and "transaction" not in source and "record_action" not in source


def test_read_only_database_cannot_execute(database):
    ticket = new_ticket("T-1", "SS-1042", email=ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    assert rows(database, "T-1") == []  # deciding recorded nothing
    with pytest.raises(AttributeError):
        execute_decision(ticket, decision, database=ReadOnlyDatabase(database.path), today=TODAY)
    assert len(database.list_actions()) == 1
