"""Tests for showing human reviews.

Offline: only temporary databases are used. Reviews are opened by the real executor. Closing
one is done by hand here, because deciding belongs to a later step.
"""

import json
import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from app import business_rules as rules
from app import review as review_module
from app.agent import policy_rules, workflow
from app.agent.executor import execute_decision
from app.agent.policy_rules import PolicyVerdict, ReasonCode
from app.database import Database, DatabaseError
from app.llm import LLMUnavailableError
from app.decision_history import EarlierDecision
from app.review import (
    BlockerCode,
    CompletedRemedy,
    ProposalView,
    ReviewView,
    ShownReview,
    build_view,
    format_review,
    list_reviews,
    show_review,
)
from app.schemas import NewAction, ReviewRecord
from tests.test_agent_actions import BUYER, decided
from tests.test_agent_decisions import custom_database
from tests.test_agent_executor import (
    BOTH_ITEMS,
    CRITICAL,
    EARBUDS,
    LAMPS,
    NEHA,
    everything,
    note,
    owned_by_one_customer,
    refund,
    run,
    sql,
)
from tests.test_database import approval, carry_out, finishing
from tests.test_agent_tools import ORDERS, TICKETS, TODAY, FakeRetriever, passage, proposal, ticket_about
from tests.test_agent_workflow import FakeAgent, FakeClassifier, looks_up, request_in, triaged

LAMP_REPLACEMENT = proposal("replacement", "SS-1056", items=[("HM-LMP-01", 2)])
PROJECT = Path(review_module.__file__).parent.parent
UNDER_REVIEW = "remedy_under_review_needs_an_approval"


# --- Helpers ------------------------------------------------------------------


def opened(database, claims, *order_ids, ticket_id="T-1", **kwargs):
    """Open a review with the real workflow and executor. Returns its ID."""
    result = run(database, ticket_id, claims, *order_ids, **kwargs)
    [escalation] = [record for record in result.records if record.action_type == "escalation"]
    return escalation.action_id


def show(database, review_id=None, today=TODAY):
    """Show a review, by default the newest."""
    if review_id is None:
        review_id = list_reviews(database).open_reviews[-1].review_id
    return show_review(review_id, database=database, today=today)


def text(database, review_id=None):
    return format_review(show(database, review_id))


def blockers(proposal_view):
    return [blocker.code.value for blocker in proposal_view.blockers]


def recorded_meanwhile(database, new):
    """Record a remedy on an order under review, so that only this fact changes.

    Really this takes an approval in another review, which changes more than one fact. The
    database refuses anything else, so its rule is taken away for this one record.
    """
    with pytest.raises(DatabaseError, match="needs an approval"):
        database.record_action(new)
    sql(f"DROP TRIGGER {UNDER_REVIEW}")(database)
    database.record_action(new)
    assert database.upgrade() == [UNDER_REVIEW]


def close(database, review_id, *, decision="rejected", outcome=None, reason="No photo", recorded="[]", amount=0):
    """Give every proposal the same decision and close the review, by hand."""
    with database.transaction() as tx, tx._connect() as connection:
        connection.execute(
            """UPDATE review_actions SET decision = ?, outcome = ?, reason = ?, recorded_action_ids = ?,
               approved_amount_inr = ? WHERE review_id = ?""",
            (decision, outcome, reason, recorded, amount, review_id),
        )
        has_actions = connection.execute(
            "SELECT 1 FROM review_actions WHERE review_id = ?", (review_id,)
        ).fetchone()
        connection.execute(
            """UPDATE reviews SET closed_at = '2026-12-24T10:30:00+00:00', reviewer_name = 'Asha',
               fingerprint = 'saved-fingerprint', customer_email = NULL, ticket_text = NULL,
               outcome = ?, reason = ? WHERE review_id = ?""",
            (None, None, review_id) if has_actions else (outcome, reason, review_id),
        )
        connection.execute("UPDATE actions SET status = 'completed' WHERE action_id = ?", (review_id,))


@pytest.fixture
def one_customer(database):
    owned_by_one_customer(database)
    return database


# --- What is shown ------------------------------------------------------------


def test_view_of_a_claim_over_the_limit(database):
    view = show(database, opened(database, [BOTH_ITEMS], "SS-1056"))
    [order], [item] = view.orders, view.proposals
    assert (order.order_id, order.belongs_to_sender, order.protected_because) == (
        "SS-1056", True, "action_needs_approval",
    )  # fmt: skip
    assert (order.returned_inr, order.proposed_inr, order.together_inr, order.is_over_limit) == (0, 6_097, 6_097, True)
    assert [(i.sku, i.quantity, i.unit_price_inr) for i in order.facts.items] == [
        ("HM-LMP-01", 2, 1_799),
        ("EL-BUD-01", 1, 2_499),
    ]
    assert (item.verdict, item.reason_codes, item.amount_inr) == ("needs_review", ["over_refund_limit"], 6_097)
    assert item.could_be_approved and item.blockers == item.warnings == item.conflicts_with == []
    assert view.was_investigated and len(view.fingerprint) == 64
    # Policy's sentence counts one proposal alone, so the totals of the order replace it.
    assert "over_refund_limit" in text(database) and "This would return" not in text(database)


@pytest.mark.parametrize("ticket_id", [t for t, ticket in TICKETS.items() if "escalation" in ticket.expected.action_types])
def test_every_escalated_sample_ticket_can_be_shown(database, ticket_id):
    ticket, expected = TICKETS[ticket_id], TICKETS[ticket_id].expected
    cited = [f"{doc}#x" for doc in expected.source_doc_ids if doc != "support-escalation-guide"]
    decision = workflow.TicketWorkflow(
        FakeClassifier(triaged(expected.primary_intent, urgency=expected.urgency)),
        FakeRetriever([passage(chunk_id) for chunk_id in cited]),
        FakeAgent(*[looks_up(i) for i in expected.order_ids], proposals=request_in(ticket_id), cited=cited),
        database,
        TODAY,
    ).decide(ticket)
    execute_decision(ticket, decision, database=database, today=TODAY)
    view, shown = show(database), text(database)
    # Only the refund limit is a question that a person can answer with "yes" here.
    assert [p.could_be_approved for p in view.proposals] == ([True] if ticket_id in ("T-002", "T-012", "T-015") else
        [False] if ticket_id in ("T-019", "T-026") else [])  # fmt: skip
    assert f"ticket {ticket_id} · OPEN" in shown and "Nothing has been approved or performed." in shown
    assert ticket.customer_email not in shown and ORDERS.get(expected.order_ids[0]).customer_name not in shown \
        if expected.order_ids else True  # fmt: skip


@pytest.mark.parametrize("triage", [CRITICAL, LLMUnavailableError("x")])
def test_ticket_that_was_not_investigated_says_so(one_customer, triage):
    opened(one_customer, [], "SS-1042", "SS-1059", email=BUYER, triage=triage)
    view, shown = show(one_customer), text(one_customer)
    assert not view.was_investigated and view.proposals == []
    assert "NOT INVESTIGATED" in shown and "no problems found" not in shown
    assert [o.order_id for o in view.orders] == ["SS-1042", "SS-1059"] and "No action is proposed." in shown


def test_order_that_is_only_proposed_is_shown_as_not_blocked(one_customer):
    opened(one_customer, [BOTH_ITEMS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    view = show(one_customer)
    assert [(o.order_id, o.protected_because) for o in view.orders] == [
        ("SS-1056", "action_needs_approval"),
        ("SS-1042", None),
    ]
    assert "ORDER SS-1042 · belongs to the sender · not blocked" in text(one_customer)


def test_review_without_any_known_order(database):
    opened(database, [proposal(order_id=None, reason="safety")], "SS-9999", email=BUYER)
    view, shown = show(database), text(database)
    assert view.orders == [] and blockers(view.proposals[0]) == ["order_not_confirmed", "other_objection"]
    assert "do not match the sender: SS-9999" in shown and "none is blocked" in shown
    assert "no known order" in shown


def test_unknown_review_is_none(database):
    assert show_review(99, database=database, today=TODAY) is None


def test_list_shows_what_waits_for_a_person(database):
    old = database.record_action(note("T-0", order_id="SS-1043"))
    first = opened(database, [BOTH_ITEMS], "SS-1056", agent=FakeAgent(proposals=[BOTH_ITEMS]))
    second = opened(database, [], "SS-1042", ticket_id="T-2", triage=CRITICAL)
    listed = list_reviews(database)
    assert [(r.review_id, r.ticket_id, r.order_ids, r.proposals, r.evidence_problems) for r in listed.open_reviews] == [
        (first, "T-1", ["SS-1056"], 1, 1),
        (second, "T-2", ["SS-1042"], 0, 0),
    ]
    assert listed.escalations_without_review == [old]
    close(database, second, outcome="no_remedy")
    assert [r.review_id for r in list_reviews(database).open_reviews] == [first]


# --- Blockers and warnings ----------------------------------------------------


def test_evidence_problems_block_everything_in_the_review(one_customer):
    unsure = FakeAgent(looks_up("SS-1042"), proposals=[BOTH_ITEMS, proposal()])
    opened(one_customer, [], "SS-1056", "SS-1042", email=BUYER, agent=unsure)
    view, shown = show(one_customer), text(one_customer)
    assert [blockers(p) for p in view.proposals] == [["evidence_problems"], ["evidence_problems"]]
    assert "Evidence: PROBLEMS\n  - The agent never looked up SS-1056." in shown
    assert "could approve" not in shown and shown.count("CANNOT BE APPROVED") == 2


@pytest.mark.parametrize("reason", ["payment_dispute", "safety"])
def test_other_objections_are_blockers(database, reason):
    opened(database, [proposal(reason=reason)], "SS-1042")
    [item] = show(database).proposals
    assert blockers(item) == ["other_objection"] and item.amount_inr is None


def test_limit_with_a_second_objection_cannot_be_approved(database):
    """Delivered "tomorrow": the record or the clock is wrong, so the limit is not all."""
    opened(database, [BOTH_ITEMS], "SS-1056")
    day_before = ORDERS["SS-1056"].delivered_date - timedelta(days=1)
    [item] = show(database, today=day_before).proposals
    assert item.reason_codes == ["over_refund_limit", "claim_contradicts_order"]
    assert blockers(item) == ["other_objection"] and item.items is None


def test_proposal_that_policy_now_prohibits(database):
    """The time for reporting damage ended while the review was waiting."""
    opened(database, [BOTH_ITEMS], "SS-1056")
    [item] = show(database, today=TODAY + timedelta(days=30)).proposals
    assert item.verdict == "prohibited" and blockers(item) == ["prohibited"]


@pytest.mark.parametrize("claim, done, expected", [
    (LAMPS, refund("HM-LMP-01", 3_598, "SS-1056", "T-0"), ["already_completed", "prohibited"]),
    (LAMPS, NewAction(ticket_id="T-0", action_type="replacement", order_id="SS-1056", sku="HM-LMP-01", reason="x"),
     ["already_completed", "prohibited"]),
    (LAMPS | {"reason": "safety"}, refund("HM-LMP-01", 3_598, "SS-1056", "T-0"),
     ["already_completed", "other_objection"]),
    (LAMPS, refund("EL-BUD-01", 2_499, "SS-1056", "T-0"), []),
])  # fmt: skip
def test_completed_remedy_blocks_its_item_whatever_the_reason(database, claim, done, expected):
    """Policy only asks for a person if a safety report is about a refunded item."""
    asks = FakeAgent(looks_up("SS-1056"), proposals=[claim], decision="escalate")
    review_id = opened(database, [], "SS-1056", agent=asks)
    recorded_meanwhile(database, done)
    view = show(database, review_id)
    assert blockers(view.proposals[0]) == expected
    assert [a.sku for a in view.orders[0].completed] == [done.sku]


@pytest.mark.parametrize("claim, done", [
    (proposal("cancellation", "SS-1048", None), refund("KT-COF-01", 1_599, "SS-1048", "T-0")),
    (proposal(order_id="SS-1048", reason="safety"),
     NewAction(ticket_id="T-0", action_type="cancellation", order_id="SS-1048", amount_inr=1_599, reason="x")),
], ids=["cancel after refund", "refund after cancellation"])  # fmt: skip
def test_cancellation_and_item_remedies_exclude_each_other(database, claim, done):
    """Together they would return ₹3,198 for an order of ₹1,599. The database refuses that too."""
    asks = FakeAgent(looks_up("SS-1048"), proposals=[claim], decision="escalate")
    review_id = opened(database, [], "SS-1048", agent=asks)
    assert "already_completed" not in blockers(show(database, review_id).proposals[0])
    recorded_meanwhile(database, done)
    assert "already_completed" in blockers(show(database, review_id).proposals[0])


def test_approval_in_another_review_blocks_the_same_item(database):
    """The real way in which a remedy gets onto an order under review."""
    first, second = (opened(database, [LAMPS | {"reason": "safety"}], "SS-1056", ticket_id=t) for t in ("T-1", "T-2"))
    before = show(database, first)
    approved = approval(4, second, amount=3_598, order_id="SS-1056", ticket_id="T-2")
    carry_out(database, [*approved, *finishing(second)])
    after = show(database, first)
    assert "already_completed" in blockers(after.proposals[0]) and "already_completed" not in blockers(before.proposals[0])
    assert after.orders[0].returned_inr == 3_598 and after.fingerprint != before.fingerprint


def test_order_that_now_belongs_to_somebody_else(database):
    review_id = opened(database, [BOTH_ITEMS], "SS-1056")
    sql("UPDATE orders SET customer_email = 'new@example.com', customer_name = 'New Owner' WHERE order_id = 'SS-1056'")(database)
    view, shown = show(database, review_id), text(database, review_id)
    [order], [item] = view.orders, view.proposals
    assert (order.belongs_to_sender, order.facts, order.completed, order.together_inr) == (False, None, [], 0)
    assert blockers(item) == ["order_not_confirmed", "information_missing"]
    assert "DOES NOT BELONG TO THE SENDER" in shown
    assert not any(secret in shown for secret in ("Glow Table Lamp", "1,799", "New Owner", "new@example.com", "delivered"))


@pytest.mark.parametrize("decision, outcome, blocker", [
    ("rejected", None, "decided_before"),
    ("handled_manually", "referred", "decided_before"),
    ("handled_manually", "no_remedy", "decided_before"),
    ("handled_manually", "settled_outside", "settled_outside"),
])  # fmt: skip
def test_earlier_decision_about_the_same_item(database, decision, outcome, blocker):
    first = opened(database, [BOTH_ITEMS], "SS-1056")
    close(database, first, decision=decision, outcome=outcome)
    second = opened(database, [BOTH_ITEMS], "SS-1056", ticket_id="T-2")
    view = show(database, second)
    [item] = view.proposals
    assert blockers(item) == [blocker] and not item.could_be_approved and item.warnings == []
    assert item.needs_reconsideration == (blocker == "decided_before")
    [earlier] = view.orders[0].earlier_decisions
    assert (earlier.review_id, earlier.decision, earlier.outcome) == (first, decision, outcome)
    # The reviewer is sent to the original reason, which only the earlier review itself shows.
    assert f"The original reason is in review {first}." in text(database, second)
    assert "No photo" not in text(database, second) and "No photo" in text(database, first)


def test_earlier_decision_about_another_order_is_not_shown(one_customer):
    first = opened(one_customer, [BOTH_ITEMS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    close(one_customer, first)
    opened(one_customer, [BOTH_ITEMS], "SS-1056", ticket_id="T-2", email=BUYER)
    [order] = show(one_customer).orders
    assert [(d.review_id, d.position, d.skus) for d in order.earlier_decisions] == [
        (first, 1, ["HM-LMP-01", "EL-BUD-01"])
    ]


def test_earlier_decision_about_another_item_is_no_warning(database):
    asks = FakeAgent(looks_up("SS-1056"), proposals=[EARBUDS], decision="escalate")
    close(database, opened(database, [], "SS-1056", agent=asks), decision="handled_manually", outcome="settled_outside")
    asks = FakeAgent(looks_up("SS-1056"), proposals=[LAMPS], decision="escalate")
    [item] = show(database, opened(database, [], "SS-1056", ticket_id="T-2", agent=asks)).proposals
    assert item.could_be_approved and item.warnings == []


def test_critical_ticket_that_was_settled_outside_needs_reconsideration(database):
    """It is unknown which item was settled, so this is not final."""
    first = opened(database, [], "SS-1056", triage=CRITICAL)
    close(database, first, outcome="settled_outside", reason="Paid by phone")
    second = opened(database, [BOTH_ITEMS], "SS-1056", ticket_id="T-2")
    [item] = show(database, second).proposals
    assert blockers(item) == ["decided_before"] and item.needs_reconsideration and not item.could_be_approved
    assert f"Review {first} says that this order was settled outside the system." in item.blockers[0].message
    assert "Paid by phone" not in text(database, second) and "Paid by phone" in text(database, first)


def test_order_that_was_never_dispatched_is_a_warning(database):
    sql("UPDATE orders SET status = 'processing', shipped_date = NULL, tracking_number = NULL "
        "WHERE order_id = 'SS-1046'")(database)  # fmt: skip
    opened(database, [proposal("refund", "SS-1046", "late_delivery")], "SS-1046")
    [item] = show(database).proposals
    assert item.could_be_approved
    assert item.warnings == ["SS-1046 was never dispatched and could still be sent"]


def test_expensive_replacement_is_a_warning(tmp_path):
    database = custom_database(tmp_path, 3_000, 2_001)
    claims = [proposal("replacement", "SS-3000", items=[(f"ITEM-{n}", 1)]) for n in range(2)]
    opened(database, claims, "SS-3000", email=BUYER)
    view = show(database)
    assert all(p.could_be_approved and "worth ₹5,001" in p.warnings[0] for p in view.proposals)
    assert (view.orders[0].proposed_inr, view.orders[0].is_over_limit) == (0, False)  # goods, not money


def test_other_open_review_of_the_order_is_shown(database):
    first = opened(database, [BOTH_ITEMS], "SS-1056")
    second = opened(database, [LAMPS], "SS-1056", ticket_id="T-2")
    assert show(database, first).orders[0].other_open_reviews == [second]
    assert show(database, second).orders[0].other_open_reviews == [first]
    assert show(database, first).proposals[0].could_be_approved  # it does not block a person
    assert f"Also in open review {second}" in text(database, first)


VALID = {"position": 1, "action_type": "refund", "order_id": "SS-1042", "affected_skus": ["HM-LMP-01"]}
ITEM = {"sku": "HM-LMP-01", "amount_inr": 1_799}


@pytest.mark.parametrize("changes", [
    {"verdict": "prohibited", "reason_codes": ["already_resolved"]},
    {"verdict": "needs_information", "reason_codes": ["quantity_missing"]},
    {"verdict": "needs_review", "reason_codes": ["safety_report"]},
    {"verdict": "needs_review", "reason_codes": ["over_refund_limit", "claim_contradicts_order"]},
    {"verdict": "prohibited", "reason_codes": ["over_refund_limit"]},
    {"verdict": None},
    {"items": None},
    {"order_id": None},
])  # fmt: skip
def test_doubtful_proposal_without_a_blocker_cannot_exist(database, changes):
    """Whatever mistake is made elsewhere, such a proposal is never shown as approvable."""
    opened(database, [BOTH_ITEMS], "SS-1056")
    stored = show(database).proposals[0].stored
    fine = VALID | {"verdict": "allowed", "reason_codes": ["eligible"], "items": [ITEM], "stored": stored}
    assert ProposalView(**fine, blockers=[]).could_be_approved
    with pytest.raises(ValidationError, match="needs a blocker"):
        ProposalView(**fine | changes, blockers=[])
    blocked = ProposalView(**fine | changes, blockers=[{"code": "prohibited", "message": "x"}])
    assert not blocked.could_be_approved


@pytest.mark.parametrize("verdict", PolicyVerdict)
@pytest.mark.parametrize("code", ReasonCode)
def test_only_the_limit_can_be_approved(database, monkeypatch, verdict, code):
    """Every combination of verdict and reason, also those that policy never gives today."""
    opened(database, [BOTH_ITEMS], "SS-1056")
    check = review_module.check_proposals

    def other_result(*args, **kwargs):
        [checked] = check(*args, **kwargs)
        only_limit = verdict == PolicyVerdict.NEEDS_REVIEW and code == ReasonCode.OVER_REFUND_LIMIT
        items = checked.result.approvable_items
        result = checked.result.model_copy(
            update={
                "verdict": verdict,
                "reasons": [checked.result.reasons[0].model_copy(update={"code": code})],
                "approved_items": items if verdict == PolicyVerdict.ALLOWED else [],
                "approvable_items": items if only_limit else [],
            }
        )
        return [checked.model_copy(update={"result": result})]

    monkeypatch.setattr(review_module, "check_proposals", other_result)
    [item] = show(database).proposals
    expected = verdict == PolicyVerdict.ALLOWED or (
        verdict == PolicyVerdict.NEEDS_REVIEW and code == ReasonCode.OVER_REFUND_LIMIT
    )
    assert item.could_be_approved == expected


# --- Earlier decisions of people ----------------------------------------------


def claimed(database, claim, ticket_id="T-2", *order_ids, **kwargs):
    """Open a review of one claim, also if policy would allow it without a person."""
    order_ids = order_ids or ("SS-1056",)
    agent = FakeAgent(*[looks_up(i) for i in order_ids], proposals=[claim], decision="escalate")
    return opened(database, [], *order_ids, ticket_id=ticket_id, agent=agent, **kwargs)


UNCLEAR = proposal(order_id=None, reason="safety")
SAFETY = LAMPS | {"reason": "safety"}


@pytest.mark.parametrize("decision, outcome", [("rejected", None), ("handled_manually", "referred"), ("handled_manually", "no_remedy")])
@pytest.mark.parametrize("again", [LAMPS, LAMP_REPLACEMENT, BOTH_ITEMS], ids=["same", "other remedy", "with another item"])
def test_decision_holds_for_any_remedy_of_the_item(database, decision, outcome, again):
    first = claimed(database, LAMPS, "T-1")
    assert show(database, first).proposals[0].could_be_approved
    close(database, first, decision=decision, outcome=outcome)
    second = claimed(database, again)
    [item] = show(database, second).proposals
    assert blockers(item) == ["decided_before"] and item.needs_reconsideration and not item.could_be_approved
    shown = text(database, second)
    assert f"  NOT WITHOUT RECONSIDERATION:\n    ! Review {first} " in shown
    assert "could approve" not in shown and "CANNOT BE APPROVED" not in shown


def test_other_items_and_orders_stay_unaffected(one_customer):
    close(one_customer, claimed(one_customer, LAMPS, "T-1", email=BUYER))
    earbuds = show(one_customer, claimed(one_customer, EARBUDS, "T-2", email=BUYER))
    assert earbuds.proposals[0].could_be_approved and not earbuds.proposals[0].needs_reconsideration
    assert [d.skus for d in earbuds.orders[0].earlier_decisions] == [["HM-LMP-01"]]  # still shown
    other = show(one_customer, claimed(one_customer, proposal(), "T-3", "SS-1042", email=BUYER))
    assert other.proposals[0].could_be_approved and other.orders[0].earlier_decisions == []


@pytest.mark.parametrize("outcome", ["referred", "no_remedy", "settled_outside"])
def test_decision_about_an_unclear_order_is_not_lost(one_customer, outcome):
    """A safety report did not say which order it was about."""
    first = opened(one_customer, [UNCLEAR], "SS-1056", "SS-1042", email=BUYER)
    assert {order.reason for order in one_customer.get_review(first).orders} == {"order_unclear"}
    close(one_customer, first, decision="handled_manually", outcome=outcome)
    for ticket_id, claim, order_id in (("T-2", LAMPS, "SS-1056"), ("T-3", proposal(), "SS-1042")):
        view = show(one_customer, claimed(one_customer, claim, ticket_id, order_id, email=BUYER))
        assert blockers(view.proposals[0]) == ["decided_before"] and view.proposals[0].needs_reconsideration
        [earlier] = view.orders[0].earlier_decisions
        assert (earlier.review_id, earlier.position, earlier.scope, earlier.skus) == (first, 1, "unclear_order", [])
        assert f"Earlier review {first}: unclear order: handled_manually, {outcome}" in format_review(view)
    third = show(one_customer, claimed(one_customer, proposal(order_id="SS-1059"), "T-4", "SS-1059", email=BUYER))
    assert third.orders[0].earlier_decisions == []


@pytest.mark.parametrize("decision, outcome, expected", [
    ("rejected", None, ["decided_in_newer_review"]),
    ("handled_manually", "referred", ["decided_in_newer_review"]),
    ("handled_manually", "no_remedy", ["decided_in_newer_review"]),
    ("handled_manually", "settled_outside", ["settled_outside", "decided_in_newer_review"]),
])  # fmt: skip
def test_older_review_cannot_go_against_a_newer_decision(database, decision, outcome, expected):
    older, newer = claimed(database, LAMPS, "T-1"), claimed(database, LAMPS, "T-2")
    close(database, newer, decision=decision, outcome=outcome)
    [item] = show(database, older).proposals
    assert blockers(item) == expected and not item.needs_reconsideration and not item.could_be_approved
    shown = text(database, older)
    assert "only a new ticket" in shown and "RECONSIDERATION" not in shown


@pytest.mark.parametrize("unclear", [False, True], ids=["without proposals", "unclear order"])
def test_newer_decision_about_the_whole_order_is_final_too(one_customer, unclear):
    older = claimed(one_customer, LAMPS, "T-1", email=BUYER)
    how = {} if unclear else {"triage": CRITICAL}
    newer = opened(one_customer, [UNCLEAR] if unclear else [], "SS-1056", "SS-1042", ticket_id="T-2", email=BUYER, **how)
    close(one_customer, newer, decision="handled_manually", outcome="no_remedy")
    assert blockers(show(one_customer, older).proposals[0]) == ["decided_in_newer_review"]


def test_newer_and_older_decisions_are_both_shown(database):
    ids = [claimed(database, LAMPS, f"T-{n}") for n in (1, 2, 3)]
    close(database, ids[0])
    close(database, ids[2])
    [item] = show(database, ids[1]).proposals
    assert blockers(item) == ["decided_before", "decided_in_newer_review"] and not item.needs_reconsideration


def test_same_decision_twice_is_one_blocker(database):
    agent = FakeAgent(looks_up("SS-1056"), proposals=[LAMPS, LAMP_REPLACEMENT], decision="escalate")
    close(database, opened(database, [], "SS-1056", agent=agent))
    view = show(database, claimed(database, LAMPS))
    assert blockers(view.proposals[0]) == ["decided_before"] and len(view.orders[0].earlier_decisions) == 2


def make_prohibited(database, review_id):
    return show(database, review_id, today=TODAY + timedelta(days=30))


def make_completed(database, review_id):
    """As in recorded_meanwhile. Here the database has two rules against it."""
    rules_against_it = [UNDER_REVIEW, "decision_against_a_remedy_is_remembered"]
    for rule in rules_against_it:
        with pytest.raises(DatabaseError, match="needs an approval|decided against this before"):
            database.record_action(refund("HM-LMP-01", 3_598, "SS-1056", "T-0"))
        sql(f"DROP TRIGGER {rule}")(database)
    database.record_action(refund("HM-LMP-01", 3_598, "SS-1056", "T-0"))
    assert database.upgrade() == rules_against_it
    return show(database, review_id)


def make_unsound(database, review_id):
    unprotected("UPDATE reviews SET evidence_problems = '[\"x\"]' WHERE closed_at IS NULL", FACTS)(database)
    return show(database, review_id)


def settle_newer(database, review_id):
    close(database, claimed(database, LAMPS, "T-3"), decision="handled_manually", outcome="settled_outside")
    return show(database, review_id)


def reject_newer(database, review_id):
    close(database, claimed(database, LAMPS, "T-3"))
    return show(database, review_id)


@pytest.mark.parametrize("make, final", [
    (make_prohibited, "prohibited"),
    (make_completed, "already_completed"),
    (make_unsound, "evidence_problems"),
    (settle_newer, "settled_outside"),
    (reject_newer, "decided_in_newer_review"),
])  # fmt: skip
def test_final_blocker_wins_over_reconsidering(database, make, final):
    close(database, claimed(database, LAMPS, "T-1"))
    second = claimed(database, LAMPS)
    assert show(database, second).proposals[0].needs_reconsideration
    view = make(database, second)
    [item], shown = view.proposals, format_review(view)
    assert {final, "decided_before"} <= set(blockers(item))
    assert not item.needs_reconsideration and not item.could_be_approved
    # Both are shown, but nothing suggests that reconsidering would be enough.
    assert "CANNOT BE APPROVED:" in shown and "  Decided before:\n    ! Review " in shown
    assert "RECONSIDERATION" not in shown and "could approve" not in shown


def test_objection_of_policy_wins_over_reconsidering(database):
    close(database, claimed(database, SAFETY, "T-1"))
    [item] = show(database, claimed(database, SAFETY)).proposals
    assert blockers(item) == ["decided_before", "other_objection"] and not item.needs_reconsideration


@pytest.mark.parametrize("code", BlockerCode)
def test_only_an_earlier_decision_can_be_reconsidered(database, code):
    """Every blocker by itself and beside an earlier decision, also one that is added later."""
    opened(database, [BOTH_ITEMS], "SS-1056")
    stored = show(database).proposals[0].stored
    fine = VALID | {"verdict": "allowed", "reason_codes": ["eligible"], "items": [ITEM], "stored": stored}
    this, before = ({"code": c, "message": "x"} for c in (code, "decided_before"))
    for found in ([this], [this, before], [before, this]):
        item = ProposalView(**fine, blockers=found)
        assert item.needs_reconsideration == (code == "decided_before") and not item.could_be_approved
    assert not ProposalView(**fine, blockers=[]).needs_reconsideration


@pytest.mark.parametrize("changes", [
    {"verdict": "prohibited"}, {"verdict": "needs_information"}, {"items": None}, {"order_id": None},
])  # fmt: skip
def test_earlier_decision_does_not_replace_the_final_blocker(database, changes):
    """Otherwise reconsidering would seem to be enough for something that policy does not permit."""
    opened(database, [BOTH_ITEMS], "SS-1056")
    stored = show(database).proposals[0].stored
    fine = VALID | {"verdict": "allowed", "reason_codes": ["eligible"], "items": [ITEM], "stored": stored}
    with pytest.raises(ValidationError, match="blocker that is final"):
        ProposalView(**fine | changes, blockers=[{"code": "decided_before", "message": "x"}])


# --- Conflicts ----------------------------------------------------------------


@pytest.mark.parametrize("claims, skus", [
    ([LAMPS, LAMP_REPLACEMENT], ["HM-LMP-01"]),
    ([LAMP_REPLACEMENT, LAMPS], ["HM-LMP-01"]),
    ([BOTH_ITEMS, LAMP_REPLACEMENT], ["HM-LMP-01"]),  # policy does not report this one
    ([BOTH_ITEMS, BOTH_ITEMS | {"action_type": "replacement"}], ["HM-LMP-01", "EL-BUD-01"]),
])  # fmt: skip
def test_two_remedies_for_an_item_conflict(database, claims, skus):
    agent = FakeAgent(looks_up("SS-1056"), proposals=claims, decision="escalate")
    opened(database, [], "SS-1056", agent=agent)
    view, shown = show(database), text(database)
    [conflict] = view.conflicts
    assert (conflict.positions, conflict.order_id, conflict.skus) == ((1, 2), "SS-1056", skus)
    assert [p.conflicts_with for p in view.proposals] == [[2], [1]]
    # Both are described alike, and nothing suggests a winner.
    assert [p.could_be_approved for p in view.proposals] == [True, True]
    assert shown.count("Only one can proceed.") == 2 and "The system does not choose." in shown
    assert not any(word in shown.lower() for word in ("recommend", "prefer", "suggest"))


def test_conflicts_are_found_for_every_pair(tmp_path):
    database = custom_database(tmp_path, 6_000, 6_000)
    first, second = ("ITEM-0", 1), ("ITEM-1", 1)
    claims = [
        proposal(order_id="SS-3000", items=[first, second]),
        proposal("replacement", "SS-3000", items=[first]),
        proposal("replacement", "SS-3000", items=[second]),
    ]
    opened(database, claims, "SS-3000", email=BUYER)
    view = show(database)
    assert [c.positions for c in view.conflicts] == [(1, 2), (1, 3)]
    assert [p.conflicts_with for p in view.proposals] == [[2, 3], [1], [1]]


def test_same_item_in_different_orders_is_no_conflict(one_customer):
    """SS-1042 and SS-1056 both contain the lamp."""
    opened(one_customer, [BOTH_ITEMS, proposal(items=[("HM-LMP-01", 1)])], "SS-1056", "SS-1042", email=BUYER)
    view = show(one_customer)
    assert len(view.proposals) == 2 and view.conflicts == []


# --- Amounts ------------------------------------------------------------------


@pytest.mark.parametrize("earlier", [0, 1_000])
def test_amounts_of_all_claims_are_added(tmp_path, earlier):
    """₹4,000 + ₹2,000 + ₹2,000 is ₹8,000. Checked one by one, each may look harmless."""
    database = custom_database(tmp_path, 1_000, 4_000, 2_000, 2_000)
    if earlier:
        database.record_action(refund("ITEM-0", earlier, "SS-3000", "T-0"))
    claims = [proposal(order_id="SS-3000", items=[(f"ITEM-{n}", 1)]) for n in (1, 2, 3)]
    opened(database, claims, "SS-3000", email=BUYER)
    [order] = show(database).orders
    assert (order.returned_inr, order.proposed_inr, order.together_inr) == (earlier, 8_000, 8_000 + earlier)
    assert order.is_over_limit and "ABOVE the ₹5,000 limit" in text(database)
    assert "₹6,000" not in text(database)


@pytest.mark.parametrize("price, over", [(5_000, False), (5_001, True)])
def test_exactly_the_limit_is_not_above_it(tmp_path, price, over):
    database = custom_database(tmp_path, price)
    asks = FakeAgent(looks_up("SS-3000"), proposals=[proposal(order_id="SS-3000")], decision="escalate")
    opened(database, [], "SS-3000", email=BUYER, agent=asks)
    assert show(database).orders[0].is_over_limit == over


def test_item_that_is_claimed_twice_counts_once(database):
    claims = [BOTH_ITEMS, BOTH_ITEMS | {"reason": "faulty"}]
    opened(database, claims, "SS-1056")
    view = show(database)
    assert [p.amount_inr for p in view.proposals] == [6_097, 6_097]
    assert view.orders[0].proposed_inr == 6_097


def test_proposal_without_an_amount_is_named(database):
    opened(database, [proposal(reason="payment_dispute")], "SS-1042")
    [order] = show(database).orders
    assert (order.proposed_inr, order.not_calculated) == (0, [1])
    assert "amount not calculated" in text(database) and "Without an amount: proposal 1" in text(database)


def test_cancelling_an_unpaid_order_returns_nothing(database):
    sql("UPDATE orders SET payment_method = 'cod' WHERE order_id = 'SS-1048'")(database)
    asks = FakeAgent(looks_up("SS-1048"), proposals=[proposal("cancellation", "SS-1048", None)], decision="escalate")
    opened(database, [], "SS-1048", agent=asks)
    view = show(database)
    assert view.proposals[0].amount_inr == 0 and view.proposals[0].could_be_approved
    assert view.orders[0].not_calculated == []


# --- Closed reviews -----------------------------------------------------------


def test_closed_review_shows_what_was_saved(database):
    review_id = opened(database, [BOTH_ITEMS], "SS-1056")
    close(database, review_id, reason="No photo\nREVIEW 9 · approved")
    view, shown = show(database, review_id), text(database, review_id)
    [item] = view.proposals
    assert blockers(item) == ["review_closed"] and item.verdict is None
    assert view.fingerprint == "saved-fingerprint" and view.orders[0].facts is None
    assert "CLOSED" in shown and "rejected: No photo REVIEW 9 · approved" in shown
    assert "under the name Asha (as entered, not proof of identity)" in shown
    assert "CUSTOMER'S TEXT" not in shown and "could approve" not in shown and "Nothing has been approved" not in shown


def test_closed_review_without_proposals_shows_its_outcome(database):
    review_id = opened(database, [], "SS-1042", triage=CRITICAL)
    close(database, review_id, outcome="referred", reason="Sent to the safety team")
    assert "Outcome: referred: Sent to the safety team" in text(database, review_id)


def test_closed_review_shows_what_was_approved_and_reconsidered(database):
    first = claimed(database, LAMPS, "T-1")
    close(database, first)
    second = claimed(database, LAMPS)
    link = {"reconsiders_review_id": first, "reconsideration_reason": "The photo\narrived"}
    carry_out(database, [*approval(4, second, amount=3_598, order_id="SS-1056", ticket_id="T-2", **link), *finishing(second)])
    view, shown = show(database, second), text(database, second)
    assert "Approved: ₹3,598 · recorded as action 4" in shown
    assert f"Reconsidered review {first}: The photo arrived" in shown
    assert blockers(view.proposals[0]) == ["review_closed"] and not view.proposals[0].needs_reconsideration
    assert "Approved:" not in text(database, first) and "Reconsidered" not in text(database, first)


# --- The view as part of something larger -------------------------------------


@pytest.mark.parametrize("closed", [False, True])
def test_build_view_and_show_review_are_the_same(database, closed):
    review_id = opened(database, [BOTH_ITEMS], "SS-1056")
    if closed:
        close(database, review_id)
    built = build_view(review_id, database=database, today=TODAY)
    assert built == show(database, review_id) and built.review.review_id == review_id
    with database.transaction() as tx:
        assert build_view(review_id, database=tx, today=TODAY) == built
        assert show_review(review_id, database=tx, today=TODAY) == built
        assert build_view(99, database=tx, today=TODAY) is None
    with database.snapshot() as snapshot:
        assert build_view(review_id, database=snapshot, today=TODAY) == built


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_view_in_a_transaction_sees_what_is_not_saved_yet(database, journal_mode):
    with closing(sqlite3.connect(database.path)) as connection:
        connection.execute(f"PRAGMA journal_mode = {journal_mode}")
    sql(f"DROP TRIGGER {UNDER_REVIEW}")(database)  # see recorded_meanwhile
    review_id = opened(database, [BOTH_ITEMS], "SS-1056")
    before, rows = show(database, review_id), everything(database)
    with pytest.raises(ZeroDivisionError):
        with database.transaction() as tx:
            assert build_view(review_id, database=tx, today=TODAY).fingerprint == before.fingerprint
            tx.record_action(refund("EL-BUD-01", 2_499, "SS-1056", "T-9"))  # possible after a view
            inside = build_view(review_id, database=tx, today=TODAY)
            assert inside.orders[0].returned_inr == 2_499 and inside.fingerprint != before.fingerprint
            assert "already_completed" in blockers(inside.proposals[0])
            1 / 0
    assert everything(database) == rows and show(database, review_id) == before


def test_view_in_a_transaction_only_reads_and_opens_nothing(one_customer, monkeypatch):
    close(one_customer, opened(one_customer, [BOTH_ITEMS], "SS-1056", email=BUYER))
    review_id = opened(one_customer, [BOTH_ITEMS, proposal()], "SS-1056", "SS-1042", ticket_id="T-2", email=BUYER)
    statements = []
    with one_customer.transaction() as tx:
        with tx._connect() as connection:
            connection.set_trace_callback(statements.append)
        monkeypatch.setattr(sqlite3, "connect", lambda *args, **kwargs: pytest.fail("a second connection"))
        build_view(review_id, database=tx, today=TODAY)
        assert statements[:2] == ["PRAGMA query_only", "PRAGMA query_only = ON"]
        assert statements[-1] == "PRAGMA query_only = 0"
        assert len(statements) > 5 and all(s.lstrip().startswith("SELECT") for s in statements[2:-1])


# --- Nothing is changed -------------------------------------------------------


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_showing_never_changes_the_database(database, journal_mode):
    first = opened(database, [BOTH_ITEMS], "SS-1056")
    close(database, first)
    opened(database, [], "SS-1042", ticket_id="T-2", triage=CRITICAL)
    with closing(sqlite3.connect(database.path)) as connection:
        connection.execute(f"PRAGMA journal_mode = {journal_mode}")
    before, rows = database.path.read_bytes(), everything(database)
    for _ in range(2):
        list_reviews(database)
        text(database, first)
        text(database)
        show_review(99, database=database, today=TODAY)
    assert database.path.read_bytes() == before and everything(database) == rows


def test_showing_uses_one_read_only_connection_and_transaction(one_customer, monkeypatch):
    review_id = opened(one_customer, [BOTH_ITEMS, proposal()], "SS-1056", "SS-1042", email=BUYER)
    connect, opened_with, statements = sqlite3.connect, [], []

    def watched(target, *args, **kwargs):
        opened_with.append(str(target))
        connection = connect(target, *args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    monkeypatch.setattr(sqlite3, "connect", watched)
    for call in (lambda: show(one_customer, review_id), lambda: list_reviews(one_customer)):
        opened_with.clear()
        statements.clear()
        call()
        assert len(opened_with) == 1 and opened_with[0].endswith("?mode=ro")
        assert statements[1] == "BEGIN" and statements[-1] == "COMMIT"
        assert all(s.lstrip().startswith("SELECT") for s in statements[2:-1])


@pytest.mark.parametrize("journal_mode", ["delete", "wal"])
def test_view_never_mixes_two_states(database, monkeypatch, journal_mode):
    """Somebody records a refund after the first read. Whether they must wait is not assumed."""
    review_id = opened(database, [BOTH_ITEMS], "SS-1056")
    with closing(sqlite3.connect(database.path)) as connection:
        connection.execute(f"PRAGMA journal_mode = {journal_mode}")
    before, find = show(database, review_id), review_module.find_customer_order
    sql(f"DROP TRIGGER {UNDER_REVIEW}")(database)  # see recorded_meanwhile
    saving = []

    with ThreadPoolExecutor(1) as pool:

        def find_while_somebody_saves(*args):
            if not saving:
                saving.append(pool.submit(database.record_action, refund("EL-BUD-01", 2_499, "SS-1056", "T-9")))
                wait(saving, timeout=0.5)
            return find(*args)

        monkeypatch.setattr(review_module, "find_customer_order", find_while_somebody_saves)
        during = show(database, review_id)
        saving[0].result(timeout=30)
    assert during == before
    after = show(database, review_id)
    assert after.orders[0].returned_inr == 2_499 and after.fingerprint != before.fingerprint
    assert blockers(after.proposals[0]) == ["already_completed", "prohibited"]


def test_missing_database_or_tables(tmp_path, database):
    with pytest.raises(DatabaseError, match="no database"):
        list_reviews(Database(tmp_path / "missing.db"))
    assert not (tmp_path / "missing.db").exists()
    with closing(sqlite3.connect(database.path)) as connection:
        for table in ("review_actions", "review_orders", "reviews"):
            connection.execute(f"DROP TABLE {table}")
    with pytest.raises(DatabaseError, match="--upgrade"):
        show_review(1, database=database, today=TODAY)


# --- Fingerprint --------------------------------------------------------------


def unprotected(statement, trigger):
    """Change what a trigger protects, to show that the fingerprint would notice."""

    def change(database):
        sql(f"DROP TRIGGER {trigger}")(database)
        sql(statement)(database)

    return change


FACTS, PROPOSALS = "review_facts_cannot_be_changed", "proposal_and_decision_are_final"
NOTICED = {
    "status": sql("UPDATE orders SET status = 'shipped', delivered_date = NULL WHERE order_id = 'SS-1056'"),
    "quantity": sql("UPDATE order_items SET quantity = 3 WHERE order_id = 'SS-1056' AND sku = 'HM-LMP-01'"),
    "price": sql("UPDATE order_items SET unit_price_inr = 1800 WHERE order_id = 'SS-1056' AND sku = 'HM-LMP-01'"),
    "price of the other item": sql("UPDATE order_items SET unit_price_inr = 2500 WHERE order_id = 'SS-1056' AND sku = 'EL-BUD-01'"),
    "returnable": sql("UPDATE order_items SET returnable = 0 WHERE order_id = 'SS-1056' AND sku = 'HM-LMP-01'"),
    "category": sql("UPDATE order_items SET category = 'kitchen' WHERE order_id = 'SS-1056' AND sku = 'HM-LMP-01'"),
    "payment": sql("UPDATE orders SET payment_method = 'card' WHERE order_id = 'SS-1056'"),
    "delivery date": sql("UPDATE orders SET delivered_date = '2026-12-20' WHERE order_id = 'SS-1056'"),
    "owner": sql("UPDATE orders SET customer_email = 'new@example.com' WHERE order_id = 'SS-1056'"),
    "refund": lambda db: recorded_meanwhile(db, refund("EL-BUD-01", 2_499, "SS-1056", "T-9")),
    "replacement": lambda db: recorded_meanwhile(
        db, NewAction(ticket_id="T-9", action_type="replacement", order_id="SS-1056", sku="EL-BUD-01", reason="x")
    ),
    "evidence problems": unprotected("UPDATE reviews SET evidence_problems = '[\"x\"]'", FACTS),
    "unmatched orders": unprotected("UPDATE reviews SET unmatched_order_ids = '[\"SS-9999\"]'", FACTS),
    "protected order": sql("INSERT INTO review_orders VALUES (2, 'SS-1042', 'whole_ticket')"),
    "reason of protection": unprotected("UPDATE review_orders SET reason = 'order_unclear'", "protected_order_cannot_be_changed"),
    "requested action": unprotected("UPDATE review_actions SET proposal = replace(proposal, 'refund', 'replacement')", PROPOSALS),
    "requested items": unprotected("""UPDATE review_actions SET affected_skus = '["EL-BUD-01"]'""", PROPOSALS),
    "one more proposal": sql(
        "INSERT INTO review_actions (review_id, position, order_id, affected_skus, proposal) "
        "SELECT review_id, 2, order_id, affected_skus, proposal FROM review_actions"
    ),
}  # fmt: skip


@pytest.fixture
def reviewed(database):
    """One review of the lamps, on an order that also contains earbuds."""
    asks = FakeAgent(looks_up("SS-1056"), proposals=[LAMPS], decision="escalate")
    assert opened(database, [], "SS-1056", agent=asks) == 2
    return database


@pytest.mark.parametrize("change", NOTICED.values(), ids=NOTICED)
def test_changed_fact_changes_the_fingerprint(reviewed, change):
    before = show(reviewed, 2).fingerprint
    change(reviewed)
    assert show(reviewed, 2).fingerprint != before


@pytest.mark.parametrize("statement, trigger", [
    ("UPDATE reviews SET evidence_problems = '[\"{}\"]'", FACTS),
    ("UPDATE review_actions SET proposal = json_set(proposal, '$.reason', '{}')", PROPOSALS),
], ids=["evidence", "request"])  # fmt: skip
def test_change_without_any_other_effect_changes_the_fingerprint(reviewed, statement, trigger):
    """One problem instead of another, and one permitted reason instead of another."""
    unprotected(statement.format("faulty"), trigger)(reviewed)
    before = show(reviewed, 2)
    sql(statement.format("wrong_item"))(reviewed)
    after = show(reviewed, 2)
    assert (after.proposals[0].verdict, after.proposals[0].blockers) == (
        before.proposals[0].verdict,
        before.proposals[0].blockers,
    )
    assert after.fingerprint != before.fingerprint


def test_changed_policy_result_changes_the_fingerprint(reviewed, monkeypatch):
    before = show(reviewed, 2).fingerprint
    late = show(reviewed, 2, today=TODAY + timedelta(days=30))
    assert late.proposals[0].verdict == "prohibited" and late.fingerprint != before
    monkeypatch.setattr(rules, "REFUND_AUTO_APPROVE_LIMIT_INR", 5_001)  # the verdict stays the same
    same_verdict = show(reviewed, 2)
    assert same_verdict.proposals[0].verdict == "allowed" and same_verdict.fingerprint != before


def test_earlier_decision_changes_the_fingerprint(reviewed):
    before = show(reviewed, 2).fingerprint
    other = opened(reviewed, [BOTH_ITEMS], "SS-1056", ticket_id="T-2")
    assert show(reviewed, 2).fingerprint == before  # an open review does not
    close(reviewed, other)
    assert show(reviewed, 2).fingerprint != before


DECISIONS = {
    "rejected": ([LAMPS], {}, {"decision": "rejected"}),
    "referred": ([LAMPS], {}, {"decision": "handled_manually", "outcome": "referred"}),
    "no remedy": ([LAMPS], {}, {"decision": "handled_manually", "outcome": "no_remedy"}),
    "settled outside": ([LAMPS], {}, {"decision": "handled_manually", "outcome": "settled_outside"}),
    "other item": ([EARBUDS], {}, {"decision": "rejected"}),
    "whole order": ([], {"triage": CRITICAL}, {"outcome": "no_remedy"}),
    "unclear order": ([UNCLEAR], {}, {"decision": "handled_manually", "outcome": "no_remedy"}),
}


def test_every_human_decision_changes_the_fingerprint_in_its_own_way(tmp_path):
    """Newer and older decisions, about the item, another item, the order or an unclear order."""
    found = {}
    for number, (name, (claims, how, result)) in enumerate(DECISIONS.items()):
        for is_newer in (True, False):
            database = Database(tmp_path / f"{number}{is_newer}.db")
            database.reset(ORDERS.values(), [])
            tickets = ("T-1", "T-2") if is_newer else ("T-2", "T-1")
            review_id = claimed(database, LAMPS, "T-1") if is_newer else None
            agent = how or {"agent": FakeAgent(looks_up("SS-1056"), proposals=claims, decision="escalate")}
            other = opened(database, [], "SS-1056", ticket_id=tickets[1] if is_newer else "T-2", **agent)
            review_id = review_id or claimed(database, LAMPS, "T-1")
            before = show(database, review_id).fingerprint
            close(database, other, **result)
            found[name, is_newer] = show(database, review_id).fingerprint
            assert found[name, is_newer] != before
    assert len(set(found.values())) == 2 * len(DECISIONS)


@pytest.mark.parametrize("claims, how", [([LAMPS], {}), ([], {"triage": CRITICAL})], ids=["proposal", "whole order"])
def test_wording_of_an_earlier_reason_does_not_change_the_fingerprint(database, claims, how):
    agent = how or {"agent": FakeAgent(looks_up("SS-1056"), proposals=claims, decision="escalate")}
    first = opened(database, [], "SS-1056", **agent)
    close(database, first, **{"outcome": "no_remedy", "decision": "handled_manually"})
    second = claimed(database, LAMPS)
    before = show(database, second)
    table = "review_actions" if claims else "reviews"
    unprotected(f"UPDATE {table} SET reason = 'other words' WHERE review_id = {first}", PROPOSALS if claims else "closed_review_is_final")(database)
    assert show(database, second) == before and "other words" in text(database, first)


def test_what_an_earlier_decision_was_about_is_in_the_fingerprint(database):
    """The triggers prevent these changes. If somebody removes them, the blockers stay the same."""
    first = claimed(database, LAMPS, "T-1")
    close(database, first)
    second = claimed(database, LAMPS)
    sql(f"DROP TRIGGER {PROPOSALS}")(database)
    found = [show(database, second)]
    for change in ("""affected_skus = '["HM-LMP-01", "EL-BUD-01"]'""", "affected_skus = '[]'", "order_id = NULL"):
        sql(f"UPDATE review_actions SET {change} WHERE review_id = {first}")(database)
        found.append(show(database, second))
    assert [view.orders[0].earlier_decisions[0].scope for view in found] == ["items", "items", "whole_order", "unclear_order"]
    assert all(blockers(view.proposals[0]) == ["decided_before"] for view in found)
    assert len({view.fingerprint for view in found}) == 4


def test_decision_about_another_order_does_not_change_the_fingerprint(one_customer):
    review_id = claimed(one_customer, LAMPS, "T-1", email=BUYER)
    other = claimed(one_customer, proposal(), "T-2", "SS-1042", email=BUYER)
    before = show(one_customer, review_id)
    close(one_customer, other)
    assert show(one_customer, review_id) == before


def test_wording_of_a_blocker_does_not_change_the_fingerprint(database, monkeypatch):
    close(database, claimed(database, LAMPS, "T-1"))
    second = claimed(database, LAMPS)
    before = show(database, second)
    monkeypatch.setattr(review_module, "_describe_earlier", lambda earlier: "Other words")
    after = show(database, second)
    assert after.proposals[0].blockers[0].message == "Other words" != before.proposals[0].blockers[0].message
    assert after.fingerprint == before.fingerprint


UNNOTICED = {
    "item name": sql("UPDATE order_items SET name = 'A lamp'"),
    "customer name": sql("UPDATE orders SET customer_name = 'N. Gupta'"),
    "tracking number": sql("UPDATE orders SET tracking_number = 'OTHER'"),
    "another order": sql("UPDATE orders SET status = 'cancelled' WHERE order_id = 'SS-1042'"),
    "action on another order": lambda db: db.record_action(refund(ticket_id="T-9")),
    "new escalation": lambda db: db.record_action(note("T-8", order_id="SS-1056")),
    "wording of the cause": unprotected("UPDATE reviews SET opened_because = 'other words'", FACTS),
    "spacing of the stored proposal": unprotected("UPDATE review_actions SET proposal = json(proposal)", PROPOSALS),
}


@pytest.mark.parametrize("change", UNNOTICED.values(), ids=UNNOTICED)
def test_other_changes_do_not_change_the_fingerprint(reviewed, change):
    before = show(reviewed, 2).fingerprint
    change(reviewed)
    assert show(reviewed, 2).fingerprint == before


def test_wording_and_formatting_do_not_change_the_fingerprint(reviewed, monkeypatch):
    before, shown = show(reviewed, 2), text(reviewed, 2)
    make = policy_rules._result

    def reworded(*findings, **kwargs):
        return make(*(f._replace(message="Other words") for f in findings), **kwargs)

    monkeypatch.setattr(policy_rules, "_result", reworded)
    monkeypatch.setattr(review_module, "find_holds", lambda *args: [])
    monkeypatch.setattr(review_module, "_WIDTH", 10)
    after = show(reviewed, 2)
    assert after.proposals[0].policy_messages == ["Other words"] != before.proposals[0].policy_messages
    assert after.fingerprint == before.fingerprint and text(reviewed, 2) != shown


def test_message_that_counts_days_does_not_change_the_fingerprint(database):
    """ "9 days late" becomes "10 days late" after midnight."""
    sql("UPDATE orders SET status = 'processing', shipped_date = NULL, tracking_number = NULL "
        "WHERE order_id = 'SS-1046'")(database)  # fmt: skip
    opened(database, [proposal("refund", "SS-1046", "late_delivery")], "SS-1046")
    today, tomorrow = show(database), show(database, today=TODAY + timedelta(days=1))
    assert today.proposals[0].policy_messages != tomorrow.proposals[0].policy_messages
    assert today.fingerprint == tomorrow.fingerprint


def test_wording_of_a_warning_does_not_change_the_fingerprint(database, monkeypatch):
    sql("UPDATE orders SET status = 'processing', shipped_date = NULL, tracking_number = NULL "
        "WHERE order_id = 'SS-1046'")(database)  # fmt: skip
    opened(database, [proposal("refund", "SS-1046", "late_delivery")], "SS-1046")
    before = show(database)
    find = review_module.find_holds
    monkeypatch.setattr(review_module, "find_holds", lambda *a: [h._replace(reason="Other words") for h in find(*a)])
    after = show(database)
    assert after.proposals[0].warnings == ["Other words"] != before.proposals[0].warnings
    assert after.fingerprint == before.fingerprint


def test_order_of_equal_facts_does_not_matter(reviewed):
    before = show(reviewed, 2).fingerprint
    with closing(sqlite3.connect(reviewed.path)) as connection:  # the same items, stored in another order
        rows = connection.execute("SELECT * FROM order_items WHERE order_id = 'SS-1056' ORDER BY rowid DESC").fetchall()
        connection.execute("DELETE FROM order_items WHERE order_id = 'SS-1056'")
        connection.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        [(stored,)] = connection.execute("SELECT proposal FROM review_actions").fetchall()
        connection.execute(f"DROP TRIGGER {PROPOSALS}")
        connection.execute("UPDATE review_actions SET proposal = ?", (json.dumps(dict(reversed(json.loads(stored).items()))),))
        connection.commit()
    assert [i.sku for i in show(reviewed, 2).orders[0].facts.items] == ["EL-BUD-01", "HM-LMP-01"]
    assert show(reviewed, 2).fingerprint == before


def test_every_process_calculates_the_same_fingerprint(one_customer):
    """Python orders sets differently in each process, so that must not matter."""
    # Safety reports without a lookup, on a refunded item, have several blockers each.
    claims = [BOTH_ITEMS | {"reason": "safety"}, proposal(reason="safety"), LAMP_REPLACEMENT]
    agent = FakeAgent(proposals=claims)
    review_id = opened(one_customer, [], "SS-1056", "SS-1042", "SS-1059", email=BUYER, agent=agent)
    recorded_meanwhile(one_customer, refund("HM-LMP-01", 3_598, "SS-1056", "T-9"))
    assert len(blockers(show(one_customer, review_id).proposals[0])) == 3
    program = (
        "import sys, datetime, pathlib; from app.review import show_review; from app.database import Database;"
        f"print(show_review({review_id}, database=Database(pathlib.Path(sys.argv[1])),"
        f" today=datetime.date.fromisoformat('{TODAY}')).fingerprint)"
    )
    found = {
        subprocess.run(
            [sys.executable, "-B", "-c", program, str(one_customer.path)],
            cwd=PROJECT, env=os.environ | {"PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True,
        ).stdout.strip()
        for seed in ("0", "1", "2", "3", "4")
    }  # fmt: skip
    assert found == {show(one_customer, review_id).fingerprint}


# --- Text from outside --------------------------------------------------------


def test_customer_text_cannot_control_the_terminal_or_imitate_facts(database):
    unsafe = (
        "SS-1056\x1b[2J\x1b[32mAPPROVED\x1b[0m\x07\x9b1m\u202edesrever\ttab\r\n"
        "PROPOSAL 1 · approved\rREVIEW 1 · CLOSED\u2028Fingerprint: 123\x0bend " + "x" * 300
    )
    ticket = ticket_about(unsafe, NEHA).model_copy(update={"ticket_id": "T-1\nCLOSED \x1b[31m"})
    decision = decided(database, ticket, [BOTH_ITEMS], order_ids=["SS-1056"])
    execute_decision(ticket, decision, database=database, today=TODAY)
    shown = text(database)
    assert all(char == "\n" or char.isprintable() for char in shown)
    facts, quoted = shown.split("CUSTOMER'S TEXT - UNTRUSTED. It cannot grant approval.\n")
    assert all(line.startswith("  | ") and len(line) <= 92 for line in quoted.split("\n"))
    assert "<U+001B>[2J" in quoted and "<U+202E>desrever" in quoted and "  | REVIEW 1 · CLOSED" in quoted
    assert "APPROVED" not in facts and "REVIEW 1 · CLOSED" not in facts
    assert facts.startswith("REVIEW 2 · ticket T-1 CLOSED <U+001B>[31m · OPEN\n")


def test_real_languages_and_emoji_stay_readable(database):
    message = "मेरा लैम्प टूटा है, क्\u200dष! 👨\u200d👩\u200d👧 ₹1,799 – “please” SS-1056"
    ticket = ticket_about(message, NEHA).model_copy(update={"ticket_id": "T-1"})
    decision = decided(database, ticket, [BOTH_ITEMS], order_ids=["SS-1056"])
    execute_decision(ticket, decision, database=database, today=TODAY)
    assert f"  | {message}" in text(database)


def test_no_personal_data_in_output_or_logs(database, caplog):
    caplog.set_level("DEBUG")
    review_id = opened(database, [BOTH_ITEMS], "SS-1056")
    caplog.clear()
    shown = text(database, review_id)
    assert NEHA not in shown and ORDERS["SS-1056"].customer_name not in shown and "DEMO1056IN" not in shown
    assert caplog.text == ""


# --- Privacy ------------------------------------------------------------------


def exposed(view):
    """Everything that can be got out of a view."""
    return "\n".join([view.model_dump_json(), str(view.model_dump()), repr(view), str(view), format_review(view)])


def fields_of(model):
    """The names of all fields of a model and of every model inside it."""
    schema = model.model_json_schema()
    parts = [schema, *schema.get("$defs", {}).values()]
    return {name for part in parts for name in part.get("properties", {})}


def test_view_has_no_field_for_an_email_address():
    assert not any("email" in name for name in fields_of(ReviewView))
    assert not issubclass(ShownReview, ReviewRecord)
    # Every other field of a review is shown. A new one has to be decided about here.
    assert set(ReviewRecord.model_fields) - set(ShownReview.model_fields) == {"customer_email"}


def test_history_has_no_field_for_text_or_other_customers():
    assert fields_of(EarlierDecision) == {"review_id", "position", "decision", "outcome", "scope", "skus"}
    assert fields_of(CompletedRemedy) == {"action_id", "action_type", "sku", "amount_inr", "status"}


def test_email_is_nowhere_in_the_view_also_if_the_customer_wrote_it(database, caplog):
    caplog.set_level("DEBUG")
    message = f"I am {NEHA}, or {NEHA.upper()}. My lamps of SS-1056 broke. Write to other@example.com"
    ticket = ticket_about(message, NEHA).model_copy(update={"ticket_id": "T-1", "subject": f"From {NEHA.title()}"})
    execute_decision(ticket, decided(database, ticket, [BOTH_ITEMS], order_ids=["SS-1056"]), database=database, today=TODAY)
    caplog.clear()
    view = show(database)
    assert NEHA.lower() not in exposed(view).lower() and caplog.text == ""
    assert view.review.ticket_text.count("[sender's email]") == 3 and "My lamps of SS-1056 broke." in view.review.ticket_text
    # Ownership was still checked with it, and the stored review keeps it until it is closed.
    assert view.orders[0].belongs_to_sender and view.proposals[0].could_be_approved
    stored = database.get_review(view.review.review_id)
    assert stored.customer_email == NEHA and message in stored.ticket_text


SECRET = "SECRET Neha 98765"


def closed_with_a_secret(database, kind, **kwargs):
    """A closed review whose reviewer wrote personal data. Returns its ID."""
    orders = ("SS-1056", "SS-1042") if kind in ("several orders", "unclear order") else ("SS-1056",)
    claims = {"several orders": [LAMPS, proposal()], "unclear order": [UNCLEAR], "no proposals": []}.get(kind, [LAMPS])
    agent = FakeAgent(*[looks_up(i) for i in orders], proposals=claims, decision="escalate")
    how = {"triage": CRITICAL} if kind == "no proposals" else {"agent": agent}
    review_id = opened(database, [], *orders, **how, **kwargs)
    if kind == "approved":
        done = approval(3, review_id, amount=3_598, order_id="SS-1056", reason=SECRET)
        carry_out(database, [*done, *finishing(review_id)])
        return review_id
    manual = {} if kind == "rejected" else {"decision": "handled_manually", "outcome": "no_remedy"}
    close(database, review_id, reason=SECRET, **manual)
    return review_id


@pytest.mark.parametrize("new_owner", [False, True], ids=["same owner", "new owner"])
@pytest.mark.parametrize("kind", ["rejected", "handled", "no proposals", "unclear order", "several orders", "approved"])
def test_reason_of_another_review_is_never_exposed(one_customer, caplog, kind, new_owner):
    first = closed_with_a_secret(one_customer, kind, email=BUYER)
    buyer = BUYER
    if new_owner:
        buyer = "new@example.com"
        sql(f"UPDATE orders SET customer_email = '{buyer}' WHERE order_id = 'SS-1056'")(one_customer)
    second = claimed(one_customer, LAMPS, "T-2", email=buyer)
    caplog.set_level("DEBUG")
    caplog.clear()
    view = show(one_customer, second)
    listed = list_reviews(one_customer)
    assert view.orders[0].earlier_decisions[0].review_id == first  # it was read
    for secret in ("SECRET", "98765", "Asha", "SS-1042"):
        assert secret not in "\n".join([exposed(view), str(listed), caplog.text])
    # The audit record keeps the original, and the review itself shows it.
    assert SECRET in one_customer.get_review(first).model_dump_json() and SECRET in text(one_customer, first)


def test_reason_for_reconsidering_is_not_exposed_either(database):
    first = claimed(database, LAMPS, "T-1")
    close(database, first)
    second = claimed(database, LAMPS)
    link = {"reconsiders_review_id": first, "reconsideration_reason": SECRET}
    carry_out(database, [*approval(4, second, amount=3_598, order_id="SS-1056", ticket_id="T-2", **link), *finishing(second)])
    third = claimed(database, EARBUDS, "T-3")
    assert len(show(database, third).orders[0].earlier_decisions) == 2 and "SECRET" not in exposed(show(database, third))
    assert SECRET in text(database, second)


def test_reason_of_a_completed_action_is_not_in_the_view(database):
    review_id = claimed(database, LAMPS, "T-1")
    done = NewAction(ticket_id="T-0", action_type="refund", order_id="SS-1056", sku="EL-BUD-01", amount_inr=2_499, reason=SECRET)
    recorded_meanwhile(database, done)
    view = show(database, review_id)
    [completed] = view.orders[0].completed
    assert (completed.sku, completed.amount_inr, completed.status) == ("EL-BUD-01", 2_499, "completed")
    assert "SECRET" not in exposed(view) and database.list_actions()[-1].reason == SECRET


OLD_TICKET, NEW_OWNER = "TICKET-OF-NEHA-77", "new@example.com"


def change_owner(database):
    sql(f"UPDATE orders SET customer_email = '{NEW_OWNER}' WHERE order_id = 'SS-1056'")(database)


def activity_of_the_first_owner(database, kind):
    """What the first owner's ticket led to. Returns its review, if it has one."""
    if kind == "automatic refund":
        [done] = run(database, OLD_TICKET, [LAMPS], "SS-1056").records
        assert done.action_type == "refund"
        return None
    how = {"triage": CRITICAL} if kind == "no proposals" else {}
    review_id = opened(database, [], "SS-1056", ticket_id=OLD_TICKET, **how) if how else claimed(database, LAMPS, OLD_TICKET)
    if kind == "approved":
        done = approval(3, review_id, amount=3_598, order_id="SS-1056", ticket_id=OLD_TICKET, reason=SECRET)
        carry_out(database, [*done, *finishing(review_id)])
    elif kind != "still open":
        manual = {} if kind == "rejected" else {"decision": "handled_manually", "outcome": "no_remedy"}
        close(database, review_id, reason=SECRET, **manual)
    return review_id


ACTIVITIES = ["automatic refund", "approved", "rejected", "handled", "no proposals", "still open"]


@pytest.mark.parametrize("has_new_owner", [True, False], ids=["new owner", "same owner"])
@pytest.mark.parametrize("kind", ACTIVITIES)
def test_earlier_ticket_number_is_not_in_another_review(database, caplog, kind, has_new_owner):
    """Also not for the same owner, because the database does not say whose ticket it was."""
    activity_of_the_first_owner(database, kind)
    if has_new_owner:
        change_owner(database)
    second = claimed(database, EARBUDS, "T-NEW", email=NEW_OWNER if has_new_owner else NEHA)
    caplog.set_level("DEBUG")
    caplog.clear()
    view = show(database, second)
    [order] = view.orders
    assert order.belongs_to_sender and view.review.ticket_id == "T-NEW" and "ticket T-NEW" in format_review(view)
    assert OLD_TICKET not in exposed(view) and "SECRET" not in exposed(view) and caplog.text == ""
    # What happened is still shown, only without the ticket.
    assert order.completed or order.earlier_decisions or order.other_open_reviews
    if kind in ("automatic refund", "approved"):
        [done] = [a for a in database.list_actions() if a.ticket_id == OLD_TICKET and a.action_type == "refund"]
        assert [a.action_id for a in order.completed] == [done.action_id] and order.returned_inr == 3_598
        assert f"Completed: refund HM-LMP-01 ₹3,598 (action {done.action_id})" in format_review(view)


@pytest.mark.parametrize("kind", ACTIVITIES)
def test_audit_record_stays_complete_after_a_change_of_owner(database, kind):
    first = activity_of_the_first_owner(database, kind)
    records, stored = database.list_actions(), first and database.get_review(first)
    before = first and show(database, first)
    change_owner(database)
    second = claimed(database, EARBUDS, "T-NEW", email=NEW_OWNER)
    rows = everything(database)
    show(database, second)
    assert everything(database) == rows  # showing changes nothing
    assert database.list_actions()[: len(records)] == records
    assert any(action.ticket_id == OLD_TICKET for action in records)
    if first is None:
        return
    assert database.get_review(first) == stored and stored.ticket_id == OLD_TICKET
    original = show(database, first)
    assert original.review.ticket_id == OLD_TICKET and f"ticket {OLD_TICKET}" in format_review(original)
    if kind == "still open":  # the first owner's review must not show the order any more, nor the new ticket
        assert stored.customer_email == NEHA and stored.ticket_text
        assert not original.orders[0].belongs_to_sender and "T-NEW" not in exposed(original)
    else:
        assert original == before and SECRET in format_review(original) and "under the name" in format_review(original)
        assert stored.reviewer_name and stored.closed_at and stored.fingerprint


def test_history_of_somebody_elses_order_is_not_used(database):
    """Without ownership, the view does not even say that there was a decision."""
    first = closed_with_a_secret(database, "rejected")
    second = claimed(database, LAMPS)
    sql("UPDATE orders SET customer_email = 'new@example.com' WHERE order_id = 'SS-1056'")(database)
    view = show(database, second)
    assert "order_not_confirmed" in blockers(view.proposals[0]) and "decided_before" not in blockers(view.proposals[0])
    assert view.orders[0].earlier_decisions == view.orders[0].completed == []
    assert not view.proposals[0].needs_reconsideration and f"review {first}" not in exposed(view).lower()


# --- Separate from the agent --------------------------------------------------


def test_showing_reviews_needs_no_model_or_workflow():
    program = "import sys, app.review; print(*sorted(sys.modules))"
    loaded = subprocess.run(
        [sys.executable, "-B", "-c", program], cwd=PROJECT, capture_output=True, text=True, check=True
    ).stdout.split()  # fmt: skip
    for module in ("workflow", "agent", "tools", "executor", "prompts", "__main__"):
        assert f"app.agent.{module}" not in loaded
    assert not {"app.llm", "app.triage", "openai", "langchain", "chromadb"} & set(loaded)


def test_no_agent_module_knows_the_reviews():
    for path in (PROJECT / "app" / "agent").glob("*.py"):
        source = path.read_text(encoding="utf-8")
        assert "app.review" not in source and "import review" not in source


def test_module_offers_nothing_that_decides():
    source = Path(review_module.__file__).read_text(encoding="utf-8")
    assert not any(word in source for word in ("record_action", "save_review", ".transaction(", "INSERT", "UPDATE "))
    assert review_module.BlockerCode.__doc__ and BlockerCode.EVIDENCE_PROBLEMS in BlockerCode
    assert isinstance(TODAY, date)
