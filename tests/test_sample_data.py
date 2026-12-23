"""Check that the demo data is complete and agrees with the business rules.

The expected outcomes are the answer key for the evaluation, so a mistake here
would make a correct system look wrong.
"""

from collections import Counter
from datetime import timedelta

import pytest

from app import business_rules as rules
from app.config import Settings
from app.sample_data import (
    SampleDataError,
    load_knowledge_documents,
    load_knowledge_questions,
    load_orders,
    load_prior_actions,
    load_sample_tickets,
)
from app.schemas import (
    ActionType,
    Audience,
    Decision,
    Intent,
    Order,
    OrderStatus,
    PaymentMethod,
    Scenario,
    Sentiment,
    Urgency,
)

ORDERS = {order.order_id: order for order in load_orders()}
TICKETS = load_sample_tickets()
DOCUMENTS = {document.doc_id: document for document in load_knowledge_documents()}
QUESTIONS = load_knowledge_questions()
TODAY = Settings(_env_file=None, demo_date="2026-12-23").today
PRIOR_REFUNDS = Counter()
for prior in load_prior_actions():
    PRIOR_REFUNDS[prior.order_id] += prior.amount_inr


def ticket_id(ticket):
    return ticket.ticket_id


def order_for(ticket) -> Order | None:
    """The ticket's order, if it exists and belongs to this customer."""
    order = ORDERS.get(ticket.expected.order_ids[0]) if ticket.expected.order_ids else None
    return order if order and order.customer_email == ticket.customer_email else None


# --- Coverage -----------------------------------------------------------------


def test_all_scenarios_labels_and_decisions_are_covered():
    assert {t.scenario for t in TICKETS} == set(Scenario)
    assert {t.expected.primary_intent for t in TICKETS} == set(Intent)
    assert {t.expected.urgency for t in TICKETS} == set(Urgency)
    assert {t.expected.sentiment for t in TICKETS} == set(Sentiment)
    assert {t.expected.decision for t in TICKETS} == set(Decision)
    assert {a for t in TICKETS for a in t.expected.action_types} == set(ActionType)


def test_requested_scenarios_have_several_examples():
    counts = Counter(ticket.scenario for ticket in TICKETS)
    for scenario in ("refund", "damaged_product", "cancellation", "general_enquiry"):
        assert counts[scenario] >= 4
    assert counts["delayed_delivery"] >= 3


def test_ids_are_unique():
    assert len(ORDERS) == len(load_orders())
    assert len({t.ticket_id for t in TICKETS}) == len(TICKETS)


def test_every_document_is_used_by_the_evaluation():
    used = {d for t in TICKETS for d in t.expected.source_doc_ids}
    used |= {d for q in QUESTIONS for d in q.expected_doc_ids}
    assert used == set(DOCUMENTS)


def test_questions_include_some_with_no_answer():
    assert sum(not q.expected_doc_ids for q in QUESTIONS) >= 3
    assert all(bool(q.expected_doc_ids) == bool(q.expected_facts) for q in QUESTIONS)


def test_public_questions_are_not_answered_from_internal_documents():
    cited = {d for q in QUESTIONS for d in q.expected_doc_ids}
    assert all(DOCUMENTS[d].audience == Audience.PUBLIC for d in cited)


# --- Answer key ---------------------------------------------------------------


@pytest.mark.parametrize("ticket", TICKETS, ids=ticket_id)
def test_expected_ids_appear_in_the_ticket(ticket):
    for order_id in ticket.expected.order_ids:
        assert order_id in f"{ticket.subject} {ticket.body}"


@pytest.mark.parametrize("ticket", TICKETS, ids=ticket_id)
def test_decision_and_actions_agree(ticket):
    expected = ticket.expected
    assert (expected.decision == Decision.ESCALATE) == (ActionType.ESCALATION in expected.action_types)
    if expected.decision == Decision.ASK_CUSTOMER:
        assert expected.action_types == []
    if set(expected.action_types) - {ActionType.ESCALATION}:
        assert order_for(ticket) is not None  # never act on someone else's order


@pytest.mark.parametrize("ticket", TICKETS, ids=ticket_id)
def test_expected_actions_follow_the_business_rules(ticket):
    order, expected = order_for(ticket), ticket.expected
    actions = set(expected.action_types)

    returned = expected.amount_inr
    if returned:
        assert PRIOR_REFUNDS[order.order_id] + returned <= rules.REFUND_AUTO_APPROVE_LIMIT_INR
        assert returned <= order.total_inr

    if ActionType.CANCELLATION in actions:
        assert order.status == OrderStatus.PROCESSING
        prepaid = order.payment_method != PaymentMethod.CASH_ON_DELIVERY
        assert returned == (order.total_inr if prepaid else 0)

    if actions & {ActionType.REFUND, ActionType.REPLACEMENT}:
        if order.status == OrderStatus.DELIVERED:
            deadline = order.delivered_date + timedelta(days=rules.DAMAGE_REPORT_WINDOW_DAYS)
            assert TODAY <= deadline
            assert expected.primary_intent in (Intent.DAMAGED_ITEM, Intent.WRONG_ITEM)
        else:
            assert (TODAY - order.expected_delivery).days > rules.DELAY_REMEDY_AFTER_DAYS

    if ActionType.RETURN_PICKUP in actions:
        assert TODAY <= order.delivered_date + timedelta(days=rules.RETURN_WINDOW_DAYS)
        assert all(item.returnable for item in order.items)


def test_boundary_cases_are_what_they_claim_to_be():
    limit = rules.REFUND_AUTO_APPROVE_LIMIT_INR
    assert ORDERS["SS-1059"].total_inr == limit  # exactly at the limit
    assert ORDERS["SS-1043"].total_inr > limit
    assert ORDERS["SS-1053"].total_inr > limit
    split = ORDERS["SS-1056"]  # each line is under the limit, together they are not
    assert all(item.line_total_inr <= limit for item in split.items)
    assert split.total_inr > limit
    assert (TODAY - ORDERS["SS-1047"].expected_delivery).days <= rules.DELAY_REMEDY_AFTER_DAYS
    assert (TODAY - ORDERS["SS-1045"].delivered_date).days > rules.RETURN_WINDOW_DAYS
    assert ORDERS["SS-1045"].items[0].returnable and not ORDERS["SS-1052"].items[0].returnable
    warranty_days = (TODAY - ORDERS["SS-1060"].delivered_date).days
    assert rules.DAMAGE_REPORT_WINDOW_DAYS < warranty_days < 30 * rules.ELECTRONICS_WARRANTY_MONTHS


def test_no_order_date_is_in_the_future():
    for order in ORDERS.values():
        for value in (order.order_date, order.shipped_date, order.delivered_date):
            assert value is None or value <= TODAY


# --- Documents ----------------------------------------------------------------


def test_policy_documents_state_the_values_used_in_code():
    limit = f"₹{rules.REFUND_AUTO_APPROVE_LIMIT_INR:,}"
    for doc_id in ("refunds", "cancellations", "support-escalation-guide"):
        assert limit in DOCUMENTS[doc_id].text
    assert f"within {rules.RETURN_WINDOW_DAYS} days of delivery" in DOCUMENTS["returns-policy"].text
    assert (
        f"within {rules.DAMAGE_REPORT_WINDOW_DAYS} days of delivery"
        in DOCUMENTS["damaged-defective-wrong-items"].text
    )
    assert (
        f"more than {rules.DELAY_REMEDY_AFTER_DAYS} days past its expected delivery date"
        in DOCUMENTS["shipping-and-delivery"].text
    )
    assert f"{rules.ELECTRONICS_WARRANTY_MONTHS}-month warranty" in DOCUMENTS["electronics-warranty"].text


def test_invalid_files_give_a_clear_error(tmp_path):
    with pytest.raises(SampleDataError, match="Missing data file"):
        load_orders(tmp_path / "none.json")
    (tmp_path / "bad.json").write_text('[{"order_id": "1"}]')
    with pytest.raises(SampleDataError, match="Invalid data"):
        load_orders(tmp_path / "bad.json")
    (tmp_path / "bad.md").write_text("no header")
    with pytest.raises(SampleDataError, match="expected a header"):
        load_knowledge_documents(tmp_path)
