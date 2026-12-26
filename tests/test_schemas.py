import pytest
from openai import pydantic_function_tool
from pydantic import ValidationError

from app.schemas import (
    INTENT_DEFINITIONS,
    URGENCY_DEFINITIONS,
    ActionType,
    AgentDecision,
    Intent,
    NewAction,
    Order,
    ProposalDecision,
    ReviewClosing,
    Ticket,
    TriageResult,
    Urgency,
    normalize_order_id,
)

ITEM = {"sku": "A", "name": "Lamp", "category": "home", "quantity": 2, "unit_price_inr": 100}
ORDER = {
    "order_id": "SS-1000", "customer_name": "A", "customer_email": "a@example.com",
    "status": "processing", "payment_method": "upi",
    "order_date": "2026-12-01", "expected_delivery": "2026-12-05", "items": [ITEM],
}


@pytest.mark.parametrize("text", ["SS-1042", "ss-1042", "#SS-1042", "SS1042", " ss 1042 "])
def test_order_id_formats_are_normalized(text):
    assert normalize_order_id(text) == "SS-1042"


@pytest.mark.parametrize("text", ["1042", "SS-10423", "hello", ""])
def test_other_text_is_not_turned_into_an_order_id(text):
    assert normalize_order_id(text) == text


def test_order_total_includes_quantity():
    assert Order(**ORDER).total_inr == 200


@pytest.mark.parametrize(
    "change",
    [
        {"status": "delivered"},  # no dates
        {"delivered_date": "2026-12-04"},  # delivered date on an undelivered order
        {"status": "shipped", "shipped_date": "2026-11-30", "tracking_number": "T"},  # before ordering
        {"items": []},
        {"items": [ITEM, ITEM]},
    ],
)
def test_inconsistent_orders_are_rejected(change):
    with pytest.raises(ValidationError):
        Order(**{**ORDER, **change})


@pytest.mark.parametrize(
    "action",
    [
        {"action_type": "refund", "order_id": "SS-1042", "amount_inr": 100},  # no item
        {"action_type": "refund", "order_id": "SS-1042", "sku": "A"},  # no amount
        {"action_type": "refund", "order_id": "SS-1042", "sku": "A", "amount_inr": -1},
        {"action_type": "replacement", "order_id": "SS-1042", "sku": "A", "amount_inr": 100},
        {"action_type": "cancellation"},
    ],
)
def test_incomplete_actions_are_rejected(action):
    with pytest.raises(ValidationError):
        NewAction(ticket_id="T-1", reason="test", **action)


def test_escalation_does_not_need_an_order():
    action = NewAction(ticket_id="T-1", reason="test", action_type=ActionType.ESCALATION)
    assert action.order_id is None


def test_ticket_email_is_normalized_and_body_is_required():
    assert Ticket(ticket_id="T", customer_email=" A@Example.com ", body="Hi").customer_email == "a@example.com"
    with pytest.raises(ValidationError):
        Ticket(ticket_id="T", customer_email="a@example.com", body="")


def test_every_intent_and_urgency_level_is_defined():
    assert set(INTENT_DEFINITIONS) == set(Intent)
    assert set(URGENCY_DEFINITIONS) == set(Urgency)


@pytest.mark.parametrize("model", [TriageResult, AgentDecision])
def test_llm_output_models_meet_strict_schema_rules(model):
    """Strict mode needs every property listed as required and no extra ones."""
    schema = pydantic_function_tool(model)["function"]["parameters"]
    assert schema["required"] == list(model.model_fields)

    objects = [schema, *(d for d in schema.get("$defs", {}).values() if d.get("type") == "object")]
    for item in objects:
        assert item["additionalProperties"] is False
        assert set(item["required"]) == set(item["properties"])
    # Defaults would let the original model skip a field without anyone noticing.
    assert all(field.is_required() for field in model.model_fields.values())


# --- Decisions about a review -------------------------------------------------

REFUND = {"ticket_id": "T-1", "action_type": "refund", "order_id": "SS-1000", "sku": "A", "amount_inr": 200, "reason": "x"}
REJECTED = {"position": 1, "decision": "rejected", "reason": "No photo"}
APPROVED = {"position": 1, "decision": "approved", "reason": "Photo is clear", "actions": [REFUND]}
AGAIN = {"reconsiders_review_id": 2, "reconsideration_reason": "A photo arrived"}
CLOSING = {"review_id": 3, "reviewer_name": " Asha ", "fingerprint": "0" * 64, "decisions": [REJECTED]}


def test_valid_decisions_are_accepted():
    manual = {"position": 1, "decision": "handled_manually", "outcome": "referred", "reason": "फ़ोन किया"}
    for decision in (REJECTED, APPROVED, APPROVED | AGAIN, manual):
        assert ProposalDecision(**decision)
    assert ReviewClosing(**CLOSING).reviewer_name == "Asha"
    assert ReviewClosing(**CLOSING | {"decisions": [], "outcome": "no_remedy", "reason": "Nothing found"})


@pytest.mark.parametrize("decision", [
    REJECTED | {"decision": "pending"},
    REJECTED | {"position": 0},
    REJECTED | {"outcome": "referred"},
    REJECTED | {"actions": [REFUND]},
    REJECTED | AGAIN,
    REJECTED | {"decision": "handled_manually"},
    REJECTED | {"decision": "handled_manually", "outcome": "referred", "actions": [REFUND]},
    APPROVED | {"actions": []},
    APPROVED | {"actions": [{"ticket_id": "T-1", "action_type": "escalation", "reason": "x"}]},
    APPROVED | {"reconsiders_review_id": 2},
    APPROVED | {"reconsideration_reason": "A photo arrived"},
    APPROVED | {"approved_amount_inr": 200},
], ids=str)  # fmt: skip
def test_contradictory_decision_is_refused(decision):
    with pytest.raises(ValidationError):
        ProposalDecision(**decision)


@pytest.mark.parametrize("text", ["", "  ", "\n\t", "...", "-", "\u200b", "\u2060 \u00ad", "x" * 1_001, None])
def test_reason_must_say_something(text):
    for changes in ({"reason": text}, AGAIN | {"reconsideration_reason": text}):
        with pytest.raises(ValidationError):
            ProposalDecision(**APPROVED | changes)
    with pytest.raises(ValidationError):
        ReviewClosing(**CLOSING | {"reviewer_name": text})


@pytest.mark.parametrize("changes", [
    {"decisions": []},
    {"decisions": [REJECTED, REJECTED]},
    {"decisions": [REJECTED, APPROVED]},  # both about proposal 1
    {"outcome": "referred", "reason": "x"},
    {"reason": "x"},
    {"decisions": [], "outcome": "referred"},
    {"decisions": [], "reason": "x"},
    {"fingerprint": ""}, {"fingerprint": "0" * 63}, {"fingerprint": "G" * 64}, {"fingerprint": "0" * 64 + "\n"},
    {"reviewer_name": "x" * 101},
], ids=str)  # fmt: skip
def test_contradictory_closing_is_refused(changes):
    with pytest.raises(ValidationError):
        ReviewClosing(**CLOSING | changes)
