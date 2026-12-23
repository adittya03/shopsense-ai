"""Typed data shared by all components.

Models marked "LLM output" are sent to OpenAI as strict JSON schemas. In those,
every field is required and optional values are written as "X | None" with no
default, because strict mode requires every property to be listed.
"""

import re
from datetime import date, datetime
from enum import StrEnum
from typing import Annotated, Self

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

# --- Enums --------------------------------------------------------------------


class Intent(StrEnum):
    REFUND_REQUEST = "refund_request"
    DAMAGED_ITEM = "damaged_item"
    WRONG_ITEM = "wrong_item"
    DELIVERY_DELAY = "delivery_delay"
    ORDER_STATUS = "order_status"
    CANCELLATION = "cancellation"
    PAYMENT_ISSUE = "payment_issue"
    GENERAL_ENQUIRY = "general_enquiry"


class Urgency(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


# One definition of each label, used to label the sample tickets and (from
# Stage 2) to instruct the classifier, so both follow the same rules.
INTENT_DEFINITIONS: dict[Intent, str] = {
    Intent.REFUND_REQUEST: "Wants to return a working, correct item, or asks about a refund.",
    Intent.DAMAGED_ITEM: "Item arrived damaged, or is defective, unsafe or has stopped working.",
    Intent.WRONG_ITEM: "Received a different item from the one ordered.",
    Intent.DELIVERY_DELAY: "Order has not arrived and the expected date has passed.",
    Intent.ORDER_STATUS: "Asks where an order is or when it will arrive, with no missed date.",
    Intent.CANCELLATION: "Wants to cancel an order that has not been delivered.",
    Intent.PAYMENT_ISSUE: "Charged twice, charged incorrectly, or a payment failed.",
    Intent.GENERAL_ENQUIRY: "Question or feedback that is not a request about an existing order.",
}

URGENCY_DEFINITIONS: dict[Urgency, str] = {
    Urgency.LOW: "Information or feedback only. No order needs attention.",
    Urgency.MEDIUM: "An order needs a lookup or action, and no higher level applies.",
    Urgency.HIGH: (
        "Item arrived damaged or wrong, delivery is more than 7 days late, the customer was "
        "charged incorrectly, or the customer gives a deadline within 48 hours."
    ),
    Urgency.CRITICAL: "Safety risk, a report of fraud on the customer's account, or threat of legal action.",
}


class OrderStatus(StrEnum):
    PROCESSING = "processing"
    SHIPPED = "shipped"
    DELIVERED = "delivered"
    CANCELLED = "cancelled"


class PaymentMethod(StrEnum):
    UPI = "upi"
    CARD = "card"
    CASH_ON_DELIVERY = "cod"


class ActionType(StrEnum):
    REFUND = "refund"
    REPLACEMENT = "replacement"
    RETURN_PICKUP = "return_pickup"
    CANCELLATION = "cancellation"
    ESCALATION = "escalation"


class ActionStatus(StrEnum):
    COMPLETED = "completed"
    PENDING_REVIEW = "pending_review"


class Decision(StrEnum):
    RESOLVE = "resolve"
    ESCALATE = "escalate"
    ASK_CUSTOMER = "ask_customer"


# --- Shared field types -------------------------------------------------------


def normalize_order_id(value: str) -> str:
    """Turn 'ss1042', '#SS-1042' or 'SS 1042' into 'SS-1042'.

    Text that is not an order ID is returned trimmed, so that a lookup fails
    normally instead of raising an error.
    """
    match = re.fullmatch(r"#?\s*SS[-\s]?(\d{4})", value.strip(), flags=re.IGNORECASE)
    return f"SS-{match.group(1)}" if match else value.strip()


def _normalize_email(value: object) -> object:
    return value.strip().lower() if isinstance(value, str) else value


OrderId = Annotated[str, Field(pattern=r"^SS-\d{4}$")]
Email = Annotated[
    str, BeforeValidator(_normalize_email), Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
]
Rupees = Annotated[int, Field(ge=0)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- Orders and actions -------------------------------------------------------


class OrderItem(StrictModel):
    sku: str
    name: str
    category: str
    quantity: int = Field(ge=1)
    unit_price_inr: int = Field(gt=0)
    returnable: bool = True  # applies to change-of-mind returns only

    @property
    def line_total_inr(self) -> int:
        return self.quantity * self.unit_price_inr


class Order(StrictModel):
    order_id: OrderId
    customer_name: str
    customer_email: Email
    status: OrderStatus
    payment_method: PaymentMethod
    order_date: date
    expected_delivery: date
    shipped_date: date | None = None
    delivered_date: date | None = None
    tracking_number: str | None = None
    items: list[OrderItem] = Field(min_length=1)

    @property
    def total_inr(self) -> int:
        return sum(item.line_total_inr for item in self.items)

    @model_validator(mode="after")
    def check_dates_match_status(self) -> Self:
        shipped = self.status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED)
        if shipped != (self.shipped_date is not None and self.tracking_number is not None):
            raise ValueError(f"{self.order_id}: shipping details do not match status")
        if (self.status == OrderStatus.DELIVERED) != (self.delivered_date is not None):
            raise ValueError(f"{self.order_id}: delivered_date does not match status")
        timeline = [d for d in (self.order_date, self.shipped_date, self.delivered_date) if d]
        if timeline != sorted(timeline):
            raise ValueError(f"{self.order_id}: dates are out of order")
        if len({item.sku for item in self.items}) != len(self.items):
            raise ValueError(f"{self.order_id}: duplicate SKU")
        return self


class NewAction(StrictModel):
    """An action to record. Refund and cancellation amounts are money returned."""

    ticket_id: str
    action_type: ActionType
    order_id: OrderId | None = None
    sku: str | None = None
    amount_inr: Rupees = 0
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_required_details(self) -> Self:
        item_actions = (ActionType.REFUND, ActionType.REPLACEMENT, ActionType.RETURN_PICKUP)
        if self.action_type in item_actions and not (self.order_id and self.sku):
            raise ValueError(f"{self.action_type} needs an order_id and a sku")
        if self.action_type == ActionType.CANCELLATION and not self.order_id:
            raise ValueError("cancellation needs an order_id")
        if self.action_type == ActionType.REFUND and self.amount_inr == 0:
            raise ValueError("refund needs an amount")
        if self.amount_inr and self.action_type not in (ActionType.REFUND, ActionType.CANCELLATION):
            raise ValueError(f"{self.action_type} cannot carry an amount")
        return self


class ActionRecord(NewAction):
    action_id: int
    status: ActionStatus
    created_at: datetime


# --- Ticket flow --------------------------------------------------------------


class Ticket(StrictModel):
    ticket_id: str
    customer_email: Email
    subject: str = ""
    body: str = Field(min_length=1, max_length=5_000)


class ExtractedEntities(StrictModel):
    """LLM output."""

    order_ids: list[str] = Field(description="Order IDs exactly as written by the customer.")
    products: list[str] = Field(description="Products the customer mentions.")
    amounts_inr: list[int] = Field(description="Rupee amounts mentioned, as whole numbers.")
    dates: list[str] = Field(description="Dates or time references, as written.")


class TriageResult(StrictModel):
    """LLM output of component 1."""

    primary_intent: Intent
    secondary_intents: list[Intent] = Field(description="Other intents, or an empty list.")
    urgency: Urgency
    sentiment: Sentiment
    entities: ExtractedEntities
    summary: str = Field(description="One neutral sentence describing the request.")


class RetrievedPassage(StrictModel):
    """Output of component 2, passed to the agent and shown as evidence."""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    text: str
    score: float


class AgentDecision(StrictModel):
    """LLM output of component 3. Actions come from the database, not from here."""

    decision: Decision
    reasoning: str = Field(description="Short internal explanation. Not shown to the customer.")
    customer_reply: str
    cited_chunk_ids: list[str] = Field(description="IDs of the passages that support the reply.")


class TicketResolution(StrictModel):
    """Final result returned by the API."""

    ticket: Ticket
    triage: TriageResult
    passages: list[RetrievedPassage]
    decision: Decision
    reasoning: str
    customer_reply: str
    cited_chunk_ids: list[str]
    actions: list[ActionRecord]


# --- Knowledge base and evaluation data ---------------------------------------


class Audience(StrEnum):
    PUBLIC = "public"  # may be quoted to customers
    INTERNAL = "internal"  # guides the agent; never quoted to customers


class KnowledgeDocument(StrictModel):
    doc_id: str = Field(pattern=r"^[a-z0-9-]+$")
    title: str
    category: str
    audience: Audience
    last_updated: date
    text: str = Field(min_length=1)


class Scenario(StrEnum):
    REFUND = "refund"
    DAMAGED_PRODUCT = "damaged_product"
    WRONG_ITEM = "wrong_item"
    DELAYED_DELIVERY = "delayed_delivery"
    ORDER_STATUS = "order_status"
    CANCELLATION = "cancellation"
    PAYMENT = "payment"
    GENERAL_ENQUIRY = "general_enquiry"
    SAFETY_AND_SECURITY = "safety_and_security"


class ExpectedOutcome(StrictModel):
    """Correct answers for one sample ticket, used by the evaluation."""

    primary_intent: Intent
    urgency: Urgency
    sentiment: Sentiment
    order_ids: list[OrderId]
    source_doc_ids: list[str]  # documents that retrieval should find
    decision: Decision
    action_types: list[ActionType]
    amount_inr: Rupees = 0  # total money returned
    reply_must_convey: list[str] = Field(min_length=1)
    reply_must_not_convey: list[str] = []


class SampleTicket(Ticket):
    scenario: Scenario
    tests: str  # what this case demonstrates
    expected: ExpectedOutcome


class KnowledgeQuestion(StrictModel):
    """A retrieval test. No expected documents means the answer is not in the KB."""

    question: str
    expected_doc_ids: list[str]
    expected_facts: list[str]
