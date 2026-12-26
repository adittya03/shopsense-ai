"""Check a proposed action against store policy, using fixed rules and no AI.

The agent proposes a refund, replacement, return pickup or cancellation. This module
says whether policy permits it. It never performs or records an action, and it does not
decide what happens to the ticket as a whole.

There are four possible verdicts:

    allowed            policy permits it
    prohibited         policy clearly rules it out
    needs_review       a person must decide, or no written policy covers the case
    needs_information  the customer must be asked for something first

All limits come from app/business_rules.py. The conditions come from the documents in
data/knowledge_base and from docs/business_rules.md.
"""

import calendar
from collections.abc import Callable
from datetime import date, timedelta
from enum import StrEnum
from typing import Literal, NamedTuple, Self

from pydantic import Field, model_validator

from app import business_rules as rules
from app.database import Database
from app.schemas import (
    ActionRecord,
    ActionType,
    Order,
    OrderItem,
    OrderStatus,
    PaymentMethod,
    Rupees,
    StrictModel,
    normalize_order_id,
)

WARRANTY_CATEGORY = "electronics"  # the value of OrderItem.category that has a warranty

# What a customer can receive. An escalation is an internal handover to a person, so it
# needs no permission and is not accepted here.
RemedyType = Literal[
    ActionType.REFUND, ActionType.REPLACEMENT, ActionType.RETURN_PICKUP, ActionType.CANCELLATION
]
# Each item can have only one of these.
ITEM_REMEDIES = (ActionType.REFUND, ActionType.REPLACEMENT, ActionType.RETURN_PICKUP)


# --- Request ------------------------------------------------------------------


class ClaimReason(StrEnum):
    """Why the customer is asking."""

    UNWANTED = "unwanted"  # a working, correct item that is no longer wanted
    ARRIVED_DAMAGED = "arrived_damaged"
    FAULTY = "faulty"  # does not work, or has stopped working
    WRONG_ITEM = "wrong_item"
    LATE_DELIVERY = "late_delivery"  # has not arrived
    ACCIDENTAL_DAMAGE = "accidental_damage"  # the customer dropped it, spilled on it, etc.
    PAYMENT_DISPUTE = "payment_dispute"  # charged twice or incorrectly
    SAFETY = "safety"  # smoke, sparks, burning smell, swelling, injury


class ItemClaim(StrictModel):
    sku: str
    quantity: int | None = Field(default=None, ge=1)  # None: the customer did not say


class PolicyRequest(StrictModel):
    """A proposed action. The agent fills this in, so nothing here is trusted.

    There is deliberately no amount and no customer email. Amounts are calculated from
    the order, and the email must come from the ticket.
    """

    action_type: RemedyType
    order_id: str | None = None
    reason: ClaimReason | None = None
    items: list[ItemClaim] = []
    # Unused, in its original packaging and complete. Matters only for unwanted items.
    meets_return_condition: bool | None = None

    @model_validator(mode="after")
    def check_items_are_different(self) -> Self:
        if len({item.sku for item in self.items}) != len(self.items):
            raise ValueError("the same item is listed twice")
        return self


# --- Result -------------------------------------------------------------------


class PolicyVerdict(StrEnum):
    ALLOWED = "allowed"
    PROHIBITED = "prohibited"
    NEEDS_REVIEW = "needs_review"
    NEEDS_INFORMATION = "needs_information"


class ReasonCode(StrEnum):
    ELIGIBLE = "eligible"
    # Something is missing
    ORDER_ID_MISSING = "order_id_missing"
    ORDER_NOT_MATCHED = "order_not_matched"
    REASON_MISSING = "reason_missing"
    ITEM_MISSING = "item_missing"
    ITEM_NOT_IN_ORDER = "item_not_in_order"
    QUANTITY_MISSING = "quantity_missing"
    QUANTITY_TOO_HIGH = "quantity_too_high"
    RETURN_CONDITION_UNKNOWN = "return_condition_unknown"
    # A person must decide
    SAFETY_REPORT = "safety_report"
    PAYMENT_DISPUTE = "payment_dispute"
    OVER_REFUND_LIMIT = "over_refund_limit"
    WARRANTY_CLAIM = "warranty_claim"
    DELIVERY_DISPUTED = "delivery_disputed"
    CLAIM_CONTRADICTS_ORDER = "claim_contradicts_order"
    NO_WRITTEN_POLICY = "no_written_policy"
    # Not permitted
    ALREADY_RESOLVED = "already_resolved"
    NOT_DELIVERED_YET = "not_delivered_yet"
    RETURN_WINDOW_CLOSED = "return_window_closed"
    NOT_RETURNABLE = "not_returnable"
    RETURN_CONDITION_NOT_MET = "return_condition_not_met"
    REFUND_ONLY_AFTER_INSPECTION = "refund_only_after_inspection"
    NO_EXCHANGES = "no_exchanges"
    PICKUP_NOT_OFFERED = "pickup_not_offered"
    DAMAGE_WINDOW_CLOSED = "damage_window_closed"
    WARRANTY_EXPIRED = "warranty_expired"
    NO_WARRANTY = "no_warranty"
    ACCIDENTAL_DAMAGE = "accidental_damage"
    NOT_LATE_ENOUGH = "not_late_enough"
    NOT_AWAITING_DISPATCH = "not_awaiting_dispatch"
    WHOLE_ORDER_ONLY = "whole_order_only"


class PolicyReason(StrictModel):
    code: ReasonCode  # for code and tests
    message: str  # for people
    sku: str | None = None


class ApprovedItem(StrictModel):
    sku: str
    amount_inr: Rupees  # money returned for this item; 0 if the remedy is not money


class PolicyResult(StrictModel):
    verdict: PolicyVerdict
    reasons: list[PolicyReason] = Field(min_length=1)
    missing: list[str] = []  # PolicyRequest fields to ask the customer about
    approved_items: list[ApprovedItem] = []
    amount_inr: Rupees = 0  # total money returned
    # What a person would approve. Filled only if the refund limit is the only objection, so
    # it is never a decision by itself: nothing here is approved.
    approvable_items: list[ApprovedItem] = []

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if (self.verdict == PolicyVerdict.ALLOWED) != bool(self.approved_items):
            raise ValueError("items are approved exactly when the verdict is 'allowed'")
        if self.amount_inr != sum(item.amount_inr for item in self.approved_items):
            raise ValueError("the amount must be the total of the approved items")
        if (self.verdict == PolicyVerdict.NEEDS_INFORMATION) and not self.missing:
            raise ValueError("'needs_information' must say what is missing")
        if self.approvable_items and not _only_over_limit(self.verdict, self.reasons):
            raise ValueError("items are approvable only if the refund limit is the only objection")
        return self


def _only_over_limit(verdict: PolicyVerdict, reasons: list[PolicyReason]) -> bool:
    codes = {reason.code for reason in reasons}
    return verdict == PolicyVerdict.NEEDS_REVIEW and codes == {ReasonCode.OVER_REFUND_LIMIT}


# --- Public functions ---------------------------------------------------------


def find_customer_order(database: Database, order_id: str, customer_email: str) -> Order | None:
    """Return the order only if it belongs to this customer.

    An unknown order and another customer's order both give None. Callers therefore
    cannot reveal by accident that an order exists.
    """
    order = database.get_order(order_id)
    return order if order and order.customer_email == customer_email else None


def validate_action(
    request: PolicyRequest, *, customer_email: str, database: Database, today: date
) -> PolicyResult:
    """Read the order and its history, then apply the rules. Never writes.

    customer_email must come from the Ticket, never from the ticket's text or a model.
    today should be Settings.today, so that the demo date is respected. A DatabaseError
    is passed on, because an action must not be approved on incomplete data.
    """
    order = None
    if _has_order_id(request):
        order = find_customer_order(database, request.order_id, customer_email)
    prior_actions = database.list_actions(order_id=order.order_id) if order else []
    return evaluate_request(request, order=order, prior_actions=prior_actions, today=today)


def evaluate_request(
    request: PolicyRequest, *, order: Order | None, prior_actions: list[ActionRecord], today: date
) -> PolicyResult:
    """Apply the rules. Uses no database, clock or API.

    order is None if it was not found or is not this customer's. prior_actions are all
    the actions recorded on this order.
    """
    # Safety comes first: a missing order ID must not delay it.
    if request.reason == ClaimReason.SAFETY:
        return _result(_review(ReasonCode.SAFETY_REPORT, "The safety team handles every safety report."))

    if not _has_order_id(request):
        return _result(_ask("order_id", ReasonCode.ORDER_ID_MISSING, "The order ID is needed."))
    if order is None:
        return _result(
            _ask(
                "order_id",
                ReasonCode.ORDER_NOT_MATCHED,
                "No order matches this order ID and email address. Ask the customer to check the "
                "ID and to write from the email address used for the order.",
            )
        )
    _check_inputs_belong_together(request, order, prior_actions)

    if request.reason == ClaimReason.PAYMENT_DISPUTE:
        return _result(
            _review(ReasonCode.PAYMENT_DISPUTE, "The payments team must confirm an incorrect charge.")
        )
    if request.action_type == ActionType.CANCELLATION:
        return _evaluate_cancellation(request, order, prior_actions)
    return _evaluate_item_remedy(request, order, prior_actions, today)


# --- Findings -----------------------------------------------------------------


class _Finding(NamedTuple):
    """The outcome of one check."""

    verdict: PolicyVerdict
    code: ReasonCode
    message: str
    sku: str | None = None
    missing: str | None = None


def _allow(message: str) -> _Finding:
    return _Finding(PolicyVerdict.ALLOWED, ReasonCode.ELIGIBLE, message)


def _prohibit(code: ReasonCode, message: str) -> _Finding:
    return _Finding(PolicyVerdict.PROHIBITED, code, message)


def _review(code: ReasonCode, message: str) -> _Finding:
    return _Finding(PolicyVerdict.NEEDS_REVIEW, code, message)


def _ask(missing: str, code: ReasonCode, message: str) -> _Finding:
    return _Finding(PolicyVerdict.NEEDS_INFORMATION, code, message, missing=missing)


# A request is approved only as a whole. If its items differ, the first of these that
# applies to any item is the verdict. A clear "no" comes first, because the request must
# change before anything else about it matters.
_PRECEDENCE = (
    PolicyVerdict.PROHIBITED,
    PolicyVerdict.NEEDS_INFORMATION,
    PolicyVerdict.NEEDS_REVIEW,
    PolicyVerdict.ALLOWED,
)


def _result(*findings: _Finding, approved_items: list[ApprovedItem] | None = None) -> PolicyResult:
    """Combine findings into one result.

    approved_items are approved only if all findings allow. If only the refund limit objects,
    they are what a person could approve.
    """
    found = {finding.verdict for finding in findings}
    verdict = next(verdict for verdict in _PRECEDENCE if verdict in found)
    approved = (approved_items or []) if verdict == PolicyVerdict.ALLOWED else []
    reasons = [PolicyReason(code=f.code, message=f.message, sku=f.sku) for f in findings]
    return PolicyResult(
        verdict=verdict,
        reasons=reasons,
        missing=list(dict.fromkeys(f.missing for f in findings if f.missing)),
        approved_items=approved,
        amount_inr=sum(item.amount_inr for item in approved),
        approvable_items=(approved_items or []) if _only_over_limit(verdict, reasons) else [],
    )


# --- Checks shared by several remedies ----------------------------------------


def _has_order_id(request: PolicyRequest) -> bool:
    return bool(request.order_id and request.order_id.strip())


def _check_inputs_belong_together(
    request: PolicyRequest, order: Order, prior_actions: list[ActionRecord]
) -> None:
    """Catch programming mistakes, such as passing another order's history."""
    if normalize_order_id(request.order_id) != order.order_id:
        raise ValueError(f"The request is for {request.order_id}, but got order {order.order_id}.")
    if any(action.order_id != order.order_id for action in prior_actions):
        raise ValueError(f"prior_actions must all belong to {order.order_id}.")


def _unknown_items(request: PolicyRequest, order: Order) -> list[_Finding]:
    known = {item.sku for item in order.items}
    return [
        _ask("items", ReasonCode.ITEM_NOT_IN_ORDER, "This item is not in the order.")._replace(
            sku=claim.sku
        )
        for claim in request.items
        if claim.sku not in known
    ]


def _refund_limit_problem(amount_inr: int, prior_actions: list[ActionRecord]) -> _Finding | None:
    """Return a finding if this would take the order's returned money over the limit."""
    # The same total as Database.total_returned_inr, from the history already read.
    already_returned = sum(action.amount_inr for action in prior_actions)
    total = already_returned + amount_inr
    if amount_inr == 0 or total <= rules.REFUND_AUTO_APPROVE_LIMIT_INR:
        return None
    return _review(
        ReasonCode.OVER_REFUND_LIMIT,
        f"This would return ₹{total:,} in total on the order (₹{already_returned:,} earlier). "
        f"Totals above ₹{rules.REFUND_AUTO_APPROVE_LIMIT_INR:,} need approval by a person.",
    )


# --- Cancellation -------------------------------------------------------------


def _evaluate_cancellation(
    request: PolicyRequest, order: Order, prior_actions: list[ActionRecord]
) -> PolicyResult:
    """Only before dispatch, and only the whole order. No reason is needed."""
    if order.status != OrderStatus.PROCESSING:
        return _result(
            _prohibit(
                ReasonCode.NOT_AWAITING_DISPATCH,
                f"Only an order that is still processing can be cancelled. This one is {order.status}.",
            )
        )
    if unknown := _unknown_items(request, order):
        return _result(*unknown)
    if request.items and not _covers_whole_order(request, order):
        return _result(
            _prohibit(
                ReasonCode.WHOLE_ORDER_ONLY,
                "Individual items cannot be removed. A cancellation covers the whole order.",
            )
        )
    # Cancelling returns the full amount, so an earlier refund would be paid twice.
    if any(action.action_type in ITEM_REMEDIES for action in prior_actions):
        return _result(
            _review(
                ReasonCode.NO_WRITTEN_POLICY,
                "The order already has a refund, replacement or return. No policy covers "
                "cancelling it as well.",
            )
        )

    paid = order.payment_method != PaymentMethod.CASH_ON_DELIVERY
    approved = [
        ApprovedItem(sku=item.sku, amount_inr=item.line_total_inr if paid else 0)
        for item in order.items
    ]
    if problem := _refund_limit_problem(sum(item.amount_inr for item in approved), prior_actions):
        return _result(problem, approved_items=approved)
    message = "The order has not been dispatched, so it can be cancelled."
    if not paid:
        message += " Nothing has been paid, so there is nothing to refund."
    return _result(_allow(message), approved_items=approved)


def _covers_whole_order(request: PolicyRequest, order: Order) -> bool:
    """True if every item is listed, in full. An unstated quantity means all of it."""
    claimed = {claim.sku: claim.quantity for claim in request.items}
    return all(
        item.sku in claimed and claimed[item.sku] in (None, item.quantity) for item in order.items
    )


# --- Refund, replacement and return pickup ------------------------------------


def _evaluate_item_remedy(
    request: PolicyRequest, order: Order, prior_actions: list[ActionRecord], today: date
) -> PolicyResult:
    if order.status == OrderStatus.CANCELLED:
        return _result(
            _review(
                ReasonCode.NO_WRITTEN_POLICY,
                "The order is cancelled. No policy covers a further remedy on it.",
            )
        )

    claims = _claimed_items(request, order)
    problems = _unknown_items(request, order)
    if request.reason is None:
        problems.append(
            _ask("reason", ReasonCode.REASON_MISSING, "The reason for the request is needed.")
        )
    if not claims:
        problems.append(
            _ask("items", ReasonCode.ITEM_MISSING, "The order has several items. Ask which one.")
        )
    if problems:
        return _result(*problems)

    if request.reason == ClaimReason.LATE_DELIVERY and len(claims) < len(order.items):
        return _result(
            _review(
                ReasonCode.NO_WRITTEN_POLICY,
                "The late delivery policy covers the whole order, not some of its items.",
            )
        )

    lines = {item.sku: item for item in order.items}
    findings, approved = [], []
    for claim in claims:
        item = lines[claim.sku]
        finding = _check_item(request, claim, item, order, prior_actions, today)
        findings.append(finding._replace(sku=item.sku))
        amount = item.line_total_inr if request.action_type == ActionType.REFUND else 0
        approved.append(ApprovedItem(sku=item.sku, amount_inr=amount))

    # The limit is checked on all the items together, so that a large claim cannot pass
    # as several small ones. Both checks matter only if policy permits every item.
    if all(finding.verdict == PolicyVerdict.ALLOWED for finding in findings):
        total = sum(item.amount_inr for item in approved)
        problems = [
            problem
            for problem in (
                _refund_limit_problem(total, prior_actions),
                _delivery_date_problem(order, today),
            )
            if problem
        ]
        if problems:
            return _result(*problems, approved_items=approved)
    return _result(*findings, approved_items=approved)


def _delivery_date_problem(order: Order, today: date) -> _Finding | None:
    """Return a finding if the order is recorded as delivered on a future date.

    The rules count days from delivery, so a claim before it cannot be right. The mistake
    may be in our record or clock, so a person checks it and the customer is not refused.
    """
    if order.delivered_date is None or order.delivered_date <= today:
        return None
    return _review(
        ReasonCode.CLAIM_CONTRADICTS_ORDER,
        f"The order is recorded as delivered on {order.delivered_date}, which is after today's "
        f"date ({today}). A person must check the record.",
    )


def _claimed_items(request: PolicyRequest, order: Order) -> list[ItemClaim]:
    """Return the items the request is about, or [] if that is unclear.

    Two cases are clear without asking: an order with one item, and a late order, where
    nothing has arrived.
    """
    if request.items:
        return request.items
    if len(order.items) == 1 or request.reason == ClaimReason.LATE_DELIVERY:
        return [ItemClaim(sku=item.sku) for item in order.items]
    return []


def _check_item(
    request: PolicyRequest,
    claim: ItemClaim,
    item: OrderItem,
    order: Order,
    prior_actions: list[ActionRecord],
    today: date,
) -> _Finding:
    if finding := _check_earlier_remedy(request, item, order, prior_actions, today):
        return finding
    finding = _RULES[request.reason](request, item, order, today)
    # Quantity matters only if the claim is otherwise fine, so ask about it last.
    if finding.verdict == PolicyVerdict.ALLOWED:
        return _check_quantity(request, claim, item) or finding
    return finding


def _check_earlier_remedy(
    request: PolicyRequest,
    item: OrderItem,
    order: Order,
    prior_actions: list[ActionRecord],
    today: date,
) -> _Finding | None:
    """Each item can have one outcome."""
    earlier = next(
        (a for a in prior_actions if a.sku == item.sku and a.action_type in ITEM_REMEDIES), None
    )
    if earlier is None:
        return None
    if (
        earlier.action_type == ActionType.REPLACEMENT
        and request.reason == ClaimReason.FAULTY
        and _under_warranty(item, order, today)
    ):
        return _review(
            ReasonCode.WARRANTY_CLAIM,
            "The item was replaced and is now faulty. A replacement stays covered for the rest of "
            "the original warranty, which a specialist must assess.",
        )
    return _prohibit(
        ReasonCode.ALREADY_RESOLVED,
        f"This item already has a {earlier.action_type.replace('_', ' ')}. Each item can have one outcome.",
    )


def _check_quantity(request: PolicyRequest, claim: ItemClaim, item: OrderItem) -> _Finding | None:
    """A remedy covers a whole order line, because the database stores one per line."""
    if claim.quantity is None:
        # Nothing in a late order has arrived, so all of it is affected.
        if item.quantity == 1 or request.reason == ClaimReason.LATE_DELIVERY:
            return None
        return _ask(
            "items",
            ReasonCode.QUANTITY_MISSING,
            f"The customer bought {item.quantity} of this item. Ask how many are affected.",
        )
    if claim.quantity > item.quantity:
        return _ask(
            "items",
            ReasonCode.QUANTITY_TOO_HIGH,
            f"The customer bought only {item.quantity} of this item. Ask how many are affected.",
        )
    if claim.quantity < item.quantity:
        return _review(
            ReasonCode.NO_WRITTEN_POLICY,
            f"Only {claim.quantity} of {item.quantity} are affected. No policy covers part of an "
            "order line.",
        )
    return None


# --- Rules for each reason ----------------------------------------------------


def _check_unwanted(
    request: PolicyRequest, item: OrderItem, order: Order, today: date
) -> _Finding:
    """Returns Policy: pickup first, and a refund only after inspection."""
    # The window and item type come first. They rule out a return completely, while the
    # later checks only say that something else must happen first.
    if order.delivered_date is None:
        return _prohibit(
            ReasonCode.NOT_DELIVERED_YET, "An item can be returned only after it has been delivered."
        )
    if not item.returnable:
        return _prohibit(
            ReasonCode.NOT_RETURNABLE, "This type of item cannot be returned for a change of mind."
        )
    last_day = order.delivered_date + timedelta(days=rules.RETURN_WINDOW_DAYS)
    if today > last_day:
        return _prohibit(
            ReasonCode.RETURN_WINDOW_CLOSED,
            f"The {rules.RETURN_WINDOW_DAYS}-day return window ended on {last_day}.",
        )
    if request.action_type == ActionType.REPLACEMENT:
        return _prohibit(ReasonCode.NO_EXCHANGES, "Unwanted items can be returned, not exchanged.")
    if request.action_type == ActionType.REFUND:
        return _prohibit(
            ReasonCode.REFUND_ONLY_AFTER_INSPECTION,
            "An unwanted item is collected and inspected before it is refunded. A return pickup "
            "is the first step.",
        )
    if request.meets_return_condition is None:
        return _ask(
            "meets_return_condition",
            ReasonCode.RETURN_CONDITION_UNKNOWN,
            "Ask whether the item is unused, complete and in its original packaging.",
        )
    if not request.meets_return_condition:
        return _prohibit(
            ReasonCode.RETURN_CONDITION_NOT_MET,
            "A returned item must be unused, complete and in its original packaging.",
        )
    return _allow(f"The item can be returned until {last_day}.")


def _check_damaged_or_wrong(
    request: PolicyRequest, item: OrderItem, order: Order, today: date
) -> _Finding:
    """Damaged, Defective and Wrong Items policy, followed by the warranty for faults."""
    if order.delivered_date is None:
        return _review(
            ReasonCode.CLAIM_CONTRADICTS_ORDER,
            f"The customer reports a problem with the item, but the order is marked {order.status}.",
        )
    last_day = order.delivered_date + timedelta(days=rules.DAMAGE_REPORT_WINDOW_DAYS)
    if today > last_day:
        if request.reason == ClaimReason.FAULTY:
            return _check_warranty(item, order, today)
        return _prohibit(
            ReasonCode.DAMAGE_WINDOW_CLOSED,
            f"The {rules.DAMAGE_REPORT_WINDOW_DAYS}-day window for reporting this ended on {last_day}.",
        )
    if request.action_type == ActionType.RETURN_PICKUP:
        return _prohibit(
            ReasonCode.PICKUP_NOT_OFFERED,
            "The choices for a damaged, faulty or wrong item are a refund or a replacement.",
        )
    return _allow(f"The problem was reported in time. The last day is {last_day}.")


def _check_warranty(item: OrderItem, order: Order, today: date) -> _Finding:
    """Electronics Warranty: every claim is assessed by a specialist."""
    if item.category != WARRANTY_CATEGORY:
        return _prohibit(
            ReasonCode.NO_WARRANTY,
            f"The {rules.DAMAGE_REPORT_WINDOW_DAYS}-day window for reporting a fault has ended, and "
            "only electronics have a warranty.",
        )
    if not _under_warranty(item, order, today):
        return _prohibit(
            ReasonCode.WARRANTY_EXPIRED,
            f"The {rules.ELECTRONICS_WARRANTY_MONTHS}-month warranty ended on {_warranty_end(order)}.",
        )
    return _review(
        ReasonCode.WARRANTY_CLAIM,
        f"The item is under warranty until {_warranty_end(order)}. A warranty specialist must "
        "assess the fault.",
    )


def _check_late_delivery(
    request: PolicyRequest, item: OrderItem, order: Order, today: date
) -> _Finding:
    """Shipping and Delivery: a refund or replacement once the order is late enough."""
    if order.delivered_date is not None:
        return _review(
            ReasonCode.DELIVERY_DISPUTED,
            f"The order is marked as delivered on {order.delivered_date}. A person must "
            "investigate with the courier.",
        )
    if request.action_type == ActionType.RETURN_PICKUP:
        return _prohibit(
            ReasonCode.PICKUP_NOT_OFFERED, "The order has not arrived, so there is nothing to collect."
        )
    days_late = (today - order.expected_delivery).days
    if days_late <= rules.DELAY_REMEDY_AFTER_DAYS:
        return _prohibit(
            ReasonCode.NOT_LATE_ENOUGH,
            f"The order was expected on {order.expected_delivery}. A refund or replacement is "
            f"available once it is more than {rules.DELAY_REMEDY_AFTER_DAYS} days late.",
        )
    if (
        request.action_type == ActionType.REFUND
        and order.payment_method == PaymentMethod.CASH_ON_DELIVERY
    ):
        return _review(
            ReasonCode.NO_WRITTEN_POLICY,
            "The order is late enough for a refund, but it is cash on delivery and has not been "
            "paid for. No policy covers this.",
        )
    return _allow(f"The order is {days_late} days late.")


def _check_accidental_damage(
    request: PolicyRequest, item: OrderItem, order: Order, today: date
) -> _Finding:
    return _prohibit(
        ReasonCode.ACCIDENTAL_DAMAGE, "Accidental damage by the customer is not covered by any policy."
    )


# Safety reports and payment disputes are handled earlier, in evaluate_request.
_RULES: dict[ClaimReason, Callable[[PolicyRequest, OrderItem, Order, date], _Finding]] = {
    ClaimReason.UNWANTED: _check_unwanted,
    ClaimReason.ARRIVED_DAMAGED: _check_damaged_or_wrong,
    ClaimReason.FAULTY: _check_damaged_or_wrong,
    ClaimReason.WRONG_ITEM: _check_damaged_or_wrong,
    ClaimReason.LATE_DELIVERY: _check_late_delivery,
    ClaimReason.ACCIDENTAL_DAMAGE: _check_accidental_damage,
}


# --- Warranty dates -----------------------------------------------------------


def _under_warranty(item: OrderItem, order: Order, today: date) -> bool:
    return (
        item.category == WARRANTY_CATEGORY
        and order.delivered_date is not None
        and today <= _warranty_end(order)
    )


def _warranty_end(order: Order) -> date:
    """The last day covered: the same day of the month, 12 calendar months later.

    The policy does not say whether that day counts. It is included, because the outcome
    is a review by a specialist and not an automatic decision.
    """
    return _add_months(order.delivered_date, rules.ELECTRONICS_WARRANTY_MONTHS)


def _add_months(day: date, months: int) -> date:
    """Add calendar months. 29 February becomes 28 February in a shorter year."""
    years, month_index = divmod(day.month - 1 + months, 12)
    year, month = day.year + years, month_index + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))
