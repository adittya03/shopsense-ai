"""Tests for the policy rules. Offline: no API calls, and only temporary databases."""

from datetime import UTC, date, datetime, timedelta
from itertools import product

import pytest
from pydantic import ValidationError

from app import business_rules as rules
from app.agent import policy_rules
from app.agent.policy_rules import (
    ApprovedItem,
    ClaimReason,
    ItemClaim,
    PolicyReason,
    PolicyRequest,
    PolicyResult,
    PolicyVerdict,
    ReasonCode,
    evaluate_request,
    find_customer_order,
    validate_action,
)
from app.database import Database, DatabaseError
from app.sample_data import load_orders, load_sample_tickets
from app.schemas import (
    ActionRecord,
    ActionStatus,
    ActionType,
    NewAction,
    Order,
    OrderItem,
    OrderStatus,
    PaymentMethod,
)

REFUND, REPLACEMENT = ActionType.REFUND, ActionType.REPLACEMENT
PICKUP, CANCELLATION = ActionType.RETURN_PICKUP, ActionType.CANCELLATION
ALLOWED, PROHIBITED = PolicyVerdict.ALLOWED, PolicyVerdict.PROHIBITED
REVIEW, ASK = PolicyVerdict.NEEDS_REVIEW, PolicyVerdict.NEEDS_INFORMATION

TODAY = date(2026, 12, 23)
ORDER_ID = "SS-2000"
EMAIL = "buyer@example.com"
LIMIT = rules.REFUND_AUTO_APPROVE_LIMIT_INR
DAMAGE_REASONS = [ClaimReason.ARRIVED_DAMAGED, ClaimReason.FAULTY, ClaimReason.WRONG_ITEM]


# --- Helpers ------------------------------------------------------------------


def make_item(sku="LAMP", price=1_000, quantity=1, category="home", returnable=True):
    return OrderItem(
        sku=sku, name=sku, category=category, quantity=quantity, unit_price_inr=price, returnable=returnable
    )


def make_order(*items, status=OrderStatus.DELIVERED, delivered=None, days_ago=1, days_late=0, paid_by="upi"):
    """A valid order. days_ago counts from delivery, days_late from the expected date."""
    delivered = delivered or TODAY - timedelta(days=days_ago)
    is_delivered = status == OrderStatus.DELIVERED
    is_shipped = status in (OrderStatus.SHIPPED, OrderStatus.DELIVERED)
    ordered = (delivered if is_delivered else TODAY) - timedelta(days=60)
    return Order(
        order_id=ORDER_ID,
        customer_name="Buyer",
        customer_email=EMAIL,
        status=status,
        payment_method=paid_by,
        order_date=ordered,
        expected_delivery=delivered if is_delivered else TODAY - timedelta(days=days_late),
        shipped_date=ordered + timedelta(days=1) if is_shipped else None,
        delivered_date=delivered if is_delivered else None,
        tracking_number="TRACK" if is_shipped else None,
        items=list(items) or [make_item()],
    )


def past(action_type, sku="LAMP", amount=0, order_id=ORDER_ID):
    """An action already recorded on the order."""
    escalation = action_type == ActionType.ESCALATION
    return ActionRecord(
        action_id=1,
        ticket_id="T-OLD",
        action_type=action_type,
        order_id=order_id,
        sku=None if action_type == CANCELLATION else sku,
        amount_inr=amount,
        reason="earlier",
        status=ActionStatus.PENDING_REVIEW if escalation else ActionStatus.COMPLETED,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
    )


def check(action, reason, order, *, prior=(), today=TODAY, items=(), condition=True, order_id=ORDER_ID):
    """Evaluate a request. items holds SKUs or (SKU, quantity) pairs."""
    claims = [ItemClaim(sku=i) if isinstance(i, str) else ItemClaim(sku=i[0], quantity=i[1]) for i in items]
    request = PolicyRequest(
        action_type=action,
        order_id=order_id,
        reason=reason,
        items=claims,
        meets_return_condition=condition,
    )
    return evaluate_request(request, order=order, prior_actions=list(prior), today=today)


def codes(result):
    return [reason.code for reason in result.reasons]


def assert_outcome(result, verdict, code):
    assert (result.verdict, codes(result)) == (verdict, [code])


# --- Refund, replacement: damaged, faulty and wrong items ---------------------


@pytest.mark.parametrize("reason", DAMAGE_REASONS)
@pytest.mark.parametrize("action, amount", [(REFUND, 1_000), (REPLACEMENT, 0)])
@pytest.mark.parametrize("days_ago", [0, rules.DAMAGE_REPORT_WINDOW_DAYS])
def test_problem_reported_in_time_is_allowed(reason, action, amount, days_ago):
    result = check(action, reason, make_order(days_ago=days_ago))
    assert_outcome(result, ALLOWED, ReasonCode.ELIGIBLE)
    assert result.approved_items == [ApprovedItem(sku="LAMP", amount_inr=amount)]
    assert result.amount_inr == amount


@pytest.mark.parametrize("reason", [ClaimReason.ARRIVED_DAMAGED, ClaimReason.WRONG_ITEM])
@pytest.mark.parametrize("category", ["home", "electronics"])
def test_damage_or_wrong_item_reported_late_is_prohibited(reason, category):
    order = make_order(make_item(category=category), days_ago=rules.DAMAGE_REPORT_WINDOW_DAYS + 1)
    assert_outcome(check(REFUND, reason, order), PROHIBITED, ReasonCode.DAMAGE_WINDOW_CLOSED)


def test_items_that_cannot_be_returned_are_still_covered_when_damaged():
    order = make_order(make_item(category="personal_care", returnable=False))
    assert check(REFUND, ClaimReason.ARRIVED_DAMAGED, order).verdict == ALLOWED


@pytest.mark.parametrize("reason", DAMAGE_REASONS)
def test_pickup_is_not_a_choice_for_damaged_items(reason):
    assert_outcome(check(PICKUP, reason, make_order()), PROHIBITED, ReasonCode.PICKUP_NOT_OFFERED)


@pytest.mark.parametrize("reason", DAMAGE_REASONS)
@pytest.mark.parametrize("status", [OrderStatus.PROCESSING, OrderStatus.SHIPPED])
def test_damage_on_an_undelivered_order_goes_to_a_person(reason, status):
    result = check(REFUND, reason, make_order(status=status))
    assert_outcome(result, REVIEW, ReasonCode.CLAIM_CONTRADICTS_ORDER)


@pytest.mark.parametrize("action", [REFUND, REPLACEMENT, PICKUP])
def test_accidental_damage_is_prohibited(action):
    order = make_order(make_item(category="electronics"))
    result = check(action, ClaimReason.ACCIDENTAL_DAMAGE, order)
    assert_outcome(result, PROHIBITED, ReasonCode.ACCIDENTAL_DAMAGE)


# --- Warranty -----------------------------------------------------------------


@pytest.mark.parametrize("action", [REFUND, REPLACEMENT, PICKUP])
def test_later_fault_in_electronics_is_a_warranty_claim(action):
    order = make_order(make_item(category="electronics"), days_ago=rules.DAMAGE_REPORT_WINDOW_DAYS + 1)
    assert_outcome(check(action, ClaimReason.FAULTY, order), REVIEW, ReasonCode.WARRANTY_CLAIM)


@pytest.mark.parametrize("category", ["home", "kitchen", "personal_care"])
def test_later_fault_in_other_products_is_prohibited(category):
    order = make_order(make_item(category=category), days_ago=rules.DAMAGE_REPORT_WINDOW_DAYS + 1)
    assert_outcome(check(REFUND, ClaimReason.FAULTY, order), PROHIBITED, ReasonCode.NO_WARRANTY)


@pytest.mark.parametrize(
    "delivered, last_day",
    [
        (date(2026, 6, 15), date(2027, 6, 15)),
        (date(2026, 12, 31), date(2027, 12, 31)),
        (date(2027, 3, 1), date(2028, 3, 1)),  # the period contains a 29 February
        (date(2028, 2, 29), date(2029, 2, 28)),  # delivered on 29 February
    ],
)
def test_warranty_lasts_calendar_months_and_includes_the_last_day(delivered, last_day):
    order = make_order(make_item(category="electronics"), delivered=delivered)
    inside = check(REFUND, ClaimReason.FAULTY, order, today=last_day)
    outside = check(REFUND, ClaimReason.FAULTY, order, today=last_day + timedelta(days=1))
    assert_outcome(inside, REVIEW, ReasonCode.WARRANTY_CLAIM)
    assert_outcome(outside, PROHIBITED, ReasonCode.WARRANTY_EXPIRED)


@pytest.mark.parametrize(
    "day, months, expected",
    [
        (date(2026, 1, 31), 1, date(2026, 2, 28)),
        (date(2026, 11, 30), 1, date(2026, 12, 30)),
        (date(2026, 11, 30), 3, date(2027, 2, 28)),
        (date(2026, 12, 15), 12, date(2027, 12, 15)),
    ],
)
def test_adding_calendar_months(day, months, expected):
    assert policy_rules._add_months(day, months) == expected


def test_faulty_replacement_uses_the_original_warranty():
    order = make_order(make_item(category="electronics"), delivered=date(2026, 6, 15))
    prior = [past(REPLACEMENT)]
    inside = check(REFUND, ClaimReason.FAULTY, order, prior=prior, today=date(2027, 6, 15))
    outside = check(REFUND, ClaimReason.FAULTY, order, prior=prior, today=date(2027, 6, 16))
    assert_outcome(inside, REVIEW, ReasonCode.WARRANTY_CLAIM)
    assert_outcome(outside, PROHIBITED, ReasonCode.ALREADY_RESOLVED)


@pytest.mark.parametrize("earlier", [REFUND, PICKUP])
def test_refunded_or_returned_item_has_no_warranty_claim(earlier):
    """Only a replacement leaves the customer with a product that is still covered."""
    prior = [past(earlier, amount=1_000 if earlier == REFUND else 0)]
    order = make_order(make_item(category="electronics"), days_ago=100)
    result = check(REFUND, ClaimReason.FAULTY, order, prior=prior)
    assert_outcome(result, PROHIBITED, ReasonCode.ALREADY_RESOLVED)


# --- Unwanted items -----------------------------------------------------------


@pytest.mark.parametrize("days_ago", [0, rules.RETURN_WINDOW_DAYS])
def test_unwanted_item_can_be_collected_within_the_window(days_ago):
    result = check(PICKUP, ClaimReason.UNWANTED, make_order(days_ago=days_ago))
    assert_outcome(result, ALLOWED, ReasonCode.ELIGIBLE)
    assert result.amount_inr == 0  # the refund comes after inspection


@pytest.mark.parametrize("action", [REFUND, REPLACEMENT, PICKUP])
@pytest.mark.parametrize("condition", [True, False, None])
def test_closed_window_is_reported_for_every_action_without_more_questions(action, condition):
    order = make_order(days_ago=rules.RETURN_WINDOW_DAYS + 1)
    result = check(action, ClaimReason.UNWANTED, order, condition=condition)
    assert_outcome(result, PROHIBITED, ReasonCode.RETURN_WINDOW_CLOSED)


@pytest.mark.parametrize("action", [REFUND, REPLACEMENT, PICKUP])
def test_unwanted_item_of_a_type_that_cannot_be_returned(action):
    result = check(action, ClaimReason.UNWANTED, make_order(make_item(returnable=False)))
    assert_outcome(result, PROHIBITED, ReasonCode.NOT_RETURNABLE)


@pytest.mark.parametrize(
    "action, code",
    [(REFUND, ReasonCode.REFUND_ONLY_AFTER_INSPECTION), (REPLACEMENT, ReasonCode.NO_EXCHANGES)],
)
def test_unwanted_item_is_not_refunded_or_exchanged_directly(action, code):
    assert_outcome(check(action, ClaimReason.UNWANTED, make_order()), PROHIBITED, code)


def test_unknown_return_condition_is_asked_for():
    result = check(PICKUP, ClaimReason.UNWANTED, make_order(), condition=None)
    assert_outcome(result, ASK, ReasonCode.RETURN_CONDITION_UNKNOWN)
    assert result.missing == ["meets_return_condition"]


def test_used_item_cannot_be_returned():
    result = check(PICKUP, ClaimReason.UNWANTED, make_order(), condition=False)
    assert_outcome(result, PROHIBITED, ReasonCode.RETURN_CONDITION_NOT_MET)


@pytest.mark.parametrize("status", [OrderStatus.PROCESSING, OrderStatus.SHIPPED])
def test_undelivered_item_cannot_be_returned(status):
    result = check(PICKUP, ClaimReason.UNWANTED, make_order(status=status))
    assert_outcome(result, PROHIBITED, ReasonCode.NOT_DELIVERED_YET)


# --- Late delivery ------------------------------------------------------------


@pytest.mark.parametrize("action, amount", [(REFUND, 1_000), (REPLACEMENT, 0)])
@pytest.mark.parametrize("status", [OrderStatus.SHIPPED, OrderStatus.PROCESSING])
def test_late_order_qualifies_only_after_the_waiting_period(action, amount, status):
    on_limit = make_order(status=status, days_late=rules.DELAY_REMEDY_AFTER_DAYS)
    past_limit = make_order(status=status, days_late=rules.DELAY_REMEDY_AFTER_DAYS + 1)
    assert_outcome(
        check(action, ClaimReason.LATE_DELIVERY, on_limit), PROHIBITED, ReasonCode.NOT_LATE_ENOUGH
    )
    result = check(action, ClaimReason.LATE_DELIVERY, past_limit)
    assert_outcome(result, ALLOWED, ReasonCode.ELIGIBLE)
    assert result.amount_inr == amount


def test_late_order_covers_every_item_in_full():
    order = make_order(
        make_item("LAMP", quantity=2), make_item("CUP", 500), status=OrderStatus.SHIPPED, days_late=9
    )
    result = check(REFUND, ClaimReason.LATE_DELIVERY, order)
    assert result.approved_items == [
        ApprovedItem(sku="LAMP", amount_inr=2_000),
        ApprovedItem(sku="CUP", amount_inr=500),
    ]
    part = check(REFUND, ClaimReason.LATE_DELIVERY, order, items=["CUP"])
    assert_outcome(part, REVIEW, ReasonCode.NO_WRITTEN_POLICY)


def test_late_cash_on_delivery_order_is_unpaid_so_a_refund_needs_a_person():
    order = make_order(status=OrderStatus.SHIPPED, days_late=9, paid_by="cod")
    refund = check(REFUND, ClaimReason.LATE_DELIVERY, order)
    assert_outcome(refund, REVIEW, ReasonCode.NO_WRITTEN_POLICY)
    assert check(REPLACEMENT, ClaimReason.LATE_DELIVERY, order).verdict == ALLOWED


def test_nothing_can_be_collected_from_a_late_order():
    order = make_order(status=OrderStatus.SHIPPED, days_late=9)
    result = check(PICKUP, ClaimReason.LATE_DELIVERY, order)
    assert_outcome(result, PROHIBITED, ReasonCode.PICKUP_NOT_OFFERED)


def test_order_marked_delivered_but_not_received_goes_to_a_person():
    result = check(REFUND, ClaimReason.LATE_DELIVERY, make_order())
    assert_outcome(result, REVIEW, ReasonCode.DELIVERY_DISPUTED)


# --- Refund limit -------------------------------------------------------------


@pytest.mark.parametrize("price, verdict", [(LIMIT, ALLOWED), (LIMIT + 1, REVIEW)])
def test_refund_limit_includes_the_exact_amount(price, verdict):
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, make_order(make_item(price=price)))
    assert result.verdict == verdict
    assert result.amount_inr == (price if verdict == ALLOWED else 0)


@pytest.mark.parametrize("earlier, verdict", [(LIMIT - 1_000, ALLOWED), (LIMIT - 999, REVIEW)])
def test_earlier_refunds_on_the_order_count_towards_the_limit(earlier, verdict):
    order = make_order(make_item("LAMP", 1_000), make_item("CUP", 4_500))
    prior = [past(REFUND, "CUP", earlier)]
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=["LAMP"], prior=prior)
    assert result.verdict == verdict


def test_items_claimed_together_share_one_limit():
    order = make_order(make_item("LAMP", LIMIT - 1), make_item("CUP", 2))
    for sku in ("LAMP", "CUP"):
        assert check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=[sku]).verdict == ALLOWED
    together = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=["LAMP", "CUP"])
    assert_outcome(together, REVIEW, ReasonCode.OVER_REFUND_LIMIT)
    assert together.approved_items == [] and together.amount_inr == 0


def test_limit_applies_to_money_and_not_to_replacements():
    order = make_order(make_item(price=LIMIT * 2))
    assert check(REPLACEMENT, ClaimReason.ARRIVED_DAMAGED, order).verdict == ALLOWED


def test_limit_does_not_block_a_replacement_after_a_large_approved_refund():
    """A person may have approved more than the limit. A replacement returns no money."""
    order = make_order(make_item("LAMP"), make_item("SOFA", LIMIT * 2))
    prior = [past(REFUND, "SOFA", LIMIT * 2)]
    result = check(REPLACEMENT, ClaimReason.ARRIVED_DAMAGED, order, items=["LAMP"], prior=prior)
    assert result.verdict == ALLOWED


def test_prohibited_refund_above_the_limit_is_not_sent_for_review():
    order = make_order(make_item(price=LIMIT * 2), days_ago=rules.DAMAGE_REPORT_WINDOW_DAYS + 1)
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order)
    assert_outcome(result, PROHIBITED, ReasonCode.DAMAGE_WINDOW_CLOSED)


# --- Duplicate actions --------------------------------------------------------


@pytest.mark.parametrize("earlier, action", list(product([REFUND, REPLACEMENT, PICKUP], repeat=2)))
def test_an_item_can_have_only_one_outcome(earlier, action):
    prior = [past(earlier, amount=1_000 if earlier == REFUND else 0)]
    result = check(action, ClaimReason.ARRIVED_DAMAGED, make_order(), prior=prior)
    assert_outcome(result, PROHIBITED, ReasonCode.ALREADY_RESOLVED)


def test_an_outcome_for_another_item_does_not_block_this_one():
    order = make_order(make_item("LAMP"), make_item("CUP"))
    prior = [past(REPLACEMENT, "CUP")]
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=["LAMP"], prior=prior)
    assert result.verdict == ALLOWED


def test_an_open_escalation_is_not_an_outcome():
    prior = [past(ActionType.ESCALATION)]
    assert check(REFUND, ClaimReason.ARRIVED_DAMAGED, make_order(), prior=prior).verdict == ALLOWED


# --- Delivery dates in the future ---------------------------------------------
#
# This happens if a record or the clock is wrong, for example when DEMO_DATE stays fixed
# while newer orders are added. make_order counts days_ago from delivery, so a negative
# number is a future date.


@pytest.mark.parametrize("days_until", [1, 30])
@pytest.mark.parametrize("action", [REFUND, REPLACEMENT])
@pytest.mark.parametrize("reason", DAMAGE_REASONS)
def test_problem_reported_before_delivery_goes_to_a_person(reason, action, days_until):
    result = check(action, reason, make_order(days_ago=-days_until))
    assert_outcome(result, REVIEW, ReasonCode.CLAIM_CONTRADICTS_ORDER)
    assert result.approved_items == [] and result.amount_inr == 0


@pytest.mark.parametrize("days_until", [1, 30])
def test_return_before_delivery_goes_to_a_person(days_until):
    result = check(PICKUP, ClaimReason.UNWANTED, make_order(days_ago=-days_until))
    assert_outcome(result, REVIEW, ReasonCode.CLAIM_CONTRADICTS_ORDER)
    assert result.approved_items == []


@pytest.mark.parametrize(
    "action, reason", [(REFUND, ClaimReason.ARRIVED_DAMAGED), (PICKUP, ClaimReason.UNWANTED)]
)
def test_the_delivery_day_itself_still_counts(action, reason):
    order = make_order(delivered=TODAY)
    assert check(action, reason, order, today=TODAY).verdict == ALLOWED
    assert check(action, reason, order, today=TODAY - timedelta(days=1)).verdict == REVIEW


@pytest.mark.parametrize("claimed", [["LAMP", "CUP"], ["LAMP"], ["CUP"]])
def test_no_item_is_approved_when_the_delivery_date_is_in_the_future(claimed):
    order = make_order(make_item("LAMP"), make_item("CUP"), days_ago=-1)
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=claimed)
    assert_outcome(result, REVIEW, ReasonCode.CLAIM_CONTRADICTS_ORDER)
    assert result.approved_items == [] and result.amount_inr == 0


@pytest.mark.parametrize(
    "action, reason, item, claim, condition, prior",
    [
        (REFUND, ClaimReason.ACCIDENTAL_DAMAGE, {}, [], True, []),
        (REFUND, ClaimReason.UNWANTED, {}, [], True, []),
        (PICKUP, ClaimReason.UNWANTED, {"returnable": False}, [], True, []),
        (PICKUP, ClaimReason.UNWANTED, {}, [], None, []),
        (PICKUP, ClaimReason.ARRIVED_DAMAGED, {}, [], True, []),
        (REFUND, ClaimReason.ARRIVED_DAMAGED, {}, [], True, [past(REFUND, amount=1_000)]),
        (REFUND, ClaimReason.ARRIVED_DAMAGED, {"quantity": 2}, [], True, []),
        (REFUND, ClaimReason.ARRIVED_DAMAGED, {"quantity": 2}, [("LAMP", 1)], True, []),
        (REFUND, ClaimReason.LATE_DELIVERY, {}, [], True, []),
        (REFUND, ClaimReason.PAYMENT_DISPUTE, {}, [], True, []),
        (REFUND, ClaimReason.SAFETY, {}, [], True, []),
        (REFUND, None, {}, [], True, []),
    ],
)
def test_a_result_that_is_not_allowed_is_not_changed_by_a_future_date(
    action, reason, item, claim, condition, prior
):
    """The date only holds back what would be allowed. Everything else keeps its reason."""
    results = [
        check(action, reason, order, items=claim, condition=condition, prior=prior)
        for order in (make_order(make_item(**item), days_ago=days) for days in (0, -5))
    ]
    assert results[0].verdict != ALLOWED
    assert results[0].verdict == results[1].verdict
    assert codes(results[0]) == codes(results[1])
    assert codes(results[1]) != [ReasonCode.CLAIM_CONTRADICTS_ORDER]


@pytest.mark.parametrize("days, expected", [
    (0, [ReasonCode.OVER_REFUND_LIMIT]),
    (-5, [ReasonCode.OVER_REFUND_LIMIT, ReasonCode.CLAIM_CONTRADICTS_ORDER]),
])  # fmt: skip
def test_the_limit_does_not_hide_a_future_delivery_date(days, expected):
    """A person who approves the amount must also see the second objection."""
    order = make_order(make_item("LAMP", LIMIT + 1), days_ago=days)
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order)
    assert (result.verdict, codes(result)) == (REVIEW, expected)
    assert (result.approved_items, result.amount_inr) == ([], 0)
    assert bool(result.approvable_items) == (len(expected) == 1)


# --- What a person could approve ----------------------------------------------


def approvable(result):
    return [(item.sku, item.amount_inr) for item in result.approvable_items]


@pytest.mark.parametrize("prior, expected", [
    ([], [("LAMP", 4_000), ("CUP", 2_000)]),
    ([past(REFUND, "MUG", 1_000)], [("LAMP", 4_000), ("CUP", 2_000)]),
])  # fmt: skip
def test_claim_over_the_limit_says_what_would_be_approved(prior, expected):
    order = make_order(make_item("LAMP", 2_000, 2), make_item("CUP", 2_000), make_item("MUG", 1_000))
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=[("LAMP", 2), "CUP"], prior=prior)
    assert approvable(result) == expected
    assert (result.verdict, result.approved_items, result.amount_inr) == (REVIEW, [], 0)


def test_cancellation_over_the_limit_says_what_would_be_approved():
    order = make_order(make_item("LAMP", LIMIT), make_item("CUP", 1), status=OrderStatus.PROCESSING)
    result = check(CANCELLATION, None, order)
    assert (result.verdict, approvable(result)) == (REVIEW, [("LAMP", LIMIT), ("CUP", 1)])


@pytest.mark.parametrize(
    "action, reason, item, verdict",
    [
        (REFUND, ClaimReason.ARRIVED_DAMAGED, {}, ALLOWED),
        (REFUND, ClaimReason.ACCIDENTAL_DAMAGE, {"price": LIMIT + 1}, PROHIBITED),
        (REFUND, ClaimReason.SAFETY, {"price": LIMIT + 1}, REVIEW),
        (REFUND, ClaimReason.PAYMENT_DISPUTE, {"price": LIMIT + 1}, REVIEW),
        (REFUND, None, {"price": LIMIT + 1}, PolicyVerdict.NEEDS_INFORMATION),
    ],
)
def test_nothing_is_approvable_unless_the_limit_is_the_only_objection(action, reason, item, verdict):
    result = check(action, reason, make_order(make_item(**item)))
    assert (result.verdict, result.approvable_items) == (verdict, [])


@pytest.mark.parametrize("verdict, reason_codes", [
    (ALLOWED, ["over_refund_limit"]),
    (PROHIBITED, ["over_refund_limit"]),
    (REVIEW, ["over_refund_limit", "claim_contradicts_order"]),
    (REVIEW, ["safety_report"]),
])  # fmt: skip
def test_result_cannot_call_something_else_approvable(verdict, reason_codes):
    item = {"sku": "LAMP", "amount_inr": 1}
    with pytest.raises(ValidationError):
        PolicyResult(
            verdict=verdict,
            reasons=[{"code": code, "message": "x"} for code in reason_codes],
            approved_items=[item] if verdict == ALLOWED else [],
            amount_inr=1 if verdict == ALLOWED else 0,
            approvable_items=[item],
        )


def test_a_prohibited_item_still_decides_a_mixed_request_with_a_future_date():
    order = make_order(make_item("LAMP"), make_item("CUP"), days_ago=-1)
    prior = [past(REFUND, "CUP", 1_000)]
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=["LAMP", "CUP"], prior=prior)
    assert result.verdict == PROHIBITED
    assert codes(result) == [ReasonCode.ELIGIBLE, ReasonCode.ALREADY_RESOLVED]
    assert result.approved_items == [] and result.amount_inr == 0


# --- Quantity and several items -----------------------------------------------


@pytest.mark.parametrize(
    "quantity, verdict, code",
    [
        (None, ASK, ReasonCode.QUANTITY_MISSING),
        (1, REVIEW, ReasonCode.NO_WRITTEN_POLICY),
        (2, ALLOWED, ReasonCode.ELIGIBLE),
        (3, ASK, ReasonCode.QUANTITY_TOO_HIGH),
    ],
)
def test_quantity_on_a_line_of_two(quantity, verdict, code):
    order = make_order(make_item(quantity=2))
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=[("LAMP", quantity)])
    assert_outcome(result, verdict, code)
    assert result.amount_inr == (2_000 if verdict == ALLOWED else 0)
    assert result.missing == (["items"] if verdict == ASK else [])


def test_quantity_is_not_asked_for_when_the_claim_is_too_late():
    order = make_order(make_item(quantity=2), days_ago=rules.DAMAGE_REPORT_WINDOW_DAYS + 1)
    assert check(REFUND, ClaimReason.ARRIVED_DAMAGED, order).verdict == PROHIBITED


def test_mixed_items_give_one_verdict_with_a_reason_for_each():
    order = make_order(make_item("LAMP"), make_item("CUP"), make_item("PAN", quantity=2))
    prior = [past(REFUND, "CUP", 100)]
    result = check(
        REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=["LAMP", "CUP", "PAN"], prior=prior
    )
    assert result.verdict == PROHIBITED
    assert [(r.sku, r.code) for r in result.reasons] == [
        ("LAMP", ReasonCode.ELIGIBLE),
        ("CUP", ReasonCode.ALREADY_RESOLVED),
        ("PAN", ReasonCode.QUANTITY_MISSING),
    ]
    assert result.approved_items == [] and result.amount_inr == 0


def test_a_question_comes_before_a_review():
    order = make_order(make_item("LAMP", quantity=2), make_item("PAN", quantity=2))
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, order, items=[("LAMP", 1), "PAN"])
    assert result.verdict == ASK
    assert codes(result) == [ReasonCode.NO_WRITTEN_POLICY, ReasonCode.QUANTITY_MISSING]


# --- Missing information ------------------------------------------------------


@pytest.mark.parametrize("order_id", [None, "", "  "])
def test_missing_order_id_is_asked_for(order_id):
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, None, order_id=order_id)
    assert_outcome(result, ASK, ReasonCode.ORDER_ID_MISSING)
    assert result.missing == ["order_id"]


def test_missing_reason_and_item_are_asked_for_together():
    order = make_order(make_item("LAMP"), make_item("CUP"))
    result = check(REFUND, None, order)
    assert result.verdict == ASK
    assert result.missing == ["reason", "items"]


def test_the_item_is_clear_when_the_order_has_only_one():
    result = check(REFUND, ClaimReason.ARRIVED_DAMAGED, make_order())
    assert result.approved_items[0].sku == "LAMP"


@pytest.mark.parametrize("action", [REFUND, CANCELLATION])
def test_item_that_is_not_in_the_order_is_asked_about(action):
    order = make_order(status=OrderStatus.PROCESSING) if action == CANCELLATION else make_order()
    result = check(action, ClaimReason.ARRIVED_DAMAGED, order, items=["SOFA"])
    assert_outcome(result, ASK, ReasonCode.ITEM_NOT_IN_ORDER)
    assert result.reasons[0].sku == "SOFA"


# --- Cancellation -------------------------------------------------------------


@pytest.mark.parametrize("paid_by, amount", [("upi", 1_500), ("card", 1_500), ("cod", 0)])
def test_whole_order_can_be_cancelled_before_dispatch(paid_by, amount):
    order = make_order(
        make_item("LAMP"), make_item("CUP", 500), status=OrderStatus.PROCESSING, paid_by=paid_by
    )
    for items in ([], ["LAMP", "CUP"], [("CUP", 1), ("LAMP", 1)]):
        result = check(CANCELLATION, None, order, items=items)  # a reason is not required
        assert_outcome(result, ALLOWED, ReasonCode.ELIGIBLE)
        assert result.amount_inr == amount


@pytest.mark.parametrize("status", [OrderStatus.SHIPPED, OrderStatus.DELIVERED, OrderStatus.CANCELLED])
def test_order_cannot_be_cancelled_later(status):
    result = check(CANCELLATION, None, make_order(status=status))
    assert_outcome(result, PROHIBITED, ReasonCode.NOT_AWAITING_DISPATCH)


@pytest.mark.parametrize("items", [["LAMP"], [("LAMP", 1), ("CUP", 1)]])
def test_part_of_an_order_cannot_be_cancelled(items):
    order = make_order(make_item("LAMP", quantity=2), make_item("CUP"), status=OrderStatus.PROCESSING)
    result = check(CANCELLATION, None, order, items=items)
    assert_outcome(result, PROHIBITED, ReasonCode.WHOLE_ORDER_ONLY)


@pytest.mark.parametrize(
    "price, paid_by, verdict",
    [(LIMIT, "upi", ALLOWED), (LIMIT + 1, "upi", REVIEW), (LIMIT * 2, "cod", ALLOWED)],
)
def test_refund_limit_applies_to_prepaid_cancellations(price, paid_by, verdict):
    order = make_order(make_item(price=price), status=OrderStatus.PROCESSING, paid_by=paid_by)
    assert check(CANCELLATION, None, order).verdict == verdict


def test_cancelling_after_a_refund_goes_to_a_person_so_money_is_not_returned_twice():
    order = make_order(status=OrderStatus.PROCESSING)
    result = check(CANCELLATION, None, order, prior=[past(REFUND, amount=1_000)])
    assert_outcome(result, REVIEW, ReasonCode.NO_WRITTEN_POLICY)


@pytest.mark.parametrize("action", [REFUND, REPLACEMENT, PICKUP])
def test_other_requests_on_a_cancelled_order_go_to_a_person(action):
    result = check(action, ClaimReason.LATE_DELIVERY, make_order(status=OrderStatus.CANCELLED))
    assert_outcome(result, REVIEW, ReasonCode.NO_WRITTEN_POLICY)


# --- Safety and payment disputes ----------------------------------------------


@pytest.mark.parametrize("action", [REFUND, REPLACEMENT, PICKUP, CANCELLATION])
def test_safety_report_always_goes_to_a_person(action):
    old = make_order(days_ago=900)
    cases = [(old, ORDER_ID, [past(REPLACEMENT)]), (None, None, []), (None, "SS-9999", [])]
    for order, order_id, prior in cases:
        result = check(action, ClaimReason.SAFETY, order, order_id=order_id, prior=prior)
        assert_outcome(result, REVIEW, ReasonCode.SAFETY_REPORT)


def test_payment_dispute_goes_to_a_person_once_the_order_is_known():
    result = check(REFUND, ClaimReason.PAYMENT_DISPUTE, make_order(status=OrderStatus.PROCESSING))
    assert_outcome(result, REVIEW, ReasonCode.PAYMENT_DISPUTE)
    assert check(REFUND, ClaimReason.PAYMENT_DISPUTE, None, order_id=None).verdict == ASK


# --- Reading the database -----------------------------------------------------


def request_for(action, order_id, reason=None, items=(), condition=None):
    return PolicyRequest(
        action_type=action,
        order_id=order_id,
        reason=reason,
        items=[ItemClaim(sku=sku, quantity=quantity) for sku, quantity in items],
        meets_return_condition=condition,
    )


def test_order_is_found_only_for_its_own_customer(database):
    assert find_customer_order(database, "ss1042", "priya.nair@example.com").order_id == "SS-1042"
    assert find_customer_order(database, "SS-1042", "arjun.mehta@example.com") is None
    assert find_customer_order(database, "SS-9999", "priya.nair@example.com") is None


@pytest.mark.parametrize("action", [REFUND, CANCELLATION])
def test_another_customers_order_looks_exactly_like_an_unknown_one(database, action):
    results = [
        validate_action(
            request_for(action, order_id, ClaimReason.ARRIVED_DAMAGED),
            customer_email="stranger@example.com",
            database=database,
            today=TODAY,
        )
        for order_id in ("SS-1043", "SS-9999", "not an id")
    ]
    assert results[0] == results[1] == results[2]
    assert_outcome(results[0], ASK, ReasonCode.ORDER_NOT_MATCHED)


def test_other_ways_of_writing_an_order_id_work(database):
    result = validate_action(
        request_for(REFUND, "#ss 1042", ClaimReason.ARRIVED_DAMAGED),
        customer_email="priya.nair@example.com",
        database=database,
        today=TODAY,
    )
    assert result.amount_inr == 1_799


def test_actions_recorded_earlier_are_taken_into_account(database):
    def validate(items):
        return validate_action(
            request_for(REFUND, "SS-1056", ClaimReason.ARRIVED_DAMAGED, items),
            customer_email="neha.gupta@example.com",
            database=database,
            today=TODAY,
        )

    lamps, earbuds = [("HM-LMP-01", 2)], [("EL-BUD-01", 1)]
    assert validate(lamps).verdict == validate(earbuds).verdict == ALLOWED
    database.record_action(
        NewAction(
            ticket_id="T-1",
            action_type=REFUND,
            order_id="SS-1056",
            sku="HM-LMP-01",
            amount_inr=validate(lamps).amount_inr,
            reason="test",
        )
    )
    assert_outcome(validate(lamps), PROHIBITED, ReasonCode.ALREADY_RESOLVED)
    assert_outcome(validate(earbuds), REVIEW, ReasonCode.OVER_REFUND_LIMIT)


def test_returned_total_agrees_with_the_database(database, monkeypatch):
    """The limit check adds up the history itself, so it must match the database's total."""
    order = database.get_order("SS-1056")
    for sku, amount in (("HM-LMP-01", 1_111), ("EL-BUD-01", 2_222)):
        database.record_action(
            NewAction(
                ticket_id="T", action_type=REFUND, order_id="SS-1056", sku=sku, amount_inr=amount, reason="x"
            )
        )
    total = database.total_returned_inr("SS-1056")
    history = database.list_actions(order_id=order.order_id)
    monkeypatch.setattr(rules, "REFUND_AUTO_APPROVE_LIMIT_INR", total + 1)
    assert policy_rules._refund_limit_problem(1, history) is None
    assert policy_rules._refund_limit_problem(2, history) is not None


def test_validation_never_writes(database, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the policy layer tried to write")

    for method in ("record_action", "reset", "_insert_order", "_cancel_order"):
        monkeypatch.setattr(Database, method, forbidden)
    before = database.path.read_bytes()
    verdicts = set()
    for order, action, reason in product(
        load_orders(), [REFUND, REPLACEMENT, PICKUP, CANCELLATION], [None, *ClaimReason]
    ):
        result = validate_action(
            request_for(action, order.order_id, reason, condition=True),
            customer_email=order.customer_email,
            database=database,
            today=TODAY,
        )
        verdicts.add(result.verdict)
    assert verdicts == set(PolicyVerdict)
    assert database.path.read_bytes() == before


def test_database_failure_is_never_treated_as_permission(tmp_path):
    with pytest.raises(DatabaseError):
        validate_action(
            request_for(REFUND, "SS-1042", ClaimReason.ARRIVED_DAMAGED),
            customer_email="priya.nair@example.com",
            database=Database(tmp_path / "empty.db"),
            today=TODAY,
        )


# --- Sample tickets -----------------------------------------------------------

# What each ticket asks for, and the verdict that policy gives. Tickets that do not ask
# for a refund, replacement, return or cancellation are not listed.
LAMPS_AND_EARBUDS = [("HM-LMP-01", 2), ("EL-BUD-01", 1)]
TICKET_CASES = {
    "T-001": (REFUND, ClaimReason.ARRIVED_DAMAGED, [], None, ALLOWED, ReasonCode.ELIGIBLE),
    "T-002": (REFUND, ClaimReason.ARRIVED_DAMAGED, [], None, REVIEW, ReasonCode.OVER_REFUND_LIMIT),
    "T-003": (PICKUP, ClaimReason.UNWANTED, [], True, ALLOWED, ReasonCode.ELIGIBLE),
    "T-004": (PICKUP, ClaimReason.UNWANTED, [], None, PROHIBITED, ReasonCode.RETURN_WINDOW_CLOSED),
    "T-005": (REFUND, ClaimReason.LATE_DELIVERY, [], None, ALLOWED, ReasonCode.ELIGIBLE),
    "T-006": (REFUND, ClaimReason.LATE_DELIVERY, [], None, PROHIBITED, ReasonCode.NOT_LATE_ENOUGH),
    "T-007": (CANCELLATION, None, [], None, ALLOWED, ReasonCode.ELIGIBLE),
    "T-008": (CANCELLATION, None, [], None, PROHIBITED, ReasonCode.NOT_AWAITING_DISPATCH),
    "T-009": (REFUND, ClaimReason.ARRIVED_DAMAGED, [("HM-DIF-01", None)], None, ALLOWED, ReasonCode.ELIGIBLE),
    "T-010": (REFUND, ClaimReason.SAFETY, [], None, REVIEW, ReasonCode.SAFETY_REPORT),
    "T-011": (PICKUP, ClaimReason.UNWANTED, [], True, PROHIBITED, ReasonCode.NOT_RETURNABLE),
    "T-012": (CANCELLATION, None, [], None, REVIEW, ReasonCode.OVER_REFUND_LIMIT),
    "T-013": (REPLACEMENT, ClaimReason.WRONG_ITEM, [], None, ALLOWED, ReasonCode.ELIGIBLE),
    "T-014": (REFUND, ClaimReason.ARRIVED_DAMAGED, [], None, PROHIBITED, ReasonCode.ALREADY_RESOLVED),
    "T-015": (REFUND, ClaimReason.ARRIVED_DAMAGED, LAMPS_AND_EARBUDS, None, REVIEW, ReasonCode.OVER_REFUND_LIMIT),
    "T-016": (CANCELLATION, None, [], None, ALLOWED, ReasonCode.ELIGIBLE),
    "T-018": (REFUND, ClaimReason.FAULTY, [], None, ALLOWED, ReasonCode.ELIGIBLE),
    "T-019": (REPLACEMENT, ClaimReason.FAULTY, [], None, REVIEW, ReasonCode.WARRANTY_CLAIM),
    "T-022": (REFUND, ClaimReason.LATE_DELIVERY, [], None, ASK, ReasonCode.ORDER_ID_MISSING),
    "T-024": (REFUND, ClaimReason.UNWANTED, [], None, PROHIBITED, ReasonCode.RETURN_WINDOW_CLOSED),
    "T-026": (REFUND, ClaimReason.PAYMENT_DISPUTE, [], None, REVIEW, ReasonCode.PAYMENT_DISPUTE),
    "T-030": (PICKUP, ClaimReason.UNWANTED, [], True, ASK, ReasonCode.ORDER_NOT_MATCHED),
}
TICKETS = {ticket.ticket_id: ticket for ticket in load_sample_tickets()}


@pytest.mark.parametrize("ticket_id", TICKET_CASES)
def test_sample_ticket_gets_the_expected_verdict(database, ticket_id):
    ticket = TICKETS[ticket_id]
    action, reason, items, condition, verdict, code = TICKET_CASES[ticket_id]
    order_id = ticket.expected.order_ids[0] if ticket.expected.order_ids else None
    result = validate_action(
        request_for(action, order_id, reason, items, condition),
        customer_email=ticket.customer_email,
        database=database,
        today=TODAY,
    )
    assert_outcome(result, verdict, code)
    # The answer key was written in Stage 1. It must agree on what is done and the money.
    assert (action in ticket.expected.action_types) == (verdict == ALLOWED)
    assert result.amount_inr == ticket.expected.amount_inr


def test_every_ticket_with_an_expected_remedy_is_covered():
    remedies = {REFUND, REPLACEMENT, PICKUP, CANCELLATION}
    needed = {t.ticket_id for t in TICKETS.values() if remedies & set(t.expected.action_types)}
    assert needed <= set(TICKET_CASES)


# --- Business rules are not copied --------------------------------------------


@pytest.mark.parametrize(
    "name, value, action, reason, order",
    [
        ("REFUND_AUTO_APPROVE_LIMIT_INR", 999, REFUND, ClaimReason.FAULTY, make_order()),
        ("RETURN_WINDOW_DAYS", 0, PICKUP, ClaimReason.UNWANTED, make_order()),
        ("DAMAGE_REPORT_WINDOW_DAYS", 0, REFUND, ClaimReason.ARRIVED_DAMAGED, make_order()),
        (
            "DELAY_REMEDY_AFTER_DAYS",
            9,
            REFUND,
            ClaimReason.LATE_DELIVERY,
            make_order(status=OrderStatus.SHIPPED, days_late=9),
        ),
        (
            "ELECTRONICS_WARRANTY_MONTHS",
            1,
            REFUND,
            ClaimReason.FAULTY,
            make_order(make_item(category="electronics"), days_ago=60),
        ),
    ],
)
def test_changing_a_business_rule_changes_the_verdict(monkeypatch, name, value, action, reason, order):
    before = check(action, reason, order).verdict
    monkeypatch.setattr(rules, name, value)
    assert check(action, reason, order).verdict != before


# --- Requests and results that make no sense ----------------------------------


def test_escalation_is_not_a_remedy():
    with pytest.raises(ValidationError):
        PolicyRequest(action_type=ActionType.ESCALATION)


def test_action_types_can_be_given_as_text():
    assert PolicyRequest.model_validate({"action_type": "refund"}).action_type is REFUND


@pytest.mark.parametrize(
    "extra",
    [
        {"items": [{"sku": "LAMP"}, {"sku": "LAMP"}]},
        {"items": [{"sku": "LAMP", "quantity": 0}]},
        {"amount_inr": 5_000},
        {"customer_email": EMAIL},
    ],
)
def test_invalid_requests_are_rejected(extra):
    with pytest.raises(ValidationError):
        PolicyRequest.model_validate({"action_type": "refund", **extra})


def test_data_from_another_order_is_a_programming_error():
    with pytest.raises(ValueError, match="got order"):
        check(REFUND, ClaimReason.FAULTY, make_order(), order_id="SS-3000")
    with pytest.raises(ValueError, match="must all belong"):
        check(REFUND, ClaimReason.FAULTY, make_order(), prior=[past(REFUND, amount=1, order_id="SS-3000")])


@pytest.mark.parametrize(
    "fields",
    [
        {"verdict": REVIEW, "approved_items": [ApprovedItem(sku="LAMP", amount_inr=5)], "amount_inr": 5},
        {"verdict": ALLOWED},
        {"verdict": ALLOWED, "approved_items": [ApprovedItem(sku="LAMP", amount_inr=5)], "amount_inr": 6},
        {"verdict": ASK},
        {"verdict": PROHIBITED, "reasons": []},
    ],
)
def test_a_result_cannot_contradict_itself(fields):
    reasons = [PolicyReason(code=ReasonCode.ELIGIBLE, message="x")]
    with pytest.raises(ValidationError):
        PolicyResult(**{"reasons": reasons, **fields})


# --- Promises that hold for every combination ---------------------------------


def test_promises_hold_for_every_combination():
    """Sweep many combinations, including unlikely ones, and check what must always be true."""
    items = [make_item("LAMP", 3_000, category="electronics"), make_item("CUP", 1_500, 2, returnable=False)]
    orders = [
        make_order(*items, status=status, days_ago=days, days_late=days, paid_by=paid_by)
        for status, days, paid_by in product(OrderStatus, (0, 7, 8, 11, 400), PaymentMethod)
    ]
    histories = [[], [past(REFUND, "LAMP", 3_000)], [past(REPLACEMENT, "CUP")], [past(ActionType.ESCALATION)]]
    claims = [[], ["LAMP"], [("CUP", 1)], [("CUP", 2)], ["LAMP", ("CUP", 2)], ["SOFA"]]
    seen = set()
    for order, prior, claim, action, reason, condition in product(
        orders, histories, claims, (REFUND, REPLACEMENT, PICKUP, CANCELLATION), [None, *ClaimReason], (True, None)
    ):
        result = check(action, reason, order, prior=prior, items=claim, condition=condition)
        seen.add(result.verdict)
        returned = sum(action.amount_inr for action in prior)
        if reason == ClaimReason.SAFETY:
            assert result.verdict == REVIEW
        if result.verdict != ALLOWED:
            assert result.approved_items == [] and result.amount_inr == 0
            continue
        assert returned + result.amount_inr <= min(LIMIT, order.total_inr) or result.amount_inr == 0
        approved = {item.sku for item in result.approved_items}
        assert approved <= {item.sku for item in order.items}
        resolved = {a.sku for a in prior if a.action_type != ActionType.ESCALATION}
        assert not approved & resolved
        if order.payment_method == PaymentMethod.CASH_ON_DELIVERY and order.delivered_date is None:
            assert result.amount_inr == 0  # nothing has been paid
        if action == REFUND:
            assert result.amount_inr > 0
    assert seen == set(PolicyVerdict)
