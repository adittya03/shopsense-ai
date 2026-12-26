"""Plan what may be done with the actions of a decided ticket. Nothing is done here.

A TicketDecision says what policy thinks of each action. An ActionPlan says what that means
in practice: which records may be written, and what has to wait for a person.

The plan is only a list. This module does not read or write the database, call a model, or
contact a customer or payment provider.
"""

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from enum import StrEnum
from typing import NamedTuple, Self

from pydantic import model_validator

from app import business_rules as rules
from app.agent.decisions import CheckedAction, DecisionRule, TicketDecision
from app.agent.policy_rules import ApprovedItem, PolicyRequest, PolicyVerdict
from app.decision_history import EarlierDecision, decisions_against
from app.schemas import (
    ActionRecord,
    ActionStatus,
    ActionType,
    Decision,
    NewAction,
    Order,
    OrderStatus,
    ProtectedOrder,
    ProtectionReason,
    StrictModel,
    normalize_order_id,
)

# After these rules the investigation itself is in doubt, so an action that policy allows is
# not a recommendation either.
_UNRELIABLE_INVESTIGATION = {
    DecisionRule.CONFLICTING_ACTIONS,
    DecisionRule.ORDER_ID_OVERLOOKED,
    DecisionRule.NO_EVIDENCE,
}


# --- Models -------------------------------------------------------------------


class Handling(StrEnum):
    """What may be done with one action."""

    PERMITTED = "permitted"  # may be recorded
    RECOMMENDED = "recommended"  # allowed by itself, but the ticket is waiting
    NEEDS_APPROVAL = "needs_approval"  # a person must decide
    PROHIBITED = "prohibited"  # never recorded
    WAITING = "waiting"  # the customer must answer first


class PlannedAction(StrictModel):
    action: CheckedAction
    handling: Handling


class ActionPlan(StrictModel):
    """What may be recorded for one ticket. Nothing has been recorded yet."""

    ticket_id: str
    # The ticket's decision, or escalate if an allowed action is held back.
    decision: Decision
    actions: list[PlannedAction]
    holds: list[str]  # why allowed actions are held back
    records: list[NewAction]
    # For an escalation: the customer's orders on which new actions must wait.
    orders_to_review: list[ProtectedOrder] = []

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        """Reject a contradictory plan, so that a mistake cannot reach the database."""
        handling = {planned.handling for planned in self.actions}
        if (Handling.NEEDS_APPROVAL in handling or self.holds) and self.decision != Decision.ESCALATE:
            raise ValueError("an action needs a person, so the plan must escalate")
        if Handling.PERMITTED in handling and self.decision != Decision.RESOLVE:
            raise ValueError("actions are permitted only on a resolved ticket")
        if Handling.WAITING in handling and self.decision == Decision.RESOLVE:
            raise ValueError("a ticket cannot be resolved while an answer is missing")
        if any(record.ticket_id != self.ticket_id for record in self.records):
            raise ValueError("every record must belong to this ticket")

        if self.orders_to_review and self.decision != Decision.ESCALATE:
            raise ValueError("only an escalated plan has orders to review")
        types = [record.action_type for record in self.records]
        if self.decision == Decision.ESCALATE:
            if types != [ActionType.ESCALATION]:
                raise ValueError("an escalated plan has exactly one record, the escalation")
            return self
        if ActionType.ESCALATION in types:
            raise ValueError("only an escalated plan has an escalation")
        if bool(self.records) != (Handling.PERMITTED in handling):
            raise ValueError("there are records exactly when an action is permitted")
        permitted = [p.action for p in self.actions if p.handling == Handling.PERMITTED]
        if sum(r.amount_inr for r in self.records) != sum(a.result.amount_inr for a in permitted):
            raise ValueError("the records must return exactly the permitted amount")
        return self


# --- Planning -----------------------------------------------------------------


def plan_actions(
    decision: TicketDecision,
    orders: dict[str, Order],
    *,
    history: Sequence[ActionRecord] = (),
    protected: Collection[str] = (),
    decided_before: Mapping[str, Sequence[EarlierDecision]] | None = None,
    rechecked: Sequence[CheckedAction] | None = None,
) -> ActionPlan:
    """Say what may be done with each action of a ticket. Reads and writes nothing.

    orders are the orders from the ticket that belong to this customer, by order ID. The
    caller must have checked that (see find_customer_order).

    history are actions recorded earlier, for these orders or for all. protected are the IDs
    of orders that wait for an open review. decided_before are earlier decisions of people, by
    order ID. rechecked are the results of checking the permitted actions again, in the same
    order. All four matter only just before recording, when something may have changed since
    the decision.

    If any action needs a person, the only record is one escalation. The other actions of
    the ticket wait too, so a ticket is never carried out in part.
    """
    permitted = decision.permitted_actions
    holds = _find_changes(permitted, rechecked) if rechecked is not None else []
    # A changed action waits anyway, and its order may no longer be the customer's.
    unchanged = [a for a in permitted if not any(hold.action is a for hold in holds)]
    holds += find_holds(unchanged, orders, history, protected, decided_before)
    final = Decision.ESCALATE if holds else decision.decision
    planned = [
        PlannedAction(action=action, handling=_handling(action, decision, holds, final))
        for action in decision.actions
    ]
    orders_to_review = []
    if final == Decision.ESCALATE:
        orders_to_review = _orders_to_review(decision, planned, orders, holds)
        records = [_escalation(decision, [o.order_id for o in orders_to_review], holds)]
    else:
        records = [
            record
            for item in planned
            if item.handling == Handling.PERMITTED
            for record in _records_for(decision.ticket_id, item.action, orders)
        ]
    return ActionPlan(
        ticket_id=decision.ticket_id,
        decision=final,
        actions=planned,
        holds=list(dict.fromkeys(hold.reason for hold in holds)),  # without repeats
        records=records,
        orders_to_review=orders_to_review,
    )


def _handling(
    action: CheckedAction, decision: TicketDecision, holds: list["Hold"], final: Decision
) -> Handling:
    verdict = action.result.verdict
    held = any(hold.action is action for hold in holds)
    if held or action.conflicts or verdict == PolicyVerdict.NEEDS_REVIEW:
        return Handling.NEEDS_APPROVAL
    if verdict == PolicyVerdict.PROHIBITED:
        return Handling.PROHIBITED
    if verdict == PolicyVerdict.NEEDS_INFORMATION:
        return Handling.WAITING
    if final == Decision.RESOLVE:
        return Handling.PERMITTED
    if decision.decided_by in _UNRELIABLE_INVESTIGATION:
        return Handling.NEEDS_APPROVAL
    return Handling.RECOMMENDED


# --- Holds --------------------------------------------------------------------


class Hold(NamedTuple):
    """An action that policy allows, but that should not be recorded automatically."""

    action: CheckedAction
    reason: str


def find_holds(
    permitted: list[CheckedAction],
    orders: dict[str, Order],
    history: Sequence[ActionRecord],
    protected: Collection[str],
    decided_before: Mapping[str, Sequence[EarlierDecision]] | None = None,
) -> list[Hold]:
    """Find allowed actions that a person should still approve.

    Policy says nothing about these cases. They did not matter while nothing was recorded,
    and recording them automatically could cost the store money.
    """
    holds = []
    replaced = _value_replaced_earlier(orders, history)  # value of the goods, by order
    for action in permitted:
        order = _order_of(action, orders)
        kind = action.request.action_type
        # Otherwise a new ticket could take part of a claim that a person is still reviewing.
        if order.order_id in protected or any(
            _is_open_escalation(earlier, order.order_id) for earlier in history
        ):
            holds.append(Hold(action, f"{order.order_id} is waiting for a person's review"))
        # A person said no, or took over. Only a person may change that.
        items = [item.sku for item in action.result.approved_items]
        if decisions_against((decided_before or {}).get(order.order_id, ()), items):
            holds.append(Hold(action, f"a person decided against this on {order.order_id} before"))
        if kind == ActionType.REPLACEMENT:
            replaced[order.order_id] += _value_of(action, order)
        # Recording a remedy does not stop the parcel from being sent later. A cancellation
        # does, so it is not held.
        if order.status == OrderStatus.PROCESSING and kind != ActionType.CANCELLATION:
            holds.append(Hold(action, f"{order.order_id} was never dispatched and could still be sent"))

    # The refund limit covers only money. The same amount is used for goods, and all the
    # replacements on an order count together, so that splitting them does not help.
    for action in permitted:
        order_id = _order_of(action, orders).order_id
        if (
            action.request.action_type == ActionType.REPLACEMENT
            and replaced[order_id] > rules.REFUND_AUTO_APPROVE_LIMIT_INR
        ):
            holds.append(
                Hold(
                    action,
                    f"replacements on {order_id} are worth ₹{replaced[order_id]:,}, more than "
                    f"₹{rules.REFUND_AUTO_APPROVE_LIMIT_INR:,}",
                )
            )
    return holds


def _find_changes(
    permitted: list[CheckedAction], rechecked: Sequence[CheckedAction]
) -> list[Hold]:
    """Find actions for which policy gives a different outcome than at the decision.

    Messages are not compared, because they can contain a number of days that grows. The
    total is compared too, because it is what a cancellation records (see _records_for).
    """
    if len(rechecked) != len(permitted):
        raise ValueError("rechecked must have one result for each permitted action.")
    return [
        Hold(before, "policy gives a different result than when the ticket was decided")
        for before, now in zip(permitted, rechecked, strict=True)
        if _outcome(now) != _outcome(before)
    ]


def _outcome(action: CheckedAction) -> tuple:
    result = action.result
    return result.verdict, result.approved_items, result.amount_inr


def _is_open_escalation(earlier: ActionRecord, order_id: str) -> bool:
    """An escalation from before reviews has only this link. Its reason is never searched."""
    return (
        earlier.action_type == ActionType.ESCALATION
        and earlier.status == ActionStatus.PENDING_REVIEW
        and earlier.order_id == order_id
    )


def _value_replaced_earlier(
    orders: dict[str, Order], history: Sequence[ActionRecord]
) -> Counter[str]:
    """What the items replaced earlier are worth. A replacement always covers a whole line."""
    prices = {
        (order.order_id, item.sku): item.line_total_inr
        for order in orders.values()
        for item in order.items
    }
    value = Counter()
    for earlier in history:
        if earlier.action_type == ActionType.REPLACEMENT:
            value[earlier.order_id] += prices.get((earlier.order_id, earlier.sku), 0)
    return value


def _order_of(action: CheckedAction, orders: dict[str, Order]) -> Order:
    order_id = normalize_order_id(action.request.order_id)
    if order_id not in orders:
        raise ValueError(f"orders must contain {order_id}, which has an allowed action.")
    return orders[order_id]


def _value_of(action: CheckedAction, order: Order) -> int:
    """The price of the affected items. Policy results give 0 for a replacement."""
    prices = {item.sku: item.line_total_inr for item in order.items}
    return sum(prices[item.sku] for item in action.result.approved_items)


# --- Records ------------------------------------------------------------------
#
# Every value comes from the order, the policy result or a fixed list of words. The
# customer's text and the agent's comment are never copied into a record.


def _records_for(
    ticket_id: str, action: CheckedAction, orders: dict[str, Order]
) -> list[NewAction]:
    """The records for one permitted action."""
    return records_of(
        ticket_id,
        action.request,
        # From the order, because the agent may have written "ss1042".
        order_id=_order_of(action, orders).order_id,
        items=action.result.approved_items,
        amount_inr=action.result.amount_inr,
    )


def records_of(
    ticket_id: str,
    request: PolicyRequest,
    *,
    order_id: str,
    items: Sequence[ApprovedItem],
    amount_inr: int,
) -> list[NewAction]:
    """One record for each item, or one for a cancellation. Items and amount are from policy."""
    if request.action_type == ActionType.CANCELLATION:
        lines = [(None, amount_inr)]  # it covers the whole order, so it has no item
    else:
        lines = [(item.sku, item.amount_inr) for item in items]
    return [
        NewAction(
            ticket_id=ticket_id,
            action_type=request.action_type,
            order_id=order_id,
            sku=sku,
            amount_inr=amount,
            reason=request.reason.value if request.reason else "requested",
        )
        for sku, amount in lines
    ]


def _orders_to_review(
    decision: TicketDecision,
    planned: list[PlannedAction],
    orders: dict[str, Order],
    holds: list[Hold],
) -> list[ProtectedOrder]:
    """The orders that a person has to look at. New actions on them wait until then.

    If particular actions are the reason, only their orders are affected, although the whole
    ticket waits. Otherwise the ticket itself is in doubt, and with it all of its orders.
    """
    about_actions = (
        holds
        or decision.decided_by == DecisionRule.ACTION_NEEDS_REVIEW
        # The same rule is used if the investigation as a whole contradicts itself.
        or any(action.conflicts for action in decision.actions)
        and decision.decided_by == DecisionRule.CONFLICTING_ACTIONS
    )
    if not about_actions:
        return _protect(orders, ProtectionReason.WHOLE_TICKET)
    affected = {
        normalize_order_id(item.action.request.order_id or "")
        for item in planned
        if item.handling == Handling.NEEDS_APPROVAL
    }
    # A safety report is reviewed even if its order is missing or unknown. Then it could be
    # about any of them. The order of a held action was known when the ticket was decided.
    if not holds and not affected <= orders.keys():
        return _protect(orders, ProtectionReason.ORDER_UNCLEAR)
    return _protect(
        [order_id for order_id in orders if order_id in affected],
        ProtectionReason.ACTION_NEEDS_APPROVAL,
    )


def _protect(order_ids: Collection[str], reason: ProtectionReason) -> list[ProtectedOrder]:
    return [ProtectedOrder(order_id=order_id, reason=reason) for order_id in order_ids]


def _escalation(
    decision: TicketDecision, order_ids: list[str], holds: list[Hold]
) -> NewAction:
    """One request for a person to take over. It never carries money.

    order_ids are the orders to review. A record can name only one order, so the reason lists
    several. That is only for people: the review stores them properly.
    """
    why = "; ".join(dict.fromkeys(hold.reason for hold in holds)) or decision.decided_by.value
    if len(order_ids) > 1:
        why += f" (orders {', '.join(order_ids)})"
    return NewAction(
        ticket_id=decision.ticket_id,
        action_type=ActionType.ESCALATION,
        order_id=order_ids[0] if len(order_ids) == 1 else None,
        reason=why,
    )
