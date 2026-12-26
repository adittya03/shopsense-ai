"""Record what a decided ticket permits: exactly once, or nothing at all.

"Executing" an action means writing a row to the demo database. No payment provider,
courier or customer is contacted. If a person is needed, an escalation is recorded together
with a review, which keeps what that person has to know.

Nothing calls this module by default. The workflow and the command only read, and the agent
does not have this as a tool, so a model cannot start it.
"""

import logging
import re
from datetime import date
from typing import Self

from pydantic import model_validator

from app.agent.actions import ActionPlan, Handling, plan_actions
from app.agent.decisions import ActionProposal, TicketDecision, check_proposals
from app.agent.policy_rules import PolicyRequest, find_customer_order
from app.database import Database
from app.decision_history import earlier_decisions
from app.schemas import (
    ActionRecord,
    Decision,
    ExtractedEntities,
    NewAction,
    NewReview,
    NewReviewAction,
    Order,
    StrictModel,
    Ticket,
    normalize_order_id,
)
from app.triage.entities import clean_entities

logger = logging.getLogger(__name__)


class ExecutionResult(StrictModel):
    """What the database holds for a ticket. It exists only after everything was saved."""

    ticket_id: str
    plan: ActionPlan | None  # None if an earlier run had already recorded this ticket
    records: list[ActionRecord]
    already_recorded: bool

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if any(record.ticket_id != self.ticket_id for record in self.records):
            raise ValueError("every record must belong to this ticket")
        if self.already_recorded:
            if self.plan is not None or not self.records:
                raise ValueError("an earlier run left records, and this run made no plan")
        elif self.plan is None or [_as_planned(record) for record in self.records] != self.plan.records:
            raise ValueError("the records must be exactly the planned ones")
        return self


def execute_decision(
    ticket: Ticket, decision: TicketDecision, *, database: Database, today: date
) -> ExecutionResult:
    """Record what the decision permits, or one escalation if a person is needed.

    Everything happens in one transaction: has this ticket been recorded before, does policy
    still permit the actions, and then the recording, with a review for an escalation. Other
    tickets wait until it ends.

    A ticket that has records keeps them, whatever a later run decides. So a ticket cannot be
    repeated until it gets a "yes".

    If anything fails, nothing is recorded and the error is raised, normally a DatabaseError.
    """
    if decision.ticket_id != ticket.ticket_id:
        raise ValueError(f"The decision is for {decision.ticket_id}, not {ticket.ticket_id}.")

    plan = None
    with database.transaction() as tx:
        records = tx.list_actions(ticket_id=ticket.ticket_id)
        already_recorded = bool(records)
        if not already_recorded:
            orders, unmatched = _read_orders(ticket, decision, tx)
            plan = _plan(ticket, decision, orders, tx, today)
            records = [tx.record_action(record) for record in plan.records]
            if plan.decision == Decision.ESCALATE:
                [escalation] = records
                tx.save_review(_review(escalation, ticket, decision, plan, orders, unmatched))

    # Reached only after the transaction was saved. An error would have left the block above.
    logger.info(
        "Ticket %s: %d record(s)%s",
        ticket.ticket_id,
        len(records),
        ", from an earlier run" if already_recorded else "",
    )
    return ExecutionResult(
        ticket_id=ticket.ticket_id, plan=plan, records=records, already_recorded=already_recorded
    )


def _plan(
    ticket: Ticket, decision: TicketDecision, orders: dict[str, Order], tx: Database, today: date
) -> ActionPlan:
    """Plan the records from what the database says now, inside the transaction."""
    rechecked = check_proposals(
        [
            ActionProposal.model_validate(action.request.model_dump())
            for action in decision.permitted_actions
        ],
        ticket_order_ids=list(orders),
        customer_email=ticket.customer_email,
        database=tx,
        today=today,
    )
    return plan_actions(
        decision,
        orders,
        history=[action for order_id in orders for action in tx.list_actions(order_id=order_id)],
        protected=[order_id for order_id in orders if tx.list_open_reviews(order_id=order_id)],
        decided_before={
            order_id: earlier_decisions(order_id, tx.list_reviews_of_order(order_id))
            for order_id in orders
        },
        rechecked=rechecked,
    )


def _read_orders(
    ticket: Ticket, decision: TicketDecision, tx: Database
) -> tuple[dict[str, Order], list[str]]:
    """Divide the order IDs in the ticket: the customer's own orders, and the other IDs.

    The database decides. An ID that looks right can be unknown or belong to somebody else,
    and both look the same here. Such an ID protects nothing.
    """
    entities = (
        decision.triage.entities
        if decision.triage  # None if triage failed. IDs are then found by their format alone.
        else ExtractedEntities(order_ids=[], products=[], amounts_inr=[], dates=[])
    )
    written = clean_entities(entities, f"{ticket.subject}\n{ticket.body}").order_ids
    found = [find_customer_order(tx, order_id, ticket.customer_email) for order_id in written]
    orders = {order.order_id: order for order in found if order}
    # Triage can mistake a phone number for an order ID. The unmatched IDs are kept after the
    # review closes, so only real order ID formats are.
    unmatched = [
        order_id
        for order_id in written
        if order_id not in orders and re.fullmatch(r"SS-[0-9]{4}", order_id)
    ]
    return orders, unmatched


def _review(
    escalation: ActionRecord,
    ticket: Ticket,
    decision: TicketDecision,
    plan: ActionPlan,
    orders: dict[str, Order],
    unmatched: list[str],
) -> NewReview:
    """Everything a person needs to decide. None of it can be added or changed later."""
    return NewReview(
        review_id=escalation.action_id,
        ticket_id=ticket.ticket_id,
        opened_because="; ".join(plan.holds) or decision.decided_by.value,
        evidence_problems=decision.evidence_problems,
        unmatched_order_ids=unmatched,
        customer_email=ticket.customer_email,
        ticket_text=f"{ticket.subject}\n{ticket.body}",
        orders=plan.orders_to_review,
        # Policy already refuses the other actions, or the customer must answer first.
        actions=[
            _proposed(planned.action.request, orders)
            for planned in plan.actions
            if planned.handling in (Handling.NEEDS_APPROVAL, Handling.RECOMMENDED)
        ],
    )


def _proposed(request: PolicyRequest, orders: dict[str, Order]) -> NewReviewAction:
    """Keep the exact request, but only with an order and items that were verified.

    Policy sends a safety report or payment dispute to a person before checking all of them. The
    text could then be anything that the model wrote, also personal data.
    """
    order = orders.get(normalize_order_id(request.order_id or ""))
    if order is None:
        request = request.model_copy(update={"order_id": None, "items": []})
        return NewReviewAction(proposal=request.model_dump(mode="json"))
    known = [item.sku for item in order.items]
    items = [item for item in request.items if item.sku in known]
    return NewReviewAction(
        order_id=order.order_id,
        # Without particular items, all of the order could be affected.
        affected_skus=[item.sku for item in items] or known,
        proposal=request.model_copy(update={"items": items}).model_dump(mode="json"),
    )


def _as_planned(record: ActionRecord) -> NewAction:
    """The record without what the database added to it."""
    return NewAction(**{name: getattr(record, name) for name in NewAction.model_fields})
