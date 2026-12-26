"""Turn the agent's untrusted draft into a final decision, using fixed rules and no AI.

    DecisionDraft      what the model suggests
    check_proposals    checks every suggested action against store policy
    settle_decision    chooses resolve, escalate or ask_customer
    TicketDecision     the final record

Nothing here performs or records an action. An action that policy allows is only
permitted; a later stage must check it again before performing it.
"""

from datetime import UTC, date, datetime, time
from enum import StrEnum
from typing import Any, Self

from pydantic import Field, model_validator

from app.agent.policy_rules import (
    ClaimReason,
    ItemClaim,
    PolicyRequest,
    PolicyResult,
    PolicyVerdict,
    ReasonCode,
    RemedyType,
    evaluate_request,
    find_customer_order,
)
from app.database import Database
from app.schemas import (
    ActionRecord,
    ActionStatus,
    ActionType,
    Decision,
    Intent,
    Order,
    OrderStatus,
    RetrievedPassage,
    StrictModel,
    TriageResult,
    normalize_order_id,
)

# --- What the model fills in --------------------------------------------------
#
# These are LLM output, so no field has a default (see app/schemas.py). That is why the
# model does not fill in PolicyRequest itself.


class ProposedItem(StrictModel):
    """One item of the order."""

    sku: str = Field(description="The item's SKU, copied from the order.")
    quantity: int | None = Field(
        ge=1, description="How many are affected, or null if the customer did not say."
    )


class ActionProposal(StrictModel):
    """A remedy the customer asks for. Store policy is checked separately."""

    action_type: RemedyType
    order_id: str | None = Field(
        description="Copied from the ticket, or null if the ticket has none. Never guess."
    )
    reason: ClaimReason | None = Field(description="Null if the customer gives no reason.")
    items: list[ProposedItem] = Field(description="Empty if the customer does not say which.")
    meets_return_condition: bool | None = Field(
        description="For unwanted items: is it unused, complete and in its original packaging? "
        "Null if the customer does not say."
    )

    @model_validator(mode="after")
    def check_it_is_a_valid_request(self) -> Self:
        self.to_request()  # applies PolicyRequest's own checks, so they are not repeated here
        return self

    def to_request(self) -> PolicyRequest:
        return PolicyRequest(
            action_type=self.action_type,
            order_id=self.order_id,
            reason=self.reason,
            items=[ItemClaim(sku=item.sku, quantity=item.quantity) for item in self.items],
            meets_return_condition=self.meets_return_condition,
        )


class DecisionDraft(StrictModel):
    """The agent's suggested outcome for a ticket."""

    decision: Decision
    reasoning: str = Field(description="Short internal explanation. Not shown to the customer.")
    proposed_actions: list[ActionProposal] = Field(
        description="Every remedy the customer asks for, or an empty list."
    )
    cited_chunk_ids: list[str] = Field(
        description="chunk_id of every passage that supports the decision."
    )


# --- The final record ---------------------------------------------------------


class CheckedAction(StrictModel):
    """A proposed action and what policy says about it. It has NOT been performed."""

    request: PolicyRequest
    result: PolicyResult
    # An order ID the model used that is not in the ticket. It was never looked up.
    ignored_order_id: str | None = None
    # Fine by itself, but impossible together with an earlier proposal on this ticket.
    conflicts: bool = False


class ToolCall(StrictModel):
    """One use of a tool by the agent."""

    tool: str
    arguments: dict[str, Any]
    outcome: str


class DecisionRule(StrEnum):
    """Why the final decision was made. Listed in the order in which they are applied."""

    CRITICAL_TICKET = "critical_ticket"  # decided before the agent runs
    STEP_FAILED = "step_failed"  # an earlier step failed, so there is no usable draft
    ACTION_NEEDS_REVIEW = "action_needs_review"
    CONFLICTING_ACTIONS = "conflicting_actions"
    AGENT_ESCALATED = "agent_escalated"
    ORDER_ID_OVERLOOKED = "order_id_overlooked"
    INFORMATION_NEEDED = "information_needed"
    AGENT_ASKED = "agent_asked"
    NO_EVIDENCE = "no_evidence"
    RESOLVED = "resolved"


_OUTCOMES = {
    DecisionRule.CRITICAL_TICKET: Decision.ESCALATE,
    DecisionRule.STEP_FAILED: Decision.ESCALATE,
    DecisionRule.ACTION_NEEDS_REVIEW: Decision.ESCALATE,
    DecisionRule.CONFLICTING_ACTIONS: Decision.ESCALATE,
    DecisionRule.AGENT_ESCALATED: Decision.ESCALATE,
    DecisionRule.ORDER_ID_OVERLOOKED: Decision.ESCALATE,
    DecisionRule.INFORMATION_NEEDED: Decision.ASK_CUSTOMER,
    DecisionRule.AGENT_ASKED: Decision.ASK_CUSTOMER,
    DecisionRule.NO_EVIDENCE: Decision.ESCALATE,
    DecisionRule.RESOLVED: Decision.RESOLVE,
}


class TicketDecision(StrictModel):
    """The final decision for one ticket, with everything that supports it."""

    ticket_id: str
    decision: Decision
    decided_by: DecisionRule
    reasoning: str
    triage: TriageResult | None  # None if triage failed
    actions: list[CheckedAction] = []  # checked, NOT performed
    missing: list[str] = []  # what to ask the customer for
    citations: list[RetrievedPassage] = []
    # Every passage that was found for this ticket, also those that the agent did not cite. An
    # answer to the customer uses them again, so that no second search is needed.
    passages: list[RetrievedPassage] = []
    tool_calls: list[ToolCall] = []
    # What is wrong with the investigation of an escalated ticket. It never changes the
    # decision, but a person must not approve an action that rests on weak evidence.
    evidence_problems: list[str] = []

    @property
    def permitted_actions(self) -> list[CheckedAction]:
        """Actions that a later stage may perform, after checking them again.

        Empty unless the ticket is resolved. If any part needs a person or an answer
        from the customer, the whole ticket waits.
        """
        if self.decision != Decision.RESOLVE:
            return []
        return [a for a in self.actions if a.result.verdict == PolicyVerdict.ALLOWED]

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if self.decision != _OUTCOMES[self.decided_by]:
            raise ValueError(f"'{self.decided_by}' does not lead to '{self.decision}'")
        verdicts = {action.result.verdict for action in self.actions}
        must_escalate = PolicyVerdict.NEEDS_REVIEW in verdicts or any(
            action.conflicts for action in self.actions
        )
        if must_escalate and self.decision != Decision.ESCALATE:
            raise ValueError("an action needs a person, so the ticket must be escalated")
        if self.decision == Decision.RESOLVE and (
            PolicyVerdict.NEEDS_INFORMATION in verdicts or self.missing
        ):
            raise ValueError("a ticket cannot be resolved while information is missing")
        if self.evidence_problems and self.decision != Decision.ESCALATE:
            raise ValueError("a ticket with evidence problems must be escalated")
        return self


# --- What the customer wants --------------------------------------------------

# These intents are always about one particular order (see INTENT_DEFINITIONS).
ORDER_QUESTIONS = frozenset({Intent.ORDER_STATUS, Intent.DELIVERY_DELAY})


def all_intents(triage: TriageResult | None) -> set[Intent]:
    """The primary and the secondary intents. Empty if there was no triage."""
    return {triage.primary_intent, *triage.secondary_intents} if triage else set()


# --- Checking the proposed actions --------------------------------------------


def check_proposals(
    proposals: list[ActionProposal],
    *,
    ticket_order_ids: list[str],
    customer_email: str,
    database: Database,
    today: date,
) -> list[CheckedAction]:
    """Check every proposal against store policy, taking them together. Never writes.

    Each proposal is checked as if the allowed ones before it had already been carried
    out. Two refunds that are each within the limit therefore cannot pass it together.

    ticket_order_ids are the IDs found in the ticket's text. Only these are looked up.
    customer_email must come from the Ticket. A DatabaseError is passed on.
    """
    permitted_ids = {normalize_order_id(order_id) for order_id in ticket_order_ids}
    planned: list[ActionRecord] = []  # exists only in memory
    checked = []

    for proposal in _without_repeats(proposals):
        request = proposal.to_request()
        ignored_order_id = None
        if request.order_id and normalize_order_id(request.order_id) not in permitted_ids:
            ignored_order_id = request.order_id
            request = request.model_copy(update={"order_id": None})

        order, history = _read_order(request, customer_email, database)
        planned_here = [a for a in planned if order and a.order_id == order.order_id]
        result = evaluate_request(
            request,
            order=_as_if_carried_out(order, planned_here),
            prior_actions=history + planned_here,
            today=today,
        )

        # If it would be possible without the earlier proposals, they are what blocks it.
        conflicts = False
        if result.verdict == PolicyVerdict.PROHIBITED:
            alone = evaluate_request(request, order=order, prior_actions=history, today=today)
            conflicts = alone.verdict != PolicyVerdict.PROHIBITED

        checked.append(
            CheckedAction(
                request=request,
                result=result,
                ignored_order_id=ignored_order_id,
                conflicts=conflicts,
            )
        )
        if result.verdict == PolicyVerdict.ALLOWED:
            planned += _planned_records(request, result, order, today)
    return checked


def _without_repeats(proposals: list[ActionProposal]) -> list[ActionProposal]:
    """Drop exact copies, so that a proposal listed twice does not conflict with itself."""
    unique = []
    for proposal in proposals:
        if proposal not in unique:
            unique.append(proposal)
    return unique


def _read_order(
    request: PolicyRequest, customer_email: str, database: Database
) -> tuple[Order | None, list[ActionRecord]]:
    if not request.order_id:
        return None, []
    order = find_customer_order(database, request.order_id, customer_email)
    return order, database.list_actions(order_id=order.order_id) if order else []


def _as_if_carried_out(order: Order | None, planned: list[ActionRecord]) -> Order | None:
    """Return the order as it would be after the planned actions. Changes only a copy."""
    if any(action.action_type == ActionType.CANCELLATION for action in planned):
        return order.model_copy(update={"status": OrderStatus.CANCELLED})
    return order


def _planned_records(
    request: PolicyRequest, result: PolicyResult, order: Order, today: date
) -> list[ActionRecord]:
    """Describe an allowed action as the records it would leave in the database."""
    if request.action_type == ActionType.CANCELLATION:
        lines = [(None, result.amount_inr)]  # one record for the whole order
    else:
        lines = [(item.sku, item.amount_inr) for item in result.approved_items]
    return [
        ActionRecord(
            action_id=0,
            ticket_id="planned",
            action_type=request.action_type,
            order_id=order.order_id,
            sku=sku,
            amount_inr=amount,
            reason="planned, not recorded",
            status=ActionStatus.COMPLETED,
            created_at=datetime.combine(today, time(), UTC),
        )
        for sku, amount in lines
    ]


# --- The final decision -------------------------------------------------------


def settle_decision(
    draft: DecisionDraft,
    *,
    checked: list[CheckedAction],
    passages: list[RetrievedPassage],
    orders_found: list[str],
    orders_unmatched: list[str],
) -> tuple[Decision, DecisionRule]:
    """Choose the final decision. The first rule that applies wins.

    checked is the result of check_proposals for this draft. passages are all the passages
    that were retrieved. orders_found and orders_unmatched divide the order IDs in the
    ticket into those that match this customer and those that do not.

    A prohibited action does not decide anything by itself: it stays blocked, and the
    ticket can still be resolved by explaining why.
    """
    rule = _first_rule(draft, checked, passages, orders_found, orders_unmatched)
    return _OUTCOMES[rule], rule


def _first_rule(
    draft: DecisionDraft,
    checked: list[CheckedAction],
    passages: list[RetrievedPassage],
    orders_found: list[str],
    orders_unmatched: list[str],
) -> DecisionRule:
    verdicts = {action.result.verdict for action in checked}

    if PolicyVerdict.NEEDS_REVIEW in verdicts:
        return DecisionRule.ACTION_NEEDS_REVIEW
    if any(action.conflicts for action in checked):
        return DecisionRule.CONFLICTING_ACTIONS
    if draft.decision == Decision.ESCALATE:
        return DecisionRule.AGENT_ESCALATED  # the agent may always involve a person
    if _overlooked_the_order_id(checked, orders_found, orders_unmatched):
        return DecisionRule.ORDER_ID_OVERLOOKED
    if PolicyVerdict.NEEDS_INFORMATION in verdicts or orders_unmatched:
        return DecisionRule.INFORMATION_NEEDED
    if draft.decision == Decision.ASK_CUSTOMER:
        return DecisionRule.AGENT_ASKED
    if not _has_evidence(draft, checked, passages, orders_found):
        return DecisionRule.NO_EVIDENCE
    return DecisionRule.RESOLVED


def find_evidence_rules(
    draft: DecisionDraft,
    *,
    checked: list[CheckedAction],
    passages: list[RetrievedPassage],
    orders_found: list[str],
    orders_unmatched: list[str],
) -> list[DecisionRule]:
    """Every rule about weak evidence that applies, also if an earlier rule decided."""
    rules = []
    if _overlooked_the_order_id(checked, orders_found, orders_unmatched):
        rules.append(DecisionRule.ORDER_ID_OVERLOOKED)
    if not _has_evidence(draft, checked, passages, orders_found):
        rules.append(DecisionRule.NO_EVIDENCE)
    return rules


def _overlooked_the_order_id(
    checked: list[CheckedAction], orders_found: list[str], orders_unmatched: list[str]
) -> bool:
    """True if an action has no usable order ID although the ticket gives exactly one.

    The draft is unreliable, and the customer should not be asked for an ID they gave.
    With several IDs in the ticket, asking which one is reasonable.
    """
    ticket_gives_one = len(orders_found) == 1 and not orders_unmatched
    return ticket_gives_one and any(
        reason.code == ReasonCode.ORDER_ID_MISSING
        for action in checked
        for reason in action.result.reasons
    )


def _has_evidence(
    draft: DecisionDraft,
    checked: list[CheckedAction],
    passages: list[RetrievedPassage],
    orders_found: list[str],
) -> bool:
    """True if the draft rests on a policy result, a found order or a retrieved passage."""
    retrieved = {passage.chunk_id for passage in passages}
    cited = set(draft.cited_chunk_ids)
    if not cited <= retrieved:
        return False  # an invented source makes the whole draft unreliable
    return bool(checked or orders_found or cited)
