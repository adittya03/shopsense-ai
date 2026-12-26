"""Decide one ticket: triage, search, investigate, check again, decide.

This connects the existing parts and adds no store policy. The agent's draft is only a
suggestion. Every action in it is checked again here, and fixed rules make the decision.

Nothing is performed or recorded. A permitted action has only been checked, and a later
stage must check it again before performing it.
"""

import logging
from collections.abc import Callable
from datetime import date

from pydantic import ValidationError

from app.agent.agent import SupportAgent, create_support_agent
from app.agent.decisions import (
    ORDER_QUESTIONS,
    ActionProposal,
    CheckedAction,
    DecisionDraft,
    DecisionRule,
    ProposedItem,
    TicketDecision,
    all_intents,
    check_proposals,
    find_evidence_rules,
    settle_decision,
)
from app.agent.policy_rules import (
    ClaimReason,
    PolicyVerdict,
    ReasonCode,
    find_customer_order,
)
from app.agent.tools import CheckPolicyInput, ToolContext
from app.config import Settings, get_settings
from app.database import Database, DatabaseError
from app.llm import LLMError
from app.rag.assistant import ANSWER_TOP_K
from app.rag.ingest import KnowledgeIndexError
from app.rag.multi_question import MultiQuestionRetriever
from app.rag.retriever import Retriever, create_retriever
from app.schemas import (
    ActionType,
    Audience,
    Decision,
    Intent,
    Ticket,
    TriageResult,
    Urgency,
    normalize_order_id,
)
from app.triage import EmptyTicketError, TriageClassifier, create_classifier

logger = logging.getLogger(__name__)

# Failures that can happen while everything works as designed, so a person takes the ticket.
# Any other error is a mistake in our code. It is raised, so that it cannot stay hidden.
OPERATIONAL_FAILURES = (EmptyTicketError, LLMError, KnowledgeIndexError, DatabaseError)

# An evidence problem with a technical cause. app/pipeline.py does not save such a result.
INCOMPLETE_CHECK = "The evidence could not be checked completely."

EXPLANATIONS: dict[DecisionRule, str] = {
    DecisionRule.CRITICAL_TICKET: "Triage marked the ticket as critical, so a person must handle "
    "it. It was not searched or investigated.",
    DecisionRule.STEP_FAILED: "A step failed, so there is no reliable result.",
    DecisionRule.ACTION_NEEDS_REVIEW: "Policy requires a person to review a proposed action.",
    DecisionRule.CONFLICTING_ACTIONS: "The investigation contradicts itself.",
    DecisionRule.AGENT_ESCALATED: "The agent asked for a person.",
    DecisionRule.ORDER_ID_OVERLOOKED: "The ticket gives an order ID, but the agent did not use it.",
    DecisionRule.INFORMATION_NEEDED: "Information is missing that only the customer can give.",
    DecisionRule.AGENT_ASKED: "The agent needs an answer from the customer.",
    DecisionRule.NO_EVIDENCE: "The suggested answer is not supported by enough evidence.",
    DecisionRule.RESOLVED: "Every check passed. Actions have been checked, not performed.",
}

Check = Callable[[list[ActionProposal]], list[CheckedAction]]


class TicketWorkflow:
    """Decides tickets. One instance can be shared, because it keeps no ticket data."""

    def __init__(
        self,
        classifier: TriageClassifier,
        retriever: Retriever | MultiQuestionRetriever,
        agent: SupportAgent,
        database: Database,
        today: date,
    ):
        self._classifier = classifier
        self._retriever = retriever
        self._agent = agent
        self._database = database
        self._today = today

    def decide(self, ticket: Ticket) -> TicketDecision:
        """Decide one ticket. Performs and records nothing.

        An operational failure gives an escalation without any actions. An unexpected error
        is raised.
        """
        triage: TriageResult | None = None
        context: ToolContext | None = None
        step = "triage"
        try:
            triage = self._classifier.classify(ticket)
            if triage.urgency == Urgency.CRITICAL:
                return _record(
                    ticket, Decision.ESCALATE, DecisionRule.CRITICAL_TICKET, triage=triage
                )

            step = "search"
            context = ToolContext.for_ticket(
                ticket,
                triage,
                database=self._database,
                retriever=self._retriever,
                today=self._today,
            )
            context.add_passages(
                self._retriever.search(
                    f"{ticket.subject}\n{ticket.body}", audience=Audience.PUBLIC, top_k=ANSWER_TOP_K
                )
            )

            step = "investigation"
            draft = self._agent.draft(ticket, triage, context)

            step = "policy check"
            return _settle(ticket, triage, context, draft)
        except OPERATIONAL_FAILURES as error:
            # These messages are written by us and contain no ticket text.
            problem = f"Failed step: {step}. {type(error).__name__}: {error}"
            logger.warning("Ticket %s: %s failed (%s)", ticket.ticket_id, step, type(error).__name__)
            return _record(
                ticket,
                Decision.ESCALATE,
                DecisionRule.STEP_FAILED,
                triage=triage,
                context=context,
                detail=problem,
            )


def create_workflow(settings: Settings | None = None) -> TicketWorkflow:
    """Create the workflow from the app's settings.

    Raises ConfigurationError without an API key, or KnowledgeIndexError if the internal
    guide cannot be read.
    """
    settings = settings or get_settings()
    return TicketWorkflow(
        classifier=create_classifier(settings),
        # The same search as the customer assistant, with extra searches for each part.
        retriever=MultiQuestionRetriever(create_retriever(settings)),
        agent=create_support_agent(settings),
        database=Database(settings.database_path),
        today=settings.today,
    )


# --- From draft to decision ---------------------------------------------------


def _settle(
    ticket: Ticket, triage: TriageResult, context: ToolContext, draft: DecisionDraft
) -> TicketDecision:
    def check(proposals: list[ActionProposal]) -> list[CheckedAction]:
        return check_proposals(
            proposals,
            ticket_order_ids=list(context.order_ids),
            customer_email=context.customer_email,
            database=context.database,
            today=context.today,
        )

    checked = check(draft.proposed_actions)
    found = [
        order_id
        for order_id in context.order_ids
        if find_customer_order(context.database, order_id, context.customer_email)
    ]
    unmatched = [order_id for order_id in context.order_ids if order_id not in found]
    decision, rule = settle_decision(
        draft,
        checked=checked,
        passages=context.passages,
        orders_found=found,
        orders_unmatched=unmatched,
    )

    # Extra checks on the investigation itself. They can only turn a decision into an
    # escalation. An escalation is never changed.
    detail = ""
    if decision != Decision.ESCALATE:
        if problem := _find_changed_facts(draft, checked, context, check):
            decision, rule, detail = Decision.ESCALATE, DecisionRule.CONFLICTING_ACTIONS, problem
        elif decision == Decision.RESOLVE and (
            problem := _find_missing_lookup(triage, checked, context, found)
            or _find_missed_request(triage, checked)
        ):
            decision, rule, detail = Decision.ESCALATE, DecisionRule.NO_EVIDENCE, problem

    # Only the first rule decides, so it can hide that the evidence is weak as well. A person
    # who reviews the ticket needs to know. From here on, the decision is final.
    evidence_problems = []
    if decision == Decision.ESCALATE:
        weak = find_evidence_rules(
            draft,
            checked=checked,
            passages=context.passages,
            orders_found=found,
            orders_unmatched=unmatched,
        )
        evidence_problems = [EXPLANATIONS[weak_rule] for weak_rule in weak]
        evidence_problems += _find_investigation_problems(draft, triage, checked, context, found, check)

    return _record(
        ticket,
        decision,
        rule,
        triage=triage,
        context=context,
        detail=detail,
        draft=draft,
        actions=checked,
        orders_unmatched=unmatched,
        evidence_problems=evidence_problems,
    )


def _record(
    ticket: Ticket,
    decision: Decision,
    rule: DecisionRule,
    *,
    triage: TriageResult | None,
    context: ToolContext | None = None,
    detail: str = "",
    draft: DecisionDraft | None = None,
    actions: list[CheckedAction] | None = None,
    orders_unmatched: list[str] | None = None,
    evidence_problems: list[str] | None = None,
) -> TicketDecision:
    """Build the final record. TicketDecision itself rejects a contradictory one."""
    actions = actions or []
    missing = []
    if decision == Decision.ASK_CUSTOMER:
        missing = [name for action in actions for name in action.result.missing]
        missing += ["order_id"] if orders_unmatched else []

    reasoning = " ".join(filter(None, [EXPLANATIONS[rule], detail]))
    if draft:
        reasoning += (
            f"\n\nAgent's comment (untrusted; it suggested '{draft.decision}'): {draft.reasoning}"
        )
    cited = set(draft.cited_chunk_ids) if draft else set()
    logger.info("Ticket %s: %s (%s)", ticket.ticket_id, decision, rule)
    return TicketDecision(
        ticket_id=ticket.ticket_id,
        decision=decision,
        decided_by=rule,
        reasoning=reasoning,
        triage=triage,
        actions=actions,
        missing=list(dict.fromkeys(missing)),
        # Only retrieved passages, and the context accepts only public ones.
        citations=[p for p in context.passages if p.chunk_id in cited] if context else [],
        passages=list(context.passages) if context else [],
        tool_calls=list(context.calls) if context else [],
        evidence_problems=evidence_problems or [],
    )


# --- Extra checks -------------------------------------------------------------
#
# Each returns a short explanation of the problem, or None.

# What must have been checked if triage finds one of these requests: an action, and for a
# damaged or wrong item also a reason that takes the customer's report seriously. The other
# intents are left out, because they can be simple questions ("asks about a refund").
_REMEDIES = {ActionType.REFUND, ActionType.REPLACEMENT}
_CLEAR_REQUESTS: dict[Intent, tuple[set[ActionType], set[ClaimReason] | None]] = {
    Intent.CANCELLATION: ({ActionType.CANCELLATION}, None),
    Intent.DAMAGED_ITEM: (
        _REMEDIES,
        {ClaimReason.ARRIVED_DAMAGED, ClaimReason.FAULTY, ClaimReason.ACCIDENTAL_DAMAGE},
    ),
    Intent.WRONG_ITEM: (_REMEDIES, {ClaimReason.WRONG_ITEM}),
}


def _find_investigation_problems(
    draft: DecisionDraft,
    triage: TriageResult,
    checked: list[CheckedAction],
    context: ToolContext,
    orders_found: list[str],
    check: Check,
) -> list[str]:
    """Run every check below on a ticket that is escalated anyway.

    A failure here must not change the decision. It counts as a problem, because evidence
    that could not be checked must not look like good evidence.
    """
    try:
        problems = [
            _find_changed_facts(draft, checked, context, check),
            _find_missing_lookup(triage, checked, context, orders_found),
            _find_missed_request(triage, checked),
        ]
    except OPERATIONAL_FAILURES as error:
        logger.warning("The evidence could not be checked (%s)", type(error).__name__)
        return [INCOMPLETE_CHECK]
    return [problem for problem in problems if problem]


def _find_missing_lookup(
    triage: TriageResult,
    checked: list[CheckedAction],
    context: ToolContext,
    orders_found: list[str],
) -> str | None:
    """An answer or action about an order needs a successful lookup of that order.

    orders_viewed is filled only when lookup_order returns the customer's own order, so
    naming an order ID is not enough.
    """
    intents = all_intents(triage)
    if not checked and intents == {Intent.GENERAL_ENQUIRY}:
        return None  # a general question may mention an order without being about it
    unseen = [order_id for order_id in orders_found if order_id not in context.orders_viewed]
    if unseen:
        return f"The agent never looked up {', '.join(unseen)}."
    if intents & ORDER_QUESTIONS and not context.orders_viewed:
        return "The customer asks about an order, but no order was looked up."
    return None


def _find_missed_request(triage: TriageResult, checked: list[CheckedAction]) -> str | None:
    """A clear request must have been checked, also if policy then prohibits it."""
    for intent in (triage.primary_intent, *triage.secondary_intents):
        if intent not in _CLEAR_REQUESTS:
            continue
        actions, reasons = _CLEAR_REQUESTS[intent]
        if not any(
            action.request.action_type in actions
            and (reasons is None or action.request.reason in reasons)
            for action in checked
        ):
            return f"Triage found the request '{intent}', but the agent did not have it checked."
    return None


def _find_changed_facts(
    draft: DecisionDraft, checked: list[CheckedAction], context: ToolContext, check: Check
) -> str | None:
    """Detect facts that were changed to make an action allowed, or fit for approval.

    Everything the agent claimed is considered: in any check_policy call, and in the draft.
    For each allowed action the question is: would the same action also be allowed with the
    other reason, quantity or condition that the agent gave for the same item? If so, the
    difference is harmless, such as "faulty" instead of "arrived damaged".

    An action that needs a review is treated alike: with the other facts, it must be allowed
    or need the review for the same reasons.

    The order of the claims does not matter, because tools can run at the same time.
    """
    claims = [*_claims_made_to_tools(context), *draft.proposed_actions]
    for action in checked:
        if action.result.verdict not in (PolicyVerdict.ALLOWED, PolicyVerdict.NEEDS_REVIEW):
            continue
        allowed = ActionProposal.model_validate(action.request.model_dump())
        for claim in claims:
            alternative = _with_facts_of(claim, allowed)
            if alternative is None:
                continue
            [result] = check([alternative])
            if result.result.verdict == PolicyVerdict.ALLOWED:
                continue
            if action.result.verdict == PolicyVerdict.NEEDS_REVIEW:
                if _reason_codes(result) != _reason_codes(action):
                    return (
                        f"The agent gave different sets of facts for the "
                        f"{allowed.action_type.replace('_', ' ')}, and policy treats them differently."
                    )
            else:
                return (
                    f"The {allowed.action_type.replace('_', ' ')} is allowed only with one of the "
                    "different sets of facts that the agent gave for the same item."
                )
    return None


def _reason_codes(action: CheckedAction) -> set[ReasonCode]:
    return {reason.code for reason in action.result.reasons}


def _claims_made_to_tools(context: ToolContext) -> list[ActionProposal]:
    claims = []
    for call in context.calls:
        if call.tool != "check_policy":
            continue
        try:
            claims += CheckPolicyInput.model_validate(call.arguments).proposed_actions
        except ValidationError:
            continue  # the tool rejected this call too, so the agent learned nothing from it
    return claims


def _with_facts_of(claim: ActionProposal, action: ActionProposal) -> ActionProposal | None:
    """Return the action with the claim's facts, or None if the claim is about something else.

    A detail that the claim leaves out is not a contradiction, so the action keeps its own.
    """
    if claim.order_id and normalize_order_id(claim.order_id) != normalize_order_id(
        action.order_id or ""  # a safety report is reviewed even without an order
    ):
        return None
    quantities = {item.sku: item.quantity for item in claim.items}
    if quantities and action.items and not any(item.sku in quantities for item in action.items):
        return None  # about other items of the order

    return action.model_copy(
        update={
            "reason": claim.reason or action.reason,
            "meets_return_condition": action.meets_return_condition
            if claim.meets_return_condition is None
            else claim.meets_return_condition,
            "items": [
                ProposedItem(sku=item.sku, quantity=quantities.get(item.sku) or item.quantity)
                for item in action.items
            ],
        }
    )
