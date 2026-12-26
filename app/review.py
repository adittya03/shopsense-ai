"""Show a human review: what is asked for, the facts, and what stands in the way.

Everything here only reads. A review is built from one snapshot of the database, which SQLite
itself does not allow to write. Deciding belongs to a later step, which must check everything
again in its own transaction and must not rely on what is shown here.

This module is not part of the agent. No agent or workflow module may import it, so a model
can neither read nor influence a review.
"""

import hashlib
import json
import re
import textwrap
import unicodedata
from datetime import date, datetime
from enum import StrEnum
from itertools import combinations
from typing import Self

from pydantic import model_validator

from app import business_rules as rules
from app.agent.actions import find_holds
from app.agent.decisions import ActionProposal, CheckedAction, DecisionRule, check_proposals
from app.agent.policy_rules import (
    ITEM_REMEDIES,
    ApprovedItem,
    PolicyVerdict,
    ReasonCode,
    find_customer_order,
)
from app.database import Database
from app.decision_history import (
    DecisionScope,
    EarlierDecision,
    decisions_against,
    earlier_decisions,
)
from app.schemas import (
    ActionRecord,
    ActionStatus,
    ActionType,
    ManualOutcome,
    Order,
    OrderItem,
    OrderStatus,
    PaymentMethod,
    ProtectedOrder,
    ProtectionReason,
    ReviewAction,
    ReviewRecord,
    Rupees,
    StrictModel,
    normalize_order_id,
)

# These tickets were never investigated, so an empty list of problems does not mean that the
# evidence is good.
_NOT_INVESTIGATED = {DecisionRule.CRITICAL_TICKET, DecisionRule.STEP_FAILED}

# --- Models -------------------------------------------------------------------


class BlockerCode(StrEnum):
    """Why a person must not approve a proposal.

    No reviewer can override these, with one exception: see Blocker.can_be_reconsidered.
    """

    REVIEW_CLOSED = "review_closed"
    EVIDENCE_PROBLEMS = "evidence_problems"
    ORDER_NOT_CONFIRMED = "order_not_confirmed"  # unknown, or not the sender's
    ALREADY_COMPLETED = "already_completed"
    SETTLED_OUTSIDE = "settled_outside"
    PROHIBITED = "prohibited"
    INFORMATION_MISSING = "information_missing"
    OTHER_OBJECTION = "other_objection"  # policy objects to more than the refund limit
    DECIDED_BEFORE = "decided_before"
    DECIDED_IN_NEWER_REVIEW = "decided_in_newer_review"


class Blocker(StrictModel):
    code: BlockerCode
    message: str

    @property
    def can_be_reconsidered(self) -> bool:
        """Only an earlier decision can be, with a new reason. Anything else is final."""
        return self.code == BlockerCode.DECIDED_BEFORE


class ProposalView(StrictModel):
    """One proposed action, checked against the database as it is now."""

    position: int
    action_type: ActionType
    order_id: str | None
    affected_skus: list[str]
    verdict: PolicyVerdict | None  # None if the review is closed
    reason_codes: list[ReasonCode] = []
    policy_messages: list[str] = []
    items: list[ApprovedItem] | None = None  # None if policy calculates no amount
    # Blockers rule an approval out, some only until a person reconsiders. Warnings do not,
    # but the reviewer has to see them.
    blockers: list[Blocker]
    warnings: list[str] = []
    conflicts_with: list[int] = []  # positions of proposals for the same item
    stored: ReviewAction  # as saved, with the decision once there is one

    @property
    def could_be_approved(self) -> bool:
        """Calculated, so that it cannot contradict the blockers. It approves nothing."""
        return not self.blockers

    @property
    def needs_reconsideration(self) -> bool:
        """True if nothing but earlier decisions stands in the way. One final blocker is enough
        to make it False."""
        return bool(self.blockers) and all(b.can_be_reconsidered for b in self.blockers)

    @property
    def amount_inr(self) -> int | None:
        return None if self.items is None else sum(item.amount_inr for item in self.items)

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        """Anything that is not clearly fine must have a blocker."""
        only_limit = set(self.reason_codes) == {ReasonCode.OVER_REFUND_LIMIT}
        fine = self.verdict == PolicyVerdict.ALLOWED or (
            self.verdict == PolicyVerdict.NEEDS_REVIEW and only_limit
        )
        is_final = any(not blocker.can_be_reconsidered for blocker in self.blockers)
        if not is_final and not (fine and self.items and self.order_id):
            raise ValueError("a proposal that policy does not permit needs a blocker that is final")
        return self


class Conflict(StrictModel):
    """Two proposals for the same item. At most one can be approved. None is preferred."""

    positions: tuple[int, int]
    order_id: str
    skus: list[str]


class OrderFacts(StrictModel):
    """What the reviewer sees of the sender's own order. No name or email address."""

    status: OrderStatus
    payment_method: PaymentMethod
    order_date: date
    expected_delivery: date
    shipped_date: date | None
    delivered_date: date | None
    items: list[OrderItem]


class CompletedRemedy(StrictModel):
    """A recorded action, without its reason and ticket number.

    Both can belong to an earlier owner of the order, and nothing stored says whose they are.
    With action_id, the complete record can be found in the actions table.
    """

    action_id: int
    action_type: ActionType
    sku: str | None
    amount_inr: Rupees
    status: ActionStatus


class OrderView(StrictModel):
    order_id: str
    protected_because: ProtectionReason | None  # None if the order is not blocked by this review
    belongs_to_sender: bool | None  # None if the review is closed
    # The rest is empty unless the order belongs to the sender.
    facts: OrderFacts | None = None
    completed: list[CompletedRemedy] = []  # refunds, replacements, pickups and cancellations
    earlier_decisions: list[EarlierDecision] = []
    other_open_reviews: list[int] = []
    returned_inr: Rupees = 0
    proposed_inr: Rupees = 0  # each item once, however often it is claimed
    not_calculated: list[int] = []  # positions of proposals without an amount

    @property
    def together_inr(self) -> int:
        return self.returned_inr + self.proposed_inr

    @property
    def is_over_limit(self) -> bool:
        return self.together_inr > rules.REFUND_AUTO_APPROVE_LIMIT_INR


class ShownReview(StrictModel):
    """A review without the customer's email address.

    Every field is listed. So a personal field that is added to ReviewRecord later does not
    appear here by itself.
    """

    review_id: int
    ticket_id: str
    opened_because: str
    evidence_problems: list[str]
    unmatched_order_ids: list[str]
    ticket_text: str | None  # None once closed
    reviewer_name: str | None  # as entered, not proof of identity
    closed_at: datetime | None
    fingerprint: str | None
    outcome: ManualOutcome | None
    reason: str | None  # of this review itself, never of another one
    orders: list[ProtectedOrder]
    actions: list[ReviewAction]


class ReviewView(StrictModel):
    """Everything to show about one review. Nothing in it is a decision."""

    review: ShownReview
    was_investigated: bool
    orders: list[OrderView]
    proposals: list[ProposalView]
    conflicts: list[Conflict]
    # Identifies the facts above. Nothing uses it yet. For a closed review it is the one
    # that was saved.
    fingerprint: str | None


class ReviewSummary(StrictModel):
    review_id: int
    ticket_id: str
    opened_at: datetime
    opened_because: str
    order_ids: list[str]
    proposals: int
    evidence_problems: int


class ReviewList(StrictModel):
    open_reviews: list[ReviewSummary]
    # From before reviews existed. They still need a person.
    escalations_without_review: list[ActionRecord]


# --- Public functions ---------------------------------------------------------


def list_reviews(database: Database) -> ReviewList:
    """List what waits for a person, oldest first. Never writes."""
    with database.snapshot() as snapshot:
        opened_at = {action.action_id: action.created_at for action in snapshot.list_actions()}
        return ReviewList(
            open_reviews=[
                ReviewSummary(
                    review_id=review.review_id,
                    ticket_id=review.ticket_id,
                    opened_at=opened_at[review.review_id],
                    opened_because=review.opened_because,
                    order_ids=[order.order_id for order in review.orders],
                    proposals=len(review.actions),
                    evidence_problems=len(review.evidence_problems),
                )
                for review in snapshot.list_open_reviews()
            ],
            escalations_without_review=snapshot.list_escalations_without_review(),
        )


def show_review(review_id: int, *, database: Database, today: date) -> ReviewView | None:
    """Show a review with the facts as they are now, or None if it does not exist.

    Never writes. All facts come from one snapshot. today should be Settings.today.
    """
    return build_view(review_id, database=database, today=today)


def build_view(review_id: int, *, database: Database, today: date) -> ReviewView | None:
    """Build the view of a review, or None if it does not exist.

    With a normal database, all facts come from one read-only snapshot. With the object of an
    open transaction, they come from that transaction, including what it has not saved yet.
    Then nothing can change between this view and the rest of the transaction.
    """
    with database.snapshot() as snapshot:
        review = snapshot.get_review(review_id)
        if review is None:
            return None
        return _closed_view(review) if review.closed_at else _open_view(review, snapshot, today)


# --- Building the view --------------------------------------------------------


def _open_view(review: ReviewRecord, snapshot: Database, today: date) -> ReviewView:
    order_ids = _order_ids(review)
    owned = {
        order_id: order
        for order_id in order_ids
        if (order := find_customer_order(snapshot, order_id, review.customer_email))
    }
    history = {
        order_id: [
            action
            for action in snapshot.list_actions(order_id=order_id)
            if action.action_type != ActionType.ESCALATION
        ]
        for order_id in owned
    }
    others = {
        order_id: [r for r in snapshot.list_reviews_of_order(order_id) if r.review_id != review.review_id]
        for order_id in owned
    }
    checked = {action.position: _check(action, review, snapshot, today) for action in review.actions}
    holds = _holds(checked, owned, history)
    conflicts = _find_conflicts(review.actions)
    earlier = {order_id: earlier_decisions(order_id, others[order_id]) for order_id in owned}

    proposals = []
    for action in review.actions:
        order_id = action.order_id if action.order_id in owned else None
        result = checked[action.position].result
        decided = decisions_against(earlier.get(order_id, []), action.affected_skus)
        proposals.append(
            ProposalView(
                position=action.position,
                action_type=checked[action.position].request.action_type,
                order_id=action.order_id,
                affected_skus=action.affected_skus,
                verdict=result.verdict,
                reason_codes=[reason.code for reason in result.reasons],
                policy_messages=[reason.message for reason in result.reasons],
                items=result.approved_items or result.approvable_items or None,
                blockers=_find_blockers(
                    checked[action.position], action, review, order_id, history.get(order_id, []), decided
                ),
                warnings=holds.get(action.position, []),
                conflicts_with=[
                    other
                    for conflict in conflicts
                    if action.position in conflict.positions
                    for other in conflict.positions
                    if other != action.position
                ],
                stored=action,
            )
        )

    protected = {order.order_id: order.reason for order in review.orders}
    orders = [
        _order_view(
            order_id,
            protected.get(order_id),
            owned.get(order_id),
            history.get(order_id, []),
            earlier.get(order_id, []),
            [r.review_id for r in others.get(order_id, []) if r.closed_at is None],
            [p for p in proposals if p.order_id == order_id],
        )
        for order_id in order_ids
    ]
    return ReviewView(
        review=_without_email(review),
        was_investigated=review.opened_because not in _NOT_INVESTIGATED,
        orders=orders,
        proposals=proposals,
        conflicts=conflicts,
        fingerprint=_fingerprint(review, orders, proposals),
    )


def _closed_view(review: ReviewRecord) -> ReviewView:
    """Only what was saved. Without the sender's email, ownership cannot be checked again."""
    protected = {order.order_id: order.reason for order in review.orders}
    closed = Blocker(code=BlockerCode.REVIEW_CLOSED, message="The review is closed.")
    return ReviewView(
        review=_without_email(review),
        was_investigated=review.opened_because not in _NOT_INVESTIGATED,
        orders=[
            OrderView(order_id=i, protected_because=protected.get(i), belongs_to_sender=None)
            for i in _order_ids(review)
        ],
        proposals=[
            ProposalView(
                position=action.position,
                action_type=action.proposal["action_type"],
                order_id=action.order_id,
                affected_skus=action.affected_skus,
                verdict=None,
                blockers=[closed],
                stored=action,
            )
            for action in review.actions
        ],
        conflicts=_find_conflicts(review.actions),
        fingerprint=review.fingerprint,
    )


def _without_email(review: ReviewRecord) -> ShownReview:
    """The customer may also have written the address in the message, so it is replaced there."""
    shown = {name: getattr(review, name) for name in ShownReview.model_fields}
    if review.customer_email and review.ticket_text:
        address = re.compile(re.escape(review.customer_email), re.IGNORECASE)
        shown["ticket_text"] = address.sub("[sender's email]", review.ticket_text)
    return ShownReview(**shown)


def _order_ids(review: ReviewRecord) -> list[str]:
    """Protected orders first, then orders that are only proposed for."""
    ids = [order.order_id for order in review.orders] + [a.order_id for a in review.actions]
    return list(dict.fromkeys(order_id for order_id in ids if order_id))


def _check(
    action: ReviewAction, review: ReviewRecord, snapshot: Database, today: date
) -> CheckedAction:
    """Check one proposal by itself. The totals of an order show what they come to together."""
    [checked] = check_proposals(
        [ActionProposal.model_validate(action.proposal)],
        ticket_order_ids=[action.order_id] if action.order_id else [],
        customer_email=review.customer_email,
        database=snapshot,
        today=today,
    )
    return checked


def _holds(
    checked: dict[int, CheckedAction], owned: dict[str, Order], history: dict[str, list[ActionRecord]]
) -> dict[int, list[str]]:
    """The reasons for which the executor would have held an action, by position.

    Other open reviews are left out. They are listed with the order.
    """
    possible = {
        position: action
        for position, action in checked.items()
        if (action.result.approved_items or action.result.approvable_items)
        and normalize_order_id(action.request.order_id or "") in owned
    }
    earlier = [action for actions in history.values() for action in actions]
    found: dict[int, list[str]] = {}
    for hold in find_holds(list(possible.values()), owned, earlier, ()):
        [position] = [p for p, action in possible.items() if action is hold.action]
        found.setdefault(position, []).append(hold.reason)
    return found


def _find_conflicts(actions: list[ReviewAction]) -> list[Conflict]:
    """Compare the items. Policy reports a conflict only if the first proposal is allowed."""
    return [
        Conflict(
            positions=(first.position, second.position),
            order_id=first.order_id,
            skus=[sku for sku in first.affected_skus if sku in second.affected_skus],
        )
        for first, second in combinations(actions, 2)
        if first.order_id
        and first.order_id == second.order_id
        and set(first.affected_skus) & set(second.affected_skus)
    ]


# --- What stands in the way ---------------------------------------------------


def _find_blockers(
    checked: CheckedAction,
    action: ReviewAction,
    review: ReviewRecord,
    order_id: str | None,
    history: list[ActionRecord],
    decided: list[EarlierDecision],
) -> list[Blocker]:
    """Every reason, not only the first. order_id is None unless the order is the sender's."""
    result = checked.result
    found = []

    def block(code: BlockerCode, message: str) -> None:
        blocker = Blocker(code=code, message=message)
        if blocker not in found:  # a review can decide twice about an item
            found.append(blocker)

    if review.evidence_problems:
        block(BlockerCode.EVIDENCE_PROBLEMS, "The evidence of this review has problems.")
    if order_id is None:
        block(BlockerCode.ORDER_NOT_CONFIRMED, "It is not confirmed that this is the sender's order.")
    if _has_completed_remedy(checked.request.action_type, action, history):
        block(BlockerCode.ALREADY_COMPLETED, "The item or order already has a completed remedy.")
    for earlier in decided:
        is_newer = earlier.review_id > review.review_id
        if earlier.is_settled:
            block(BlockerCode.SETTLED_OUTSIDE, _describe_earlier(earlier))
        if is_newer:  # the database cannot link it either
            block(
                BlockerCode.DECIDED_IN_NEWER_REVIEW,
                f"{_describe_earlier(earlier)} It is newer than this review, so only a new "
                "ticket can lead to another decision.",
            )
        if not earlier.is_settled and not is_newer:
            block(BlockerCode.DECIDED_BEFORE, _describe_earlier(earlier))
    # Permitted is only what is listed here, so a new verdict or reason is blocked by itself.
    if result.verdict == PolicyVerdict.PROHIBITED:
        block(BlockerCode.PROHIBITED, "Policy prohibits this.")
    elif result.verdict == PolicyVerdict.NEEDS_INFORMATION:
        block(BlockerCode.INFORMATION_MISSING, "The customer must give more information first.")
    elif result.verdict != PolicyVerdict.ALLOWED and not result.approvable_items:
        block(
            BlockerCode.OTHER_OBJECTION,
            "Policy objects to more than the refund limit, so this can only be handled manually.",
        )
    return found


def _has_completed_remedy(
    action_type: ActionType, action: ReviewAction, history: list[ActionRecord]
) -> bool:
    """Checked apart from policy, which asks for a person in some of these cases.

    The database refuses a second remedy for an item, but not a cancellation of an order that
    already has a refund, or the reverse.
    """
    if action_type == ActionType.CANCELLATION:
        return bool(history)
    return any(
        earlier.action_type == ActionType.CANCELLATION
        or (earlier.action_type in ITEM_REMEDIES and earlier.sku in action.affected_skus)
        for earlier in history
    )


def _describe_earlier(earlier: EarlierDecision) -> str:
    """A fixed sentence for each category. The reviewer's own words are never repeated here."""
    what = {
        DecisionScope.ITEMS: "this item",
        DecisionScope.WHOLE_ORDER: "this order",
        DecisionScope.UNCLEAR_ORDER: "a request that could concern this order",
    }[earlier.scope]
    decided = {
        None: f"rejected {what}",
        ManualOutcome.REFERRED: f"referred {what} to a specialist",
        ManualOutcome.NO_REMEDY: f"gave no remedy for {what}",
        ManualOutcome.SETTLED_OUTSIDE: f"says that {what} was settled outside the system",
    }[earlier.outcome]
    number = earlier.review_id
    return f"Review {number} {decided}. The original reason is in review {number}."


# --- Orders and amounts -------------------------------------------------------


def _order_view(
    order_id: str,
    protected_because: ProtectionReason | None,
    order: Order | None,
    completed: list[ActionRecord],
    earlier: list[EarlierDecision],
    other_open_reviews: list[int],
    proposals: list[ProposalView],
) -> OrderView:
    if order is None:  # show nothing about somebody else's order
        return OrderView(
            order_id=order_id, protected_because=protected_because, belongs_to_sender=False
        )
    return OrderView(
        order_id=order_id,
        protected_because=protected_because,
        belongs_to_sender=True,
        facts=OrderFacts(**{name: getattr(order, name) for name in OrderFacts.model_fields}),
        completed=[
            CompletedRemedy(**{name: getattr(action, name) for name in CompletedRemedy.model_fields})
            for action in completed
        ],
        earlier_decisions=earlier,
        other_open_reviews=other_open_reviews,
        returned_inr=sum(action.amount_inr for action in completed),
        proposed_inr=_proposed_inr(proposals),
        not_calculated=[p.position for p in proposals if p.items is None],
    )


def _proposed_inr(proposals: list[ProposalView]) -> int:
    """Count each item once, because only one of its claims can be approved."""
    highest: dict[str, int] = {}
    for proposal in proposals:
        for item in proposal.items or []:
            highest[item.sku] = max(highest.get(item.sku, 0), item.amount_inr)
    return sum(highest.values())


# --- Fingerprint --------------------------------------------------------------


def _fingerprint(
    review: ReviewRecord, orders: list[OrderView], proposals: list[ProposalView]
) -> str:
    """Identify the facts that a decision would rest on.

    Only codes, numbers and stored values are used, in a fixed order. Sentences are left out,
    because they may be reworded or count days. So are other open reviews: otherwise somebody
    could keep a review from being decided by sending more tickets.
    """
    facts = {
        "review": [review.review_id, review.ticket_id],
        "evidence_problems": sorted(review.evidence_problems),
        "unmatched": sorted(review.unmatched_order_ids),
        "protected": sorted([order.order_id, order.reason] for order in review.orders),
        "limit": rules.REFUND_AUTO_APPROVE_LIMIT_INR,
        "proposals": [
            {
                "position": proposal.position,
                "order_id": proposal.order_id,
                "skus": sorted(proposal.affected_skus),
                "request": proposal.stored.proposal,
                "verdict": proposal.verdict,
                "reasons": sorted(proposal.reason_codes),
                "amounts": sorted([item.sku, item.amount_inr] for item in proposal.items or []),
                "blockers": sorted({blocker.code for blocker in proposal.blockers}),
            }
            for proposal in sorted(proposals, key=lambda p: p.position)
        ],
        "orders": [
            {
                "order_id": order.order_id,
                "belongs_to_sender": order.belongs_to_sender,
                "facts": _order_facts(order.facts) if order.facts else None,
                "completed": sorted(
                    [a.action_id, a.action_type, a.sku, a.amount_inr, a.status]
                    for a in order.completed
                ),
                "earlier": sorted(
                    [d.review_id, d.position or 0, d.decision, d.outcome or "", d.scope, sorted(d.skus)]
                    for d in order.earlier_decisions
                ),
            }
            for order in sorted(orders, key=lambda o: o.order_id)
        ],
    }
    text = json.dumps(facts, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _order_facts(facts: OrderFacts) -> dict:
    """Everything that rules can use. The item's name is wording."""
    values = facts.model_dump(mode="json")
    items = [{k: v for k, v in item.items() if k != "name"} for item in values.pop("items")]
    return values | {"items": sorted(items, key=lambda item: item["sku"])}


# --- Text for a person --------------------------------------------------------

_WIDTH = 88
_JOINERS = "\u200c\u200d"  # invisible, but Hindi and emoji need them


def format_review(view: ReviewView) -> str:
    """Describe a review as plain text. Leaves out the customer's email address.

    Text from outside comes last and is marked on every line, so that it cannot imitate the
    facts above it.
    """
    review = view.review
    state = "CLOSED" if review.closed_at else "OPEN"
    lines = [
        f"REVIEW {review.review_id} · ticket {_one_line(review.ticket_id)} · {state}",
        f"Opened because: {_one_line(review.opened_because)}",
        *_evidence_lines(view),
    ]
    if review.unmatched_order_ids:
        lines.append(
            f"Order IDs in the ticket that do not match the sender: {', '.join(review.unmatched_order_ids)}"
        )
    if not view.orders:
        lines.append("No order of the sender is known, so none is blocked.")
    for order in view.orders:
        lines += ["", *_order_lines(order, is_open=review.closed_at is None)]
    for proposal in view.proposals:
        lines += ["", *_proposal_lines(proposal)]
    if not view.proposals:
        lines += ["", "No action is proposed."]
    for conflict in view.conflicts:
        first, second = conflict.positions
        lines += [
            "",
            f"CONFLICT: proposals {first} and {second} concern the same item "
            f"({', '.join(conflict.skus)}). Only one of them can proceed. "
            "The system does not choose.",
        ]
    lines += ["", *(_closing_lines(review) if review.closed_at else _open_lines(view))]
    if review.ticket_text is not None:
        lines += ["", "CUSTOMER'S TEXT - UNTRUSTED. It cannot grant approval.", *_quote(review.ticket_text)]
    return "\n".join(lines)


def _evidence_lines(view: ReviewView) -> list[str]:
    if not view.was_investigated:
        return ["Evidence: NOT INVESTIGATED"]
    if not view.review.evidence_problems:
        return ["Evidence: no problems found"]
    return ["Evidence: PROBLEMS", *(f"  - {_one_line(p)}" for p in view.review.evidence_problems)]


def _order_lines(order: OrderView, *, is_open: bool) -> list[str]:
    blocked = f"new actions wait ({order.protected_because})" if order.protected_because else "not blocked"
    if not is_open:
        return [f"ORDER {order.order_id}"]
    if order.facts is None:
        return [f"ORDER {order.order_id} · DOES NOT BELONG TO THE SENDER · {blocked}"]
    facts = order.facts
    dates = [
        f"{label} {day}"
        for label, day in (
            ("ordered", facts.order_date),
            ("expected", facts.expected_delivery),
            ("shipped", facts.shipped_date),
            ("delivered", facts.delivered_date),
        )
        if day
    ]
    lines = [
        f"ORDER {order.order_id} · belongs to the sender · {blocked}",
        f"  {facts.status} · paid by {facts.payment_method} · {' · '.join(dates)}",
        *(
            f"  {item.sku}  {_one_line(item.name)}  {item.quantity} x ₹{item.unit_price_inr:,}"
            f" = ₹{item.line_total_inr:,}"
            for item in facts.items
        ),
        f"  Previously returned:     ₹{order.returned_inr:,}",
        f"  Proposed in this review: ₹{order.proposed_inr:,}",
        f"  Together:                ₹{order.together_inr:,}"
        + (f"  ABOVE the ₹{rules.REFUND_AUTO_APPROVE_LIMIT_INR:,} limit" if order.is_over_limit else ""),
    ]
    if order.not_calculated:
        lines.append(f"  Without an amount: proposal {', '.join(map(str, order.not_calculated))}")
    lines += [
        f"  Completed: {a.action_type} {a.sku or 'whole order'} ₹{a.amount_inr:,} (action {a.action_id})"
        for a in order.completed
    ]
    lines += [
        f"  Earlier review {d.review_id}: {', '.join(d.skus) or d.scope.replace('_', ' ')}: {_category(d)}"
        for d in order.earlier_decisions
    ]
    if order.other_open_reviews:
        lines.append(f"  Also in open review {', '.join(map(str, order.other_open_reviews))}")
    return lines


def _proposal_lines(proposal: ProposalView) -> list[str]:
    amount = "amount not calculated" if proposal.amount_inr is None else f"₹{proposal.amount_inr:,}"
    about = ", ".join(proposal.affected_skus) or "no known item"
    title = f"PROPOSAL {proposal.position} · {proposal.action_type} · {proposal.order_id or 'no known order'}"
    if proposal.verdict is None:
        return [f"{title} · {about}", *_stored_decision_lines(proposal.stored)]
    lines = [
        f"{title} · {about} · {amount}",
        f"  Policy: {proposal.verdict} ({', '.join(dict.fromkeys(proposal.reason_codes))})",
        # The limit is left out, because its sentence counts this proposal alone. The totals of
        # the order count all of them.
        *(
            f"    {_one_line(message)}"
            for code, message in zip(proposal.reason_codes, proposal.policy_messages, strict=True)
            if code not in (ReasonCode.ELIGIBLE, ReasonCode.OVER_REFUND_LIMIT)
        ),
    ]
    final = [blocker.message for blocker in proposal.blockers if not blocker.can_be_reconsidered]
    earlier = [blocker.message for blocker in proposal.blockers if blocker.can_be_reconsidered]
    if final:
        lines += ["  CANNOT BE APPROVED:", *(f"    x {message}" for message in final)]
    if earlier:
        # Beside a final blocker, nothing may suggest that reconsidering would help.
        lines.append("  Decided before:" if final else "  NOT WITHOUT RECONSIDERATION:")
        lines += [f"    ! {message}" for message in earlier]
    if proposal.could_be_approved:
        lines.append("  A person could approve this.")
    warnings = [
        *proposal.warnings,
        *(f"Conflicts with proposal {other}. Only one can proceed." for other in proposal.conflicts_with),
    ]
    if warnings:
        lines.append("  Warnings:")
        lines += [f"    ! {_one_line(warning)}" for warning in warnings]
    return lines


def _open_lines(view: ReviewView) -> list[str]:
    return ["Nothing has been approved or performed.", f"Fingerprint: {view.fingerprint}"]


def _closing_lines(review: ShownReview) -> list[str]:
    lines = [
        f"Closed on {review.closed_at:%Y-%m-%d %H:%M} under the name {_one_line(review.reviewer_name)}"
        " (as entered, not proof of identity)."
    ]
    if review.outcome:
        lines.append(f"Outcome: {review.outcome}: {_one_line(review.reason)}")
    return [*lines, f"Fingerprint: {review.fingerprint}"]


def _stored_decision_lines(action: ReviewAction) -> list[str]:
    """The decision of the closed review that is shown, with its original words."""
    lines = [f"  {_category(action)}" + (f": {_one_line(action.reason)}" if action.reason else "")]
    if action.recorded_action_ids:
        numbers = ", ".join(map(str, action.recorded_action_ids))
        lines.append(f"  Approved: ₹{action.approved_amount_inr:,} · recorded as action {numbers}")
    if action.reconsiders_review_id is not None:
        lines.append(
            f"  Reconsidered review {action.reconsiders_review_id}: "
            f"{_one_line(action.reconsideration_reason)}"
        )
    return lines


def _category(decided: EarlierDecision | ReviewAction) -> str:
    return f"{decided.decision}, {decided.outcome}" if decided.outcome else str(decided.decision)


def _quote(text: str) -> list[str]:
    """Mark every line. Long lines are divided, so that a terminal does not wrap them unmarked."""
    lines = []
    for line in _visible(text).split("\n"):
        parts = textwrap.wrap(line, _WIDTH, drop_whitespace=False, replace_whitespace=False)
        lines += [f"  | {part}" for part in parts or [""]]
    return lines


def _one_line(text: str) -> str:
    return " ".join(_visible(text).split())


def _visible(text: str) -> str:
    """Show control characters instead of obeying them.

    A terminal would clear the screen, change colors or reverse the direction of the text.
    """
    for line_break in ("\r\n", "\r", "\u2028", "\u2029"):
        text = text.replace(line_break, "\n")
    return "".join(
        char
        if char == "\n" or char in _JOINERS or not unicodedata.category(char).startswith("C")
        else " " if char == "\t" else f"<U+{ord(char):04X}>"
        for char in text
    )
