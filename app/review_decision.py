"""Decide a human review: check everything again, then store all of it, or nothing.

The reviewer says what to do with each proposal and why. Amounts, items and actions are never
taken from the reviewer. They are calculated from store policy, with the facts as they are now.

"Recording" an action means writing a row to the demo database. No payment provider, courier or
customer is contacted.

This module is not part of the agent. No agent, triage or retrieval module may import it, so a
model cannot decide about its own proposal. The reviewer's name is a note for the audit, not
proof of identity: a login is needed before this is reachable over a network.
"""

import logging
from collections import defaultdict
from collections.abc import Iterable
from datetime import date
from enum import StrEnum
from itertools import combinations
from typing import Annotated, Self

from pydantic import Field, model_validator

from app.agent.actions import records_of
from app.agent.policy_rules import PolicyRequest
from app.database import Database
from app.decision_history import decisions_against
from app.review import OrderView, ProposalView, ReviewView, build_view
from app.schemas import (
    ActionType,
    ManualOutcome,
    NewAction,
    ProposalDecision,
    ReviewClosing,
    ReviewDecision,
    ReviewRecord,
    StrictModel,
    WrittenText,
)

logger = logging.getLogger(__name__)

# --- Models -------------------------------------------------------------------


class SubmittedDecision(StrictModel):
    """What the reviewer says about one proposal. It has no field for an amount or an action."""

    position: int = Field(gt=0)
    decision: ReviewDecision
    outcome: ManualOutcome | None = None  # only if handled manually
    reason: WrittenText
    # Only to approve something that a person decided against before
    reconsiders_review_id: int | None = None
    reconsideration_reason: WrittenText | None = None

    @model_validator(mode="after")
    def check_consistency(self) -> Self:
        if self.decision == ReviewDecision.PENDING:
            raise ValueError("every proposal needs a decision")
        if (self.decision == ReviewDecision.HANDLED_MANUALLY) != (self.outcome is not None):
            raise ValueError("an outcome belongs to a proposal that was handled manually, and only there")
        if (self.reconsiders_review_id is None) != (self.reconsideration_reason is None):
            raise ValueError("reconsidering needs both the number of the earlier review and a reason")
        if self.reconsiders_review_id is not None and self.decision != ReviewDecision.APPROVED:
            raise ValueError("only an approval reconsiders an earlier decision")
        return self


class ReviewSubmission(StrictModel):
    """Everything that a reviewer submits about one review."""

    review_id: int
    reviewer_name: Annotated[WrittenText, Field(max_length=100)]
    fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")  # of the view that the reviewer saw
    decisions: list[SubmittedDecision] = []
    # Only for a review without proposals
    outcome: ManualOutcome | None = None
    reason: WrittenText | None = None

    @model_validator(mode="after")
    def check_decisions(self) -> Self:
        if len({decision.position for decision in self.decisions}) != len(self.decisions):
            raise ValueError("a proposal is decided twice")
        if (self.outcome is None) != (self.reason is None):
            raise ValueError("an outcome needs a reason, and the reverse")
        if bool(self.decisions) == (self.outcome is not None):
            raise ValueError("give a decision for every proposal, or one outcome if there are none")
        return self


class DecisionResult(StrictModel):
    """The closed review. It exists only after everything was saved."""

    view: ReviewView
    already_decided: bool  # True if the same submission had been saved before


class RefusalCode(StrEnum):
    NOT_FOUND = "not_found"
    ALREADY_CLOSED = "already_closed"
    STALE = "stale"  # something changed since the reviewer looked
    WRONG_PROPOSALS = "wrong_proposals"
    BLOCKED = "blocked"
    RECONSIDERATION = "reconsideration"
    CONFLICT = "conflict"
    OVER_ORDER_VALUE = "over_order_value"


class ReviewRefusedError(RuntimeError):
    """The submission was not accepted, and nothing was changed.

    The message contains no text from the customer or a reviewer.
    """

    def __init__(self, code: RefusalCode, message: str):
        super().__init__(message)
        self.code = code


# --- Deciding -----------------------------------------------------------------


def decide_review(
    submission: ReviewSubmission, *, database: Database, today: date
) -> DecisionResult:
    """Carry out what the reviewer submitted: all of it, or nothing.

    Everything happens in one transaction, so nothing can change between the checks and the
    saving, and of several reviewers only the first one decides. The same submission again gives
    the saved result. Any other one raises a ReviewRefusedError.

    A problem with the database raises a DatabaseError. Then nothing was saved either. today
    should be Settings.today.
    """
    review_id = submission.review_id
    try:
        with database.transaction() as tx:
            review = tx.get_review(review_id)
            if review is None:
                raise ReviewRefusedError(RefusalCode.NOT_FOUND, f"There is no review {review_id}.")
            already_decided = review.closed_at is not None
            if already_decided:
                _check_is_the_same(submission, review)
            else:
                view = build_view(review_id, database=tx, today=today)
                tx.close_review(_closing(submission, view))
            result = DecisionResult(
                view=build_view(review_id, database=tx, today=today), already_decided=already_decided
            )
    except ReviewRefusedError as refusal:
        logger.info("Review %s: refused (%s)", review_id, refusal.code.value)
        raise
    # Reached only after the transaction was saved.
    logger.info("Review %s: %s", review_id, "already decided" if already_decided else "decided")
    return result


def _check_is_the_same(submission: ReviewSubmission, review: ReviewRecord) -> None:
    """A double click is harmless. Anybody else must learn that their decision does not count."""
    names = set(SubmittedDecision.model_fields)
    saved = ReviewSubmission.model_construct(
        **{name: getattr(review, name) for name in ReviewSubmission.model_fields if name != "decisions"},
        decisions=[
            SubmittedDecision.model_construct(**{name: getattr(action, name) for name in names})
            for action in review.actions
        ],
    )
    submitted = submission.model_copy(
        update={"decisions": sorted(submission.decisions, key=lambda decision: decision.position)}
    )
    if submitted.model_dump() != saved.model_dump():
        raise ReviewRefusedError(
            RefusalCode.ALREADY_CLOSED,
            f"Review {review.review_id} was already closed with another decision. This one was not saved.",
        )


def _closing(submission: ReviewSubmission, view: ReviewView) -> ReviewClosing:
    """Check the submission against the facts of this moment, and calculate the actions."""
    if submission.fingerprint != view.fingerprint:
        raise ReviewRefusedError(
            RefusalCode.STALE,
            f"Review {submission.review_id} has changed since it was shown. Look at it again.",
        )
    proposals = {proposal.position: proposal for proposal in view.proposals}
    decided = {decision.position for decision in submission.decisions}  # each only once
    if decided != proposals.keys():
        raise ReviewRefusedError(
            RefusalCode.WRONG_PROPOSALS,
            f"Review {submission.review_id} needs exactly one decision for each of its proposals: "
            f"{_numbers(proposals) or 'it has none, so one outcome'}. Given: {_numbers(decided) or 'none'}.",
        )

    orders = {order.order_id: order for order in view.orders}
    approved = []
    for decision in submission.decisions:
        if decision.decision == ReviewDecision.APPROVED:
            proposal = proposals[decision.position]
            _check_blockers(decision, proposal, orders)
            approved.append(proposal)
    _check_together(approved, orders)

    return ReviewClosing(
        **submission.model_dump(exclude={"decisions"}),
        decisions=[
            ProposalDecision(
                **decision.model_dump(),
                actions=_records(view, proposals[decision.position])
                if decision.decision == ReviewDecision.APPROVED
                else [],
            )
            for decision in submission.decisions
        ],
    )


# --- What an approval needs ---------------------------------------------------


def _check_blockers(
    decision: SubmittedDecision, proposal: ProposalView, orders: dict[str, OrderView]
) -> None:
    position = proposal.position
    if final := [b.code.value for b in proposal.blockers if not b.can_be_reconsidered]:
        raise ReviewRefusedError(
            RefusalCode.BLOCKED,
            f"Proposal {position} cannot be approved: {', '.join(dict.fromkeys(final))}.",
        )
    # From here on, the order is known and belongs to the customer. Otherwise there is a blocker.
    earlier = decisions_against(
        orders[proposal.order_id].earlier_decisions, proposal.affected_skus
    )
    latest = max((d.review_id for d in earlier), default=None)
    if decision.reconsiders_review_id != latest:
        raise ReviewRefusedError(
            RefusalCode.RECONSIDERATION,
            f"Proposal {position} can only be approved by reconsidering review {latest}, with its "
            "number and a reason."
            if latest is not None
            else f"There is no earlier decision against proposal {position} to reconsider.",
        )


def _check_together(approved: list[ProposalView], orders: dict[str, OrderView]) -> None:
    """Each may be fine by itself, but not all of them together."""
    for first, second in combinations(approved, 2):
        if first.order_id == second.order_id and (
            set(first.affected_skus) & set(second.affected_skus)
            or ActionType.CANCELLATION in (first.action_type, second.action_type)
        ):
            raise ReviewRefusedError(
                RefusalCode.CONFLICT,
                f"Proposals {first.position} and {second.position} exclude each other. "
                "Approve at most one of them.",
            )

    by_order = defaultdict(list)
    for proposal in approved:
        by_order[proposal.order_id].append(proposal)
    for order_id, proposals in by_order.items():
        order = orders[order_id]
        prices = {item.sku: item.line_total_inr for item in order.facts.items}
        given = [(action.action_type, action.sku, action.amount_inr) for action in order.completed]
        given += [(p.action_type, item.sku, item.amount_inr) for p in proposals for item in p.items]
        # The money returned, and what the replaced goods are worth.
        total = sum(
            prices.get(sku, 0) if kind == ActionType.REPLACEMENT else amount
            for kind, sku, amount in given
        )
        if total > sum(prices.values()):
            raise ReviewRefusedError(
                RefusalCode.OVER_ORDER_VALUE,
                f"With this, {order_id} would get ₹{total:,} in refunds and replacements, more than "
                f"the ₹{sum(prices.values()):,} that it cost.",
            )


def _records(view: ReviewView, proposal: ProposalView) -> list[NewAction]:
    """The actions of an approval, from the policy result of this moment."""
    return records_of(
        view.review.ticket_id,
        PolicyRequest.model_validate(proposal.stored.proposal),
        order_id=proposal.order_id,
        items=proposal.items,
        amount_inr=proposal.amount_inr,
    )


def _numbers(positions: Iterable[int]) -> str:
    return ", ".join(map(str, sorted(positions)))
