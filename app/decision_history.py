"""What people decided before about an order or its items.

Only order IDs, SKUs and stored codes are compared. They cannot change after a review has
closed. Text is never searched.

An EarlierDecision has no field for the reviewer's reason, the customer or other orders. The
customer's email is deleted when a review closes, so nobody can tell later whether an earlier
decision was about the same customer. The original reason stays in the review that it belongs to.

This module only looks at reviews that the caller has read. It reads and writes nothing itself.
"""

from collections.abc import Collection, Iterable
from enum import StrEnum

from app.schemas import (
    ManualOutcome,
    ReviewAction,
    ReviewDecision,
    ReviewRecord,
    StrictModel,
    normalize_order_id,
)


class DecisionScope(StrEnum):
    """What a decision was about, as far as that is known."""

    ITEMS = "items"
    WHOLE_ORDER = "whole_order"
    UNCLEAR_ORDER = "unclear_order"  # it could have been any order that the review protected


class EarlierDecision(StrictModel):
    """What a person decided in a closed review, as far as it matters for one order."""

    review_id: int
    position: int | None  # None if the review had no proposals
    decision: ReviewDecision
    outcome: ManualOutcome | None
    scope: DecisionScope
    skus: list[str]  # only for ITEMS

    @property
    def is_settled(self) -> bool:
        """Settled elsewhere, and it is known what. Otherwise it may have been another item."""
        return (
            self.outcome == ManualOutcome.SETTLED_OUTSIDE
            and self.position is not None
            and self.scope != DecisionScope.UNCLEAR_ORDER
        )


def earlier_decisions(order_id: str, reviews: Iterable[ReviewRecord]) -> list[EarlierDecision]:
    """Return every decision of closed reviews that is, or could be, about this order.

    Pass Database.list_reviews_of_order(), read in the same snapshot or transaction as the
    rest. Call this only for an order that belongs to the sender.
    """
    order_id = normalize_order_id(order_id)
    found = []
    for review in reviews:
        if review.closed_at is None:
            continue
        is_protected = any(order.order_id == order_id for order in review.orders)
        for action in review.actions:
            scope = _scope(action, order_id, is_protected)
            if scope is not None:
                found.append(
                    EarlierDecision(
                        review_id=review.review_id,
                        position=action.position,
                        decision=action.decision,
                        outcome=action.outcome,
                        scope=scope,
                        skus=action.affected_skus,
                    )
                )
        if not review.actions and is_protected:
            found.append(
                EarlierDecision(
                    review_id=review.review_id,
                    position=None,
                    decision=ReviewDecision.HANDLED_MANUALLY,
                    outcome=review.outcome,
                    scope=DecisionScope.WHOLE_ORDER,
                    skus=[],
                )
            )
    return found


def decisions_against(
    decisions: Iterable[EarlierDecision], skus: Collection[str]
) -> list[EarlierDecision]:
    """Return the decisions that stand in the way of ANY remedy for these items.

    The kind of remedy does not matter. Otherwise a rejected refund could return as a
    replacement. Without known items, every decision about the order counts. An approval is
    left out, because its recorded action says more.
    """
    return [
        decision
        for decision in decisions
        if decision.decision != ReviewDecision.APPROVED
        and (decision.scope != DecisionScope.ITEMS or not skus or set(decision.skus) & set(skus))
    ]


def _scope(action: ReviewAction, order_id: str, is_protected: bool) -> DecisionScope | None:
    """None if the action was about another order."""
    if action.order_id is None:
        return DecisionScope.UNCLEAR_ORDER if is_protected else None
    if action.order_id != order_id:
        return None
    return DecisionScope.ITEMS if action.affected_skus else DecisionScope.WHOLE_ORDER
