"""Tests for what people decided before about an order. Needs no database."""

import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from app import decision_history
from app.decision_history import (
    DecisionScope,
    EarlierDecision,
    decisions_against,
    earlier_decisions,
)
from app.schemas import ReviewRecord

PROJECT = Path(decision_history.__file__).parent.parent
REJECTED = ("rejected", None)
MANUAL = [("handled_manually", outcome) for outcome in ("referred", "no_remedy", "settled_outside")]


def decided(order_id="SS-1056", skus=("LAMP",), decision="rejected", outcome=None):
    return {
        "order_id": order_id,
        "affected_skus": list(skus),
        "proposal": {"note": "SECRET"},
        "decision": decision,
        "outcome": outcome,
        "reason": None if decision == "pending" else "SECRET",
        "reconsiders_review_id": None,
        "reconsideration_reason": None,
        "approved_amount_inr": 0,
        "recorded_action_ids": [],
    }


def review(*actions, review_id=7, protects=("SS-1056",), reason="action_needs_approval", closed=True, outcome=None):
    return ReviewRecord(
        review_id=review_id,
        ticket_id="SECRET",
        opened_because="x",
        evidence_problems=[],
        unmatched_order_ids=[],
        customer_email=None if closed else "secret@example.com",
        ticket_text=None if closed else "SECRET",
        reviewer_name="SECRET" if closed else None,
        closed_at=datetime(2026, 12, 26, tzinfo=UTC) if closed else None,
        fingerprint="x" if closed else None,
        outcome=outcome,
        reason="SECRET" if outcome else None,
        orders=[{"order_id": order_id, "reason": reason} for order_id in protects],
        actions=[action | {"position": n} for n, action in enumerate(actions, 1)],
    )


def facts(found):
    return [(d.review_id, d.position, d.scope, d.skus) for d in found]


def test_decision_about_known_items():
    found = earlier_decisions("SS-1056", [review(decided(skus=["LAMP", "BUDS"]))])
    assert facts(found) == [(7, 1, "items", ["LAMP", "BUDS"])]
    assert (found[0].decision, found[0].outcome) == ("rejected", None)


def test_order_id_may_be_written_differently():
    assert facts(earlier_decisions(" ss-1056", [review(decided())])) == [(7, 1, "items", ["LAMP"])]


def test_known_order_without_items_concerns_the_whole_order():
    assert facts(earlier_decisions("SS-1056", [review(decided(skus=[]))])) == [(7, 1, "whole_order", [])]


def test_decision_about_another_order_is_left_out():
    """The review protected this order too, but the decision was about the other one."""
    both = review(decided("SS-1042", ["SHIRT"]), decided(), protects=["SS-1042", "SS-1056"])
    assert facts(earlier_decisions("SS-1056", [both])) == [(7, 2, "items", ["LAMP"])]
    assert earlier_decisions("SS-1059", [both]) == []


@pytest.mark.parametrize("reason", ["order_unclear", "whole_ticket", "action_needs_approval"])
def test_unclear_order_could_be_any_protected_one(reason):
    unclear = review(decided(None, []), protects=["SS-1042", "SS-1056"], reason=reason)
    for order_id in ("SS-1042", "SS-1056"):
        assert facts(earlier_decisions(order_id, [unclear])) == [(7, 1, "unclear_order", [])]
    assert earlier_decisions("SS-1059", [unclear]) == []


@pytest.mark.parametrize("outcome", ["referred", "no_remedy", "settled_outside"])
def test_review_without_proposals_concerns_its_orders(outcome):
    critical = review(outcome=outcome, reason="whole_ticket")
    [found] = earlier_decisions("SS-1056", [critical])
    assert facts([found]) == [(7, None, "whole_order", [])]
    assert (found.decision, found.outcome) == ("handled_manually", outcome)
    assert earlier_decisions("SS-1042", [critical]) == []


def test_open_review_has_decided_nothing():
    assert earlier_decisions("SS-1056", [review(decided(decision="pending"), closed=False), review(closed=False)]) == []


def test_all_reviews_are_used_in_their_order():
    found = earlier_decisions("SS-1056", (review(decided(), review_id=n) for n in (3, 9, 5)))
    assert [d.review_id for d in found] == [3, 9, 5]


def test_nothing_personal_is_passed_on():
    reviews = [review(decided(), decided("SS-1042", ["SHIRT"]), decided(None, [])), review(outcome="referred")]
    found = earlier_decisions("SS-1056", reviews)
    assert len(found) == 3
    shown = " ".join(repr(d) + str(d) + d.model_dump_json() for d in found)
    assert not any(word in shown for word in ("SECRET", "SS-1042", "SHIRT", "example.com"))


def earlier(decision="rejected", outcome=None, scope="items", skus=("LAMP",), position=1):
    return EarlierDecision(
        review_id=7, position=position, decision=decision, outcome=outcome, scope=scope, skus=list(skus)
    )


@pytest.mark.parametrize("decision, outcome", [REJECTED, *MANUAL])
def test_decision_stands_against_its_items_only(decision, outcome):
    found = earlier(decision, outcome, skus=["LAMP", "BUDS"])
    for skus in (["LAMP"], ["BUDS", "SHIRT"], ("LAMP", "BUDS")):
        assert decisions_against([found], skus) == [found]
    assert decisions_against([found], ["SHIRT"]) == []


@pytest.mark.parametrize("decision, outcome", [REJECTED, *MANUAL])
@pytest.mark.parametrize("scope", ["whole_order", "unclear_order"])
def test_decision_without_known_items_stands_against_every_item(decision, outcome, scope):
    found = earlier(decision, outcome, scope, skus=[])
    assert decisions_against([found], ["SHIRT"]) == [found]


def test_unknown_items_could_be_the_decided_ones():
    assert decisions_against([earlier()], []) == [earlier()]


def test_approval_is_not_against_anything():
    assert decisions_against([earlier("approved"), earlier("approved", scope="whole_order", skus=[])], ["LAMP"]) == []


@pytest.mark.parametrize("changes, expected", [
    ({}, True),
    ({"scope": "whole_order", "skus": []}, True),
    ({"scope": "whole_order", "skus": [], "position": None}, False),
    ({"scope": "unclear_order", "skus": []}, False),
    ({"outcome": "referred"}, False),
    ({"outcome": "no_remedy"}, False),
    ({"decision": "rejected", "outcome": None}, False),
])  # fmt: skip
def test_settled_only_if_it_is_known_what(changes, expected):
    assert earlier(**{"decision": "handled_manually", "outcome": "settled_outside"} | changes).is_settled == expected


def test_module_needs_no_agent_database_or_view():
    """So the executor can use the same rule later, although it must not know the reviews' view."""
    program = "import sys, app.decision_history; print(*sorted(m for m in sys.modules if m.startswith('app')))"
    loaded = subprocess.run(
        [sys.executable, "-B", "-c", program], cwd=PROJECT, capture_output=True, text=True, check=True
    ).stdout.split()  # fmt: skip
    assert set(loaded) <= {"app", "app.decision_history", "app.schemas", "app.business_rules"}
    assert set(DecisionScope) == {"items", "whole_order", "unclear_order"}
