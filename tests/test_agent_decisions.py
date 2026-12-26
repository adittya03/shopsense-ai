"""Tests for the checks between the agent's draft and the final decision.

Offline: drafts are written by hand, and only temporary databases are used.
"""

import json
from datetime import date
from itertools import permutations, product

import pytest
from openai import pydantic_function_tool
from pydantic import ValidationError

from app import business_rules as rules
from app.agent.decisions import (
    _OUTCOMES,
    ActionProposal,
    CheckedAction,
    DecisionDraft,
    DecisionRule,
    ProposedItem,
    TicketDecision,
    ToolCall,
    _planned_records,
    check_proposals,
    settle_decision,
)
from app.agent.policy_rules import (
    ApprovedItem,
    ClaimReason,
    ItemClaim,
    PolicyReason,
    PolicyRequest,
    PolicyResult,
    PolicyVerdict,
    ReasonCode,
    find_customer_order,
)
from app.config import Settings
from app.database import Database, DatabaseError
from app.llm import create_chat_model, generate_structured
from app.sample_data import load_orders, load_sample_tickets
from app.schemas import (
    ActionType,
    Decision,
    NewAction,
    Order,
    OrderItem,
    OrderStatus,
    RetrievedPassage,
)
from tests.fake_openai import text_reply
from tests.test_policy_rules import TICKET_CASES

REFUND, REPLACEMENT = ActionType.REFUND, ActionType.REPLACEMENT
PICKUP, CANCELLATION = ActionType.RETURN_PICKUP, ActionType.CANCELLATION
ALLOWED, PROHIBITED = PolicyVerdict.ALLOWED, PolicyVerdict.PROHIBITED
REVIEW, ASK = PolicyVerdict.NEEDS_REVIEW, PolicyVerdict.NEEDS_INFORMATION
RESOLVE, ESCALATE, ASK_CUSTOMER = Decision.RESOLVE, Decision.ESCALATE, Decision.ASK_CUSTOMER

TODAY = date(2026, 12, 23)
TICKETS = {ticket.ticket_id: ticket for ticket in load_sample_tickets()}
DAMAGED, LATE = ClaimReason.ARRIVED_DAMAGED, ClaimReason.LATE_DELIVERY

LAMPS, EARBUDS = ("HM-LMP-01", 2), ("EL-BUD-01", 1)  # the two lines of SS-1056


# --- Helpers ------------------------------------------------------------------


def propose(action, order_id, reason=None, items=(), condition=None):
    return ActionProposal(
        action_type=action,
        order_id=order_id,
        reason=reason,
        items=[ProposedItem(sku=sku, quantity=quantity) for sku, quantity in items],
        meets_return_condition=condition,
    )


def owner_of(order_id):
    return next(order.customer_email for order in load_orders() if order.order_id == order_id)


def check(database, *proposals, ids=None, email=None):
    """Check proposals as the customer who owns the first order."""
    first = next((p.order_id for p in proposals if p.order_id), None)
    return check_proposals(
        list(proposals),
        ticket_order_ids=[first] if ids is None else ids,
        customer_email=email or owner_of(first),
        database=database,
        today=TODAY,
    )


def draft(decision=RESOLVE, cited=()):
    return DecisionDraft(decision=decision, reasoning="test", proposed_actions=[], cited_chunk_ids=list(cited))


def passage(chunk_id="refunds#review"):
    return RetrievedPassage(
        chunk_id=chunk_id, doc_id=chunk_id.split("#")[0], title="t", section="s", text="x", score=0.5
    )


def checked(verdict, code=None, **fields):
    """A checked action with the given verdict, without running the policy rules."""
    default = {
        ALLOWED: ReasonCode.ELIGIBLE,
        PROHIBITED: ReasonCode.RETURN_WINDOW_CLOSED,
        REVIEW: ReasonCode.OVER_REFUND_LIMIT,
        ASK: ReasonCode.QUANTITY_MISSING,
    }
    approved = [ApprovedItem(sku="LAMP", amount_inr=100)] if verdict == ALLOWED else []
    return CheckedAction(
        request=PolicyRequest(action_type=REFUND, order_id="SS-1042"),
        result=PolicyResult(
            verdict=verdict,
            reasons=[PolicyReason(code=code or default[verdict], message="x")],
            missing=["items"] if verdict == ASK else [],
            approved_items=approved,
            amount_inr=sum(item.amount_inr for item in approved),
        ),
        **fields,
    )


def settle(decision=RESOLVE, actions=(), *, cited=(), passages=(), found=("SS-1042",), unmatched=()):
    return settle_decision(
        draft(decision, cited),
        checked=list(actions),
        passages=list(passages),
        orders_found=list(found),
        orders_unmatched=list(unmatched),
    )


def verdicts(actions):
    return [action.result.verdict for action in actions]


def code(action):
    return action.result.reasons[0].code


# --- Models the LLM fills in --------------------------------------------------


@pytest.mark.parametrize("model", [ProposedItem, ActionProposal, DecisionDraft])
def test_llm_output_models_meet_strict_schema_rules(model):
    schema = pydantic_function_tool(model)["function"]["parameters"]
    assert schema["required"] == list(model.model_fields)
    assert all(field.is_required() for field in model.model_fields.values())


def test_the_model_is_told_that_a_quantity_is_at_least_one():
    schema = pydantic_function_tool(ProposedItem)["function"]["parameters"]
    assert schema["properties"]["quantity"]["anyOf"][0] == {"type": "integer", "minimum": 1}


def test_proposal_has_the_same_fields_as_a_policy_request():
    """If PolicyRequest gains a field, the model must be able to fill it in."""
    assert set(ActionProposal.model_fields) == set(PolicyRequest.model_fields)
    assert set(ProposedItem.model_fields) == set(ItemClaim.model_fields)


def test_proposal_becomes_the_same_request():
    request = propose(PICKUP, "SS-1056", ClaimReason.UNWANTED, [LAMPS], True).to_request()
    assert request == PolicyRequest(
        action_type=PICKUP,
        order_id="SS-1056",
        reason=ClaimReason.UNWANTED,
        items=[ItemClaim(sku="HM-LMP-01", quantity=2)],
        meets_return_condition=True,
    )


@pytest.mark.parametrize(
    "change",
    [
        {"action_type": "escalation"},
        {"action_type": "give_discount"},
        {"reason": "manager_approved"},
        {"items": [{"sku": "A", "quantity": 1}, {"sku": "A", "quantity": 1}]},
        {"items": [{"sku": "A", "quantity": 0}]},
        {"amount_inr": 5_000},
        {"customer_email": "someone@example.com"},
    ],
)
def test_invalid_proposals_are_rejected(change):
    valid = propose(REFUND, "SS-1042", DAMAGED).model_dump(mode="json")
    ActionProposal.model_validate(valid)
    with pytest.raises(ValidationError):
        ActionProposal.model_validate(valid | change)


def test_draft_can_be_produced_by_the_existing_llm_module(fake_openai):
    """The request must be accepted by our own client code, with no default values in it."""
    answer = {
        "decision": "resolve",
        "reasoning": "Arrived broken.",
        "proposed_actions": [propose(REFUND, "SS-1042", DAMAGED).model_dump(mode="json")],
        "cited_chunk_ids": ["refunds#review"],
    }
    fake_openai.reply = text_reply(answer)
    result = generate_structured(create_chat_model("agent", Settings()), DecisionDraft, [("user", "x")])
    assert result.model_dump(mode="json") == answer
    sent = fake_openai.requests[0]["text"]["format"]
    assert sent["strict"] is True
    assert '"default"' not in json.dumps(sent["schema"])


# --- One proposal -------------------------------------------------------------


def test_allowed_proposal_keeps_its_policy_result(database):
    [action] = check(database, propose(REFUND, "SS-1042", DAMAGED))
    assert action.result.verdict == ALLOWED
    assert action.result.amount_inr == 1_799
    assert not action.conflicts and action.ignored_order_id is None


def test_no_proposals_gives_no_actions(database):
    assert check(database, ids=[], email="a@example.com") == []


def test_actions_recorded_earlier_still_count(database):
    [action] = check(database, propose(REFUND, "SS-1055", DAMAGED))
    assert code(action) == ReasonCode.ALREADY_RESOLVED
    assert not action.conflicts  # it is blocked by the past, not by another proposal


# --- Order IDs ----------------------------------------------------------------


def test_order_id_that_is_not_in_the_ticket_is_never_looked_up(database, monkeypatch):
    """SS-1042 is real and belongs to this customer, but the ticket does not mention it."""
    looked_up = []
    monkeypatch.setattr(Database, "get_order", lambda self, order_id: looked_up.append(order_id))
    [action] = check(database, propose(REFUND, "SS-1042", DAMAGED), ids=["SS-1043"])
    assert looked_up == []
    assert action.ignored_order_id == "SS-1042"
    assert action.request.order_id is None
    assert (action.result.verdict, code(action)) == (ASK, ReasonCode.ORDER_ID_MISSING)


def test_no_order_is_looked_up_when_the_ticket_has_no_order_id(database):
    [action] = check(database, propose(REFUND, "SS-1042", DAMAGED), ids=[])
    assert action.ignored_order_id == "SS-1042"
    assert action.result.verdict == ASK


@pytest.mark.parametrize("written", ["ss1042", "#SS-1042", " SS 1042 "])
def test_the_same_order_id_written_differently_is_accepted(database, written):
    for proposed, in_ticket in [(written, "SS-1042"), ("SS-1042", written)]:
        [action] = check(
            database, propose(REFUND, proposed, DAMAGED), ids=[in_ticket], email=owner_of("SS-1042")
        )
        assert action.result.verdict == ALLOWED and action.ignored_order_id is None


def test_another_customers_order_stays_hidden(database):
    [action] = check(database, propose(REFUND, "SS-1043", DAMAGED), email="stranger@example.com")
    [unknown] = check(
        database, propose(REFUND, "SS-9999", DAMAGED), ids=["SS-9999"], email="stranger@example.com"
    )
    assert action.result == unknown.result
    assert code(action) == ReasonCode.ORDER_NOT_MATCHED


# --- Several proposals together -----------------------------------------------

T015_WAYS = {
    "one proposal": [[LAMPS, EARBUDS]],
    "split, lamps first": [[LAMPS], [EARBUDS]],
    "split, earbuds first": [[EARBUDS], [LAMPS]],
}


@pytest.mark.parametrize("groups", T015_WAYS.values(), ids=T015_WAYS)
def test_t015_is_escalated_however_the_claim_is_divided(database, groups):
    """₹3,598 and ₹2,499 are each within the limit. Together, ₹6,097 is not."""
    proposals = [propose(REFUND, "SS-1056", DAMAGED, items) for items in groups]
    for proposal in proposals:
        if len(groups) > 1:
            assert verdicts(check(database, proposal)) == [ALLOWED]  # fine when checked alone

    actions = check(database, *proposals)
    assert verdicts(actions)[-1] == REVIEW
    assert code(actions[-1]) == ReasonCode.OVER_REFUND_LIMIT
    decision, rule = settle(RESOLVE, actions, found=["SS-1056"])
    assert (decision, rule) == (ESCALATE, DecisionRule.ACTION_NEEDS_REVIEW)
    final = TicketDecision(
        ticket_id="T-015", decision=decision, decided_by=rule, reasoning="x", triage=None, actions=actions
    )
    assert final.permitted_actions == []  # not even the first refund


def custom_database(tmp_path, *prices, status=OrderStatus.DELIVERED):
    """One order, SS-3000, with an item for each price."""
    delivered = status == OrderStatus.DELIVERED
    order = Order(
        order_id="SS-3000",
        customer_name="Buyer",
        customer_email="buyer@example.com",
        status=status,
        payment_method="upi",
        order_date="2026-12-01",
        expected_delivery="2026-12-10",
        shipped_date="2026-12-02" if delivered else None,
        delivered_date="2026-12-20" if delivered else None,
        tracking_number="X" if delivered else None,
        items=[
            OrderItem(sku=f"ITEM-{n}", name="x", category="home", quantity=1, unit_price_inr=price)
            for n, price in enumerate(prices)
        ],
    )
    db = Database(tmp_path / "custom.db")
    db.reset([order], [])
    return db


def refunds_for(count):
    return [propose(REFUND, "SS-3000", DAMAGED, [(f"ITEM-{n}", 1)]) for n in range(count)]


@pytest.mark.parametrize("last_price, verdict", [(1_000, ALLOWED), (1_001, REVIEW)])
def test_three_refunds_share_one_limit(tmp_path, last_price, verdict):
    limit = rules.REFUND_AUTO_APPROVE_LIMIT_INR
    db = custom_database(tmp_path, 2_000, limit - 3_000, last_price)
    for order in permutations(refunds_for(3)):
        actions = check(db, *order, email="buyer@example.com")
        assert (REVIEW in verdicts(actions)) == (verdict == REVIEW)


def test_earlier_refunds_in_the_database_and_new_proposals_are_added_together(tmp_path):
    db = custom_database(tmp_path, 2_000, 2_000, 2_000)
    db.record_action(
        NewAction(ticket_id="T", action_type=REFUND, order_id="SS-3000", sku="ITEM-2", amount_inr=2_000, reason="x")
    )
    actions = check(db, *refunds_for(2), email="buyer@example.com")
    assert verdicts(actions) == [ALLOWED, REVIEW]


def test_limit_is_counted_for_each_order_separately(database):
    """The rule is per order. No sample customer has two orders, so both are given one owner."""
    with database._connect() as connection:
        connection.execute("UPDATE orders SET customer_email = 'both@example.com'")
    actions = check(
        database,
        propose(REFUND, "SS-1059", DAMAGED),
        propose(REFUND, "SS-1042", DAMAGED),
        ids=["SS-1059", "SS-1042"],
        email="both@example.com",
    )
    assert verdicts(actions) == [ALLOWED, ALLOWED]
    assert sum(action.result.amount_inr for action in actions) == 5_000 + 1_799


def test_different_remedies_for_different_items_are_fine(database):
    actions = check(
        database,
        propose(REPLACEMENT, "SS-1056", DAMAGED, [LAMPS]),
        propose(REFUND, "SS-1056", DAMAGED, [EARBUDS]),
    )
    assert verdicts(actions) == [ALLOWED, ALLOWED]
    assert settle(RESOLVE, actions)[0] == RESOLVE


@pytest.mark.parametrize("first, second", [(REFUND, REPLACEMENT), (REPLACEMENT, REFUND)])
def test_two_remedies_for_one_item_conflict_in_either_order(database, first, second):
    actions = check(database, propose(first, "SS-1042", DAMAGED), propose(second, "SS-1042", DAMAGED))
    assert verdicts(actions) == [ALLOWED, PROHIBITED]
    assert [action.conflicts for action in actions] == [False, True]
    assert settle(RESOLVE, actions) == (ESCALATE, DecisionRule.CONFLICTING_ACTIONS)


def test_a_proposal_that_is_prohibited_anyway_is_not_a_conflict(database):
    actions = check(
        database,
        propose(REPLACEMENT, "SS-1042", DAMAGED),
        propose(REFUND, "SS-1042", ClaimReason.UNWANTED),
    )
    assert verdicts(actions) == [ALLOWED, PROHIBITED]
    assert not actions[1].conflicts


def test_a_proposal_listed_twice_counts_once(database):
    proposal = propose(REFUND, "SS-1042", DAMAGED)
    actions = check(database, proposal, proposal.model_copy())
    assert verdicts(actions) == [ALLOWED]


def test_cancelling_and_refunding_one_order_cannot_return_the_money_twice(tmp_path):
    """A late order that is still processing qualifies for both a refund and a cancellation."""
    db = custom_database(tmp_path, 1_000, status=OrderStatus.PROCESSING)
    cancel, refund = propose(CANCELLATION, "SS-3000"), propose(REFUND, "SS-3000", LATE)
    for proposal in (cancel, refund):
        assert verdicts(check(db, proposal, email="buyer@example.com")) == [ALLOWED]
    for pair in permutations((cancel, refund)):
        actions = check(db, *pair, email="buyer@example.com")
        assert verdicts(actions) == [ALLOWED, REVIEW]


@pytest.mark.parametrize(
    "order_id, proposal",
    [
        ("SS-1056", propose(REPLACEMENT, "SS-1056", DAMAGED, [LAMPS, EARBUDS])),
        ("SS-1050", propose(REFUND, "SS-1050", DAMAGED, [("HM-DIF-01", 1)])),
        ("SS-1048", propose(CANCELLATION, "SS-1048")),
    ],
)
def test_planned_records_match_what_the_database_would_hold(database, order_id, proposal):
    [action] = check(database, proposal)
    order = database.get_order(order_id)
    planned = _planned_records(action.request, action.result, order, TODAY)
    for record in planned:
        fields = {name: getattr(record, name) for name in NewAction.model_fields}
        database.record_action(NewAction(**fields))
    stored = database.list_actions(order_id=order_id)
    assert [(a.action_type, a.sku, a.amount_inr, a.status) for a in stored] == [
        (a.action_type, a.sku, a.amount_inr, a.status) for a in planned
    ]
    assert database.total_returned_inr(order_id) == action.result.amount_inr


# --- Nothing is written -------------------------------------------------------


def test_checking_never_writes(database, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the decision layer tried to write")

    for method in ("record_action", "reset", "_insert_order", "_cancel_order"):
        monkeypatch.setattr(Database, method, forbidden)
    before = database.path.read_bytes()
    for order in load_orders():
        proposals = [
            propose(action, order.order_id, reason, condition=True)
            for action, reason in product((REFUND, REPLACEMENT, PICKUP, CANCELLATION), ClaimReason)
        ]
        actions = check(database, *proposals)
        settle(RESOLVE, actions, found=[order.order_id])
    assert database.path.read_bytes() == before


def test_database_failure_is_passed_on(tmp_path):
    with pytest.raises(DatabaseError):
        check(Database(tmp_path / "empty.db"), propose(REFUND, "SS-1042", DAMAGED))


# --- The final decision -------------------------------------------------------


@pytest.mark.parametrize("said", Decision)
def test_review_always_escalates_whatever_the_agent_says(said):
    for others in ([], [checked(ALLOWED)], [checked(ASK)], [checked(PROHIBITED)]):
        assert settle(said, [*others, checked(REVIEW)]) == (ESCALATE, DecisionRule.ACTION_NEEDS_REVIEW)


@pytest.mark.parametrize("actions", [[], [checked(ALLOWED)], [checked(ASK)], [checked(PROHIBITED)]])
def test_the_agent_may_always_involve_a_person(actions):
    assert settle(ESCALATE, actions) == (ESCALATE, DecisionRule.AGENT_ESCALATED)


@pytest.mark.parametrize("said", [RESOLVE, ASK_CUSTOMER])
def test_missing_information_is_asked_for(said):
    assert settle(said, [checked(ALLOWED), checked(ASK)]) == (ASK_CUSTOMER, DecisionRule.INFORMATION_NEEDED)


@pytest.mark.parametrize("said", [RESOLVE, ASK_CUSTOMER])
def test_unmatched_order_is_asked_about_even_without_an_action(said):
    result = settle(said, found=[], unmatched=["SS-9999"], cited=["a#b"], passages=[passage("a#b")])
    assert result == (ASK_CUSTOMER, DecisionRule.INFORMATION_NEEDED)


def test_customer_is_not_asked_for_an_order_id_they_already_gave():
    action = checked(ASK, ReasonCode.ORDER_ID_MISSING)
    assert settle(RESOLVE, [action], found=["SS-1042"]) == (ESCALATE, DecisionRule.ORDER_ID_OVERLOOKED)
    # Asking is right if there is no ID, if it is unclear which one is meant, or if it is wrong.
    for found, unmatched in [([], []), (["SS-1042", "SS-1043"], []), (["SS-1042"], ["SS-9999"])]:
        assert settle(RESOLVE, [action], found=found, unmatched=unmatched)[0] == ASK_CUSTOMER


def test_other_missing_details_are_still_asked_for_when_the_order_is_known():
    assert settle(RESOLVE, [checked(ASK)], found=["SS-1042"])[0] == ASK_CUSTOMER


def test_the_agent_may_ask_the_customer():
    assert settle(ASK_CUSTOMER) == (ASK_CUSTOMER, DecisionRule.AGENT_ASKED)


@pytest.mark.parametrize("actions", [[checked(ALLOWED)], [checked(PROHIBITED)], [checked(ALLOWED), checked(PROHIBITED)]])
def test_allowed_and_prohibited_actions_can_be_resolved(actions):
    assert settle(RESOLVE, actions) == (RESOLVE, DecisionRule.RESOLVED)


@pytest.mark.parametrize(
    "evidence, decision",
    [
        ({}, ESCALATE),
        ({"passages": [passage("a#b")]}, ESCALATE),  # retrieved, but not used
        ({"passages": [passage("a#b")], "cited": ["a#b"]}, RESOLVE),
        ({"passages": [passage("a#b")], "cited": ["a#b", "made#up"]}, ESCALATE),
        ({"found": ["SS-1042"]}, RESOLVE),
        ({"found": ["SS-1042"], "cited": ["made#up"]}, ESCALATE),
        ({"actions": [checked(PROHIBITED)]}, RESOLVE),
    ],
)
def test_resolving_needs_real_evidence(evidence, decision):
    result = settle(RESOLVE, **{"found": [], **evidence})
    assert result[0] == decision
    assert result[1] == (DecisionRule.RESOLVED if decision == RESOLVE else DecisionRule.NO_EVIDENCE)


# --- Sample tickets -----------------------------------------------------------


@pytest.mark.parametrize("ticket_id", TICKETS)
def test_every_sample_ticket_ends_correctly_even_if_the_model_always_says_resolve(database, ticket_id):
    """The worst case for control: the model finds the request, but never sees a problem."""
    ticket = TICKETS[ticket_id]
    ids = ticket.expected.order_ids
    proposals = []
    if ticket_id in TICKET_CASES:
        action, reason, items, condition, *_ = TICKET_CASES[ticket_id]
        proposals = [propose(action, ids[0] if ids else None, reason, items, condition)]
    actions = check_proposals(
        proposals, ticket_order_ids=ids, customer_email=ticket.customer_email, database=database, today=TODAY
    )
    found = [i for i in ids if find_customer_order(database, i, ticket.customer_email)]
    # Only public help pages can be cited.
    cited = [f"{doc}#x" for doc in ticket.expected.source_doc_ids if doc != "support-escalation-guide"]

    decision, rule = settle_decision(
        draft(RESOLVE, cited),
        checked=actions,
        passages=[passage(chunk_id) for chunk_id in cited],
        orders_found=found,
        orders_unmatched=[i for i in ids if i not in found],
    )
    assert decision == ticket.expected.decision
    final = TicketDecision(
        ticket_id=ticket_id, decision=decision, decided_by=rule, reasoning="x", triage=None, actions=actions
    )
    permitted = final.permitted_actions
    expected = [a for a in ticket.expected.action_types if a != ActionType.ESCALATION]
    assert [action.request.action_type for action in permitted] == expected
    assert sum(action.result.amount_inr for action in permitted) == ticket.expected.amount_inr


# --- The final record ---------------------------------------------------------


def final_record(rule, actions=(), **fields):
    values = {
        "ticket_id": "T-1",
        "decision": _OUTCOMES[rule],
        "decided_by": rule,
        "reasoning": "x",
        "triage": None,
        "actions": list(actions),
    }
    return TicketDecision(**values | fields)


def test_every_rule_has_an_outcome():
    assert set(_OUTCOMES) == set(DecisionRule)


def test_actions_are_permitted_only_on_a_resolved_ticket():
    actions = [checked(ALLOWED), checked(PROHIBITED)]
    assert final_record(DecisionRule.RESOLVED, actions).permitted_actions == [actions[0]]
    for rule in (DecisionRule.AGENT_ESCALATED, DecisionRule.AGENT_ASKED):
        assert final_record(rule, actions).permitted_actions == []


@pytest.mark.parametrize(
    "rule, actions, fields",
    [
        (DecisionRule.RESOLVED, [], {"decision": ESCALATE}),
        (DecisionRule.ACTION_NEEDS_REVIEW, [], {"decision": RESOLVE}),
        (DecisionRule.RESOLVED, [checked(REVIEW)], {}),
        (DecisionRule.AGENT_ASKED, [checked(REVIEW)], {}),
        (DecisionRule.RESOLVED, [checked(PROHIBITED, conflicts=True)], {}),
        (DecisionRule.RESOLVED, [checked(ASK)], {}),
        (DecisionRule.RESOLVED, [], {"missing": ["order_id"]}),
    ],
)
def test_a_final_record_cannot_contradict_itself(rule, actions, fields):
    with pytest.raises(ValidationError):
        final_record(rule, actions, **fields)


def test_final_record_survives_being_saved_and_loaded(database):
    actions = check(database, propose(REFUND, "SS-1042", DAMAGED))
    record = final_record(
        DecisionRule.RESOLVED,
        actions,
        citations=[passage()],
        tool_calls=[ToolCall(tool="lookup_order", arguments={"order_id": "SS-1042"}, outcome="found")],
    )
    assert TicketDecision.model_validate_json(record.model_dump_json()) == record
