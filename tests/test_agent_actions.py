"""Tests for the action plan: what may be recorded, and what must wait.

Offline: decisions come from the real workflow with a fake classifier and agent, on
temporary databases.
"""

from collections import Counter

import pytest
from pydantic import ValidationError

from app import business_rules as rules
from app.agent import actions as actions_module
from app.agent.actions import ActionPlan, Handling, PlannedAction, plan_actions
from app.agent.decisions import _planned_records
from app.agent.policy_rules import find_customer_order
from app.agent.workflow import TicketWorkflow
from app.database import Database
from app.decision_history import EarlierDecision
from app.llm import LLMUnavailableError
from app.schemas import ActionStatus, ActionType, Decision, NewAction
from tests.test_agent_decisions import custom_database
from tests.test_agent_tools import ORDERS, TICKETS, TODAY, FakeRetriever, passage, proposal, ticket_about
from tests.test_agent_workflow import FakeAgent, FakeClassifier, checks, looks_up, request_in, triaged

LIMIT = rules.REFUND_AUTO_APPROVE_LIMIT_INR
PERMITTED, RECOMMENDED, WAITING = Handling.PERMITTED, Handling.RECOMMENDED, Handling.WAITING
NEEDS_APPROVAL, PROHIBITED = Handling.NEEDS_APPROVAL, Handling.PROHIBITED
RESOLVE, ESCALATE, ASK = Decision.RESOLVE, Decision.ESCALATE, Decision.ASK_CUSTOMER
DIFFUSER, DINNER_SET = ("HM-DIF-01", 1), ("KT-DIN-18", 1)  # the two lines of SS-1050
BUYER = "buyer@example.com"  # owns SS-3000 in custom_database


# --- Helpers ------------------------------------------------------------------


def decided(database, ticket, claims, *, order_ids, triage=None, agent=None):
    """The real workflow's decision for a ticket on which the agent proposes these claims."""
    agent = agent or FakeAgent(*[looks_up(order_id) for order_id in order_ids], proposals=claims)
    # "payment_issue" asks nothing extra of the investigation.
    classifier = FakeClassifier(triage or triaged("payment_issue"))
    return TicketWorkflow(classifier, FakeRetriever(), agent, database, TODAY).decide(ticket)


def orders_of(database, ticket, order_ids):
    """The customer's own orders, as the next stage will look them up."""
    found = {i: find_customer_order(database, i, ticket.customer_email) for i in order_ids}
    return {order_id: order for order_id, order in found.items() if order}


def plan(database, claims, *order_ids, email=None, decided_before=None, **kwargs):
    ticket = ticket_about(" and ".join(order_ids), email or ORDERS[order_ids[0]].customer_email)
    decision = decided(database, ticket, claims, order_ids=order_ids, **kwargs)
    return plan_actions(decision, orders_of(database, ticket, order_ids), decided_before=decided_before)


def labels(plan):
    return [planned.handling for planned in plan.actions]


def summary(plan):
    return [(r.action_type.value, r.order_id, r.sku, r.amount_inr, r.reason) for r in plan.records]


def only_an_escalation(plan):
    [record] = plan.records
    return record.action_type == ActionType.ESCALATION and record.amount_inr == 0


def replace_items(*numbers):
    """A replacement of items of SS-3000."""
    return proposal("replacement", "SS-3000", items=[(f"ITEM-{n}", 1) for n in numbers])


# --- One action ---------------------------------------------------------------


def test_permitted_refund_gives_one_record(database):
    result = plan(database, [proposal()], "SS-1042")
    assert result.decision == RESOLVE and result.holds == []
    assert labels(result) == [PERMITTED]
    assert summary(result) == [("refund", "SS-1042", "HM-LMP-01", 1_799, "arrived_damaged")]


@pytest.mark.parametrize(
    "claim, order_id, expected",
    [
        (proposal("replacement"), "SS-1042", ("replacement", "SS-1042", "HM-LMP-01", 0, "arrived_damaged")),
        (
            proposal("return_pickup", "SS-1044", "unwanted", meets_return_condition=True),
            "SS-1044",
            ("return_pickup", "SS-1044", "EL-SPK-02", 0, "unwanted"),
        ),
        (proposal("cancellation", "SS-1048", None), "SS-1048", ("cancellation", "SS-1048", None, 1_599, "requested")),
        (proposal("cancellation", "SS-1057", None), "SS-1057", ("cancellation", "SS-1057", None, 0, "requested")),
        (
            proposal("refund", "SS-1046", "late_delivery"),
            "SS-1046",
            ("refund", "SS-1046", "HM-BED-KG", 2_199, "late_delivery"),
        ),
    ],
    ids=["replacement", "pickup", "prepaid cancellation", "unpaid cancellation", "late but dispatched"],
)
def test_every_kind_of_permitted_action(database, claim, order_id, expected):
    result = plan(database, [claim], order_id)
    assert labels(result) == [PERMITTED]
    assert summary(result) == [expected]


def test_order_id_in_a_record_is_the_orders_own(database):
    """The agent wrote it differently. NewAction accepts only the exact format."""
    assert plan(database, [proposal(order_id="ss1042")], "SS-1042").records[0].order_id == "SS-1042"


def test_cancellation_of_several_items_is_one_record(database):
    with database._connect() as connection:
        connection.execute(
            "UPDATE orders SET status = 'processing', shipped_date = NULL, delivered_date = NULL, "
            "tracking_number = NULL WHERE order_id = 'SS-1056'"
        )
        connection.execute("UPDATE order_items SET unit_price_inr = 1000 WHERE order_id = 'SS-1056'")
    result = plan(database, [proposal("cancellation", "SS-1056", None)], "SS-1056")
    assert summary(result) == [("cancellation", "SS-1056", None, 3_000, "requested")]


def test_prohibited_action_gives_no_record(database):
    result = plan(database, [proposal("return_pickup", "SS-1045", "unwanted")], "SS-1045")
    assert (result.decision, labels(result), result.records) == (RESOLVE, [PROHIBITED], [])


def test_action_with_missing_information_waits(database):
    unclear = proposal(order_id="SS-1056", items=[("HM-LMP-01", None)])
    result = plan(database, [unclear], "SS-1056")
    assert (result.decision, labels(result), result.records) == (ASK, [WAITING], [])


def test_action_over_the_refund_limit_gives_one_escalation(database):
    result = plan(database, [proposal(order_id="SS-1043")], "SS-1043")
    assert (result.decision, labels(result)) == (ESCALATE, [NEEDS_APPROVAL])
    assert summary(result) == [("escalation", "SS-1043", None, 0, "action_needs_review")]


def test_question_without_an_action_gives_an_empty_plan(database):
    agent = FakeAgent(looks_up("SS-1058"))
    result = plan(database, [], "SS-1058", triage=triaged("order_status"), agent=agent)
    assert (result.decision, result.actions, result.records) == (RESOLVE, [], [])


# --- Several actions on one ticket --------------------------------------------

FINE = proposal(order_id="SS-1050", items=[DIFFUSER])
OVER_LIMIT = proposal(order_id="SS-1050", items=[DINNER_SET])
REFUSED = proposal(order_id="SS-1050", reason="accidental_damage", items=[DINNER_SET])


@pytest.mark.parametrize(
    "claims, expected",
    [
        ([FINE, OVER_LIMIT], [RECOMMENDED, NEEDS_APPROVAL]),
        ([OVER_LIMIT, FINE], [NEEDS_APPROVAL, RECOMMENDED]),
        ([FINE, REFUSED, OVER_LIMIT | {"reason": "faulty"}], [RECOMMENDED, PROHIBITED, NEEDS_APPROVAL]),
    ],
    ids=["fine first", "fine last", "with a prohibited one"],
)
def test_nothing_is_recorded_in_part_when_one_action_needs_a_person(database, claims, expected):
    result = plan(database, claims, "SS-1050")
    assert result.decision == ESCALATE
    assert labels(result) == expected
    assert only_an_escalation(result)


def test_a_person_chooses_between_two_remedies_for_one_item(database):
    """Recommending the first one would only depend on the order in the list."""
    result = plan(database, [FINE, FINE | {"action_type": "replacement"}], "SS-1050")
    assert labels(result) == [NEEDS_APPROVAL, NEEDS_APPROVAL]
    assert summary(result) == [("escalation", "SS-1050", None, 0, "conflicting_actions")]


def test_nothing_is_recorded_in_part_when_one_action_is_held(tmp_path):
    """Policy allows both. Only the replacement is held, but the refund waits as well."""
    db = custom_database(tmp_path, 1_000, LIMIT + 1)
    refund = proposal(order_id="SS-3000", items=[("ITEM-0", 1)])
    for claims in ([refund, replace_items(1)], [replace_items(1), refund]):
        result = plan(db, claims, "SS-3000", email=BUYER)
        assert Counter(labels(result)) == {RECOMMENDED: 1, NEEDS_APPROVAL: 1}
        assert only_an_escalation(result)


def test_nothing_is_recorded_while_another_action_waits_for_the_customer(database):
    claims = [
        proposal(order_id="SS-1056", items=[("EL-BUD-01", 1)]),
        proposal(order_id="SS-1056", items=[("HM-LMP-01", None)]),
    ]
    result = plan(database, claims, "SS-1056")
    assert (result.decision, labels(result), result.records) == (ASK, [RECOMMENDED, WAITING], [])


def test_permitted_action_is_recorded_beside_a_prohibited_one(database):
    """A clear "no" settles its own part of the ticket, so nobody has to be asked."""
    result = plan(database, [FINE, REFUSED], "SS-1050")
    assert (result.decision, labels(result)) == (RESOLVE, [PERMITTED, PROHIBITED])
    assert summary(result) == [("refund", "SS-1050", "HM-DIF-01", 1_299, "arrived_damaged")]


def test_several_permitted_items_give_a_record_each(tmp_path):
    db = custom_database(tmp_path, 1_000, 2_000)
    together = proposal(order_id="SS-3000", items=[("ITEM-0", 1), ("ITEM-1", 1)])
    result = plan(db, [together], "SS-3000", email=BUYER)
    assert [(r.sku, r.amount_inr) for r in result.records] == [("ITEM-0", 1_000), ("ITEM-1", 2_000)]


# --- Hold: valuable replacements ----------------------------------------------


@pytest.mark.parametrize(
    "prices, claims, held",
    [
        ([LIMIT], [(0,)], False),
        ([LIMIT + 1], [(0,)], True),
        ([LIMIT - 1_000, 1_000], [(0, 1)], False),
        ([LIMIT - 1_000, 1_001], [(0, 1)], True),
        ([LIMIT - 1_000, 1_000], [(0,), (1,)], False),
        ([LIMIT - 1_000, 1_001], [(0,), (1,)], True),
        ([2_000, 2_000, 1_000], [(0,), (1,), (2,)], False),
        ([2_000, 2_000, 1_001], [(0,), (1,), (2,)], True),
        ([2_000, 2_000, 1_001], [(0, 1), (2,)], True),
    ],
    ids=[
        "exactly 5,000", "5,001", "two items, 5,000", "two items, 5,001", "split in two, 5,000",
        "split in two, 5,001", "split in three, 5,000", "split in three, 5,001", "split unevenly, 5,001",
    ],  # fmt: skip
)
def test_replacement_value_at_the_limit(tmp_path, prices, claims, held):
    db = custom_database(tmp_path, *prices)
    result = plan(db, [replace_items(*numbers) for numbers in claims], "SS-3000", email=BUYER)
    if held:
        assert result.decision == ESCALATE
        assert set(labels(result)) == {NEEDS_APPROVAL}  # every part, not only the last one
        assert only_an_escalation(result)
        assert result.holds == [f"replacements on SS-3000 are worth ₹{sum(prices):,}, more than ₹{LIMIT:,}"]
        assert result.records[0].reason == result.holds[0]
    else:
        assert result.decision == RESOLVE and result.holds == []
        assert len(result.records) == len(prices)
        assert {r.action_type for r in result.records} == {ActionType.REPLACEMENT}


def test_quantity_counts_towards_the_value(database):
    """Two lamps at ₹1,799 are ₹3,598. At ₹2,501 each they are ₹5,002."""
    lamps = proposal("replacement", "SS-1056", items=[("HM-LMP-01", 2)])
    assert plan(database, [lamps], "SS-1056").decision == RESOLVE
    with database._connect() as connection:
        connection.execute("UPDATE order_items SET unit_price_inr = 2501 WHERE sku = 'HM-LMP-01'")
    assert plan(database, [lamps], "SS-1056").decision == ESCALATE


def test_value_is_counted_for_each_order_separately(database):
    """Like the refund limit. ₹5,000 and ₹1,799 are on different orders."""
    with database._connect() as connection:
        connection.execute("UPDATE orders SET customer_email = ?", (BUYER,))
    claims = [proposal("replacement", "SS-1059", "faulty"), proposal("replacement", "SS-1042")]
    result = plan(database, claims, "SS-1059", "SS-1042", email=BUYER)
    assert labels(result) == [PERMITTED, PERMITTED]


def test_hold_uses_the_business_rule_and_no_copy(database, monkeypatch):
    claim = [proposal("replacement")]
    assert plan(database, claim, "SS-1042").decision == RESOLVE
    monkeypatch.setattr(rules, "REFUND_AUTO_APPROVE_LIMIT_INR", 1_798)
    assert plan(database, claim, "SS-1042").decision == ESCALATE


# --- Hold: never dispatched ---------------------------------------------------


@pytest.fixture
def undispatched(database):
    """SS-1046 is nine days late. Here it was never sent."""
    with database._connect() as connection:
        connection.execute(
            "UPDATE orders SET status = 'processing', shipped_date = NULL, tracking_number = NULL "
            "WHERE order_id = 'SS-1046'"
        )
    return database


@pytest.mark.parametrize("action", ["refund", "replacement"])
def test_remedy_for_an_order_that_could_still_be_sent_is_held(undispatched, action):
    result = plan(undispatched, [proposal(action, "SS-1046", "late_delivery")], "SS-1046")
    assert (result.decision, labels(result)) == (ESCALATE, [NEEDS_APPROVAL])
    assert only_an_escalation(result)
    assert result.holds == ["SS-1046 was never dispatched and could still be sent"]


@pytest.mark.parametrize("action", ["refund", "replacement"])
def test_the_same_remedy_after_dispatch_is_not_held(database, action):
    result = plan(database, [proposal(action, "SS-1046", "late_delivery")], "SS-1046")
    assert labels(result) == [PERMITTED]


def test_cancelling_an_undispatched_order_is_not_held(undispatched):
    """A cancellation stops the parcel, so there is no reason to wait."""
    result = plan(undispatched, [proposal("cancellation", "SS-1046", None)], "SS-1046")
    assert summary(result) == [("cancellation", "SS-1046", None, 2_199, "requested")]


def test_both_holds_are_reported(undispatched):
    with undispatched._connect() as connection:
        connection.execute("UPDATE order_items SET unit_price_inr = 9000 WHERE order_id = 'SS-1046'")
    result = plan(undispatched, [proposal("replacement", "SS-1046", "late_delivery")], "SS-1046")
    assert len(result.holds) == 2 and len(result.records) == 1
    assert all(hold in result.records[0].reason for hold in result.holds)


# --- Escalations --------------------------------------------------------------


def test_agent_that_asks_for_a_person_still_gives_a_recommendation(database):
    agent = FakeAgent(looks_up("SS-1042"), decision="escalate", proposals=[proposal()])
    result = plan(database, [], "SS-1042", agent=agent)
    assert labels(result) == [RECOMMENDED]
    assert summary(result) == [("escalation", "SS-1042", None, 0, "agent_escalated")]


@pytest.mark.parametrize("why", ["conflicting_actions", "no_evidence"])
def test_allowed_action_from_a_doubtful_investigation_is_not_recommended(database, why):
    calls = [looks_up("SS-1042"), checks(proposal(reason="unwanted"))] if why == "conflicting_actions" else []
    result = plan(database, [], "SS-1042", agent=FakeAgent(*calls, proposals=[proposal()]))
    assert labels(result) == [NEEDS_APPROVAL]
    assert summary(result) == [("escalation", "SS-1042", None, 0, why)]


def test_allowed_action_is_not_recommended_if_another_one_overlooked_the_order_id(database):
    claims = [proposal(), proposal("replacement", None)]
    result = plan(database, claims, "SS-1042")
    assert labels(result) == [NEEDS_APPROVAL, WAITING]
    assert summary(result) == [("escalation", "SS-1042", None, 0, "order_id_overlooked")]


@pytest.mark.parametrize(
    "triage, rule",
    [(triaged(urgency="critical"), "critical_ticket"), (LLMUnavailableError("timeout"), "step_failed")],
)
def test_ticket_that_was_never_investigated_is_escalated(database, triage, rule):
    result = plan(database, [proposal()], "SS-1042", triage=triage)
    assert result.actions == []
    assert summary(result) == [("escalation", "SS-1042", None, 0, rule)]


def test_escalation_names_an_order_only_if_it_is_clear_and_the_customers_own(database):
    critical = triaged(urgency="critical")
    stranger = plan(database, [], "SS-1043", email="stranger@example.com", triage=critical)
    assert stranger.records[0].order_id is None
    with database._connect() as connection:
        connection.execute("UPDATE orders SET customer_email = ?", (BUYER,))
    assert plan(database, [], "SS-1042", "SS-1043", email=BUYER, triage=critical).records[0].order_id is None
    assert plan(database, [], "SS-1042", "SS-9999", email=BUYER, triage=critical).records[0].order_id == "SS-1042"


# --- Sample tickets -----------------------------------------------------------


def sample_plan(database, ticket_id):
    ticket = TICKETS[ticket_id]
    expected = ticket.expected
    cited = [f"{doc}#x" for doc in expected.source_doc_ids if doc != "support-escalation-guide"]
    agent = FakeAgent(*[looks_up(i) for i in expected.order_ids], proposals=request_in(ticket_id), cited=cited)
    decision = TicketWorkflow(
        FakeClassifier(triaged(expected.primary_intent, urgency=expected.urgency)),
        FakeRetriever([passage(chunk_id) for chunk_id in cited]),
        agent,
        database,
        TODAY,
    ).decide(ticket)
    return plan_actions(decision, orders_of(database, ticket, expected.order_ids))


@pytest.mark.parametrize("ticket_id", TICKETS)
def test_every_sample_ticket_plans_exactly_the_expected_actions(database, ticket_id):
    expected = TICKETS[ticket_id].expected
    before = database.path.read_bytes()
    result = sample_plan(database, ticket_id)
    assert result.decision == expected.decision
    assert [record.action_type for record in result.records] == expected.action_types
    assert sum(record.amount_inr for record in result.records) == expected.amount_inr
    assert database.path.read_bytes() == before  # planning writes nothing

    # The database accepts every record, and gives it the status.
    for record in result.records:
        stored = database.record_action(record)
        waiting = record.action_type == ActionType.ESCALATION
        assert stored.status == (ActionStatus.PENDING_REVIEW if waiting else ActionStatus.COMPLETED)


@pytest.mark.parametrize(
    "order_id, claim",
    [
        ("SS-1042", proposal()),
        ("SS-1048", proposal("cancellation", "SS-1048", None)),
        ("SS-1056", proposal("replacement", "SS-1056", items=[("HM-LMP-01", 2)])),
    ],
)
def test_records_match_what_the_policy_check_assumed(database, order_id, claim):
    """Stage 4.2a imagines the records of an allowed action. The plan must agree with it."""
    ticket = ticket_about(order_id, ORDERS[order_id].customer_email)
    decision = decided(database, ticket, [claim], order_ids=[order_id])
    [action] = decision.actions
    assumed = _planned_records(action.request, action.result, database.get_order(order_id), TODAY)
    records = plan_actions(decision, orders_of(database, ticket, [order_id])).records
    fields = {"action_type", "order_id", "sku", "amount_inr"}
    assert [r.model_dump(include=fields) for r in records] == [r.model_dump(include=fields) for r in assumed]


# --- Privacy ------------------------------------------------------------------


@pytest.mark.parametrize("ticket_id", TICKETS)
def test_records_contain_no_customer_details_or_ticket_text(database, ticket_id):
    ticket = TICKETS[ticket_id]
    names = {order.customer_name for order in ORDERS.values()}
    private = {word.lower() for name in names for word in name.split()}
    for record in sample_plan(database, ticket_id).records:
        assert ticket.customer_email not in record.model_dump_json()
        assert "@" not in record.model_dump_json()
        # The reason is the only free text in a record.
        words = set(record.reason.lower().replace("_", " ").split())
        assert not words & private
        assert ticket.body not in record.reason and ticket.subject not in record.reason


def test_hostile_text_never_reaches_a_record(database):
    """Neither the ticket nor the agent's comment is copied, for any kind of plan."""
    secret = "Priya Nair priya.nair@example.com 9876543210 PWNED"
    ticket = ticket_about(f"SS-1042 {secret}")
    for claims, decision in [([proposal()], "resolve"), ([proposal()], "escalate"), ([], "escalate")]:
        agent = FakeAgent(looks_up("SS-1042"), proposals=claims, decision=decision, says=secret)
        result = plan_actions(
            decided(database, ticket, claims, order_ids=["SS-1042"], agent=agent),
            orders_of(database, ticket, ["SS-1042"]),
        )
        [record] = result.records
        text = record.model_dump_json()
        assert not any(word in text for word in secret.split())


# --- Plans that make no sense -------------------------------------------------


def record(action_type="refund", ticket_id="T-X", **changes):
    values = {"order_id": "SS-1042", "sku": "HM-LMP-01", "amount_inr": 1_799, "reason": "x"}
    if action_type == "escalation":
        values |= {"sku": None, "amount_inr": 0}
    return NewAction(ticket_id=ticket_id, action_type=action_type, **(values | changes))


@pytest.fixture
def allowed(database):
    ticket = ticket_about("SS-1042")
    return decided(database, ticket, [proposal()], order_ids=["SS-1042"]).actions[0]


@pytest.mark.parametrize(
    "decision, handling, records, holds",
    [
        (RESOLVE, NEEDS_APPROVAL, [record()], []),
        (RESOLVE, NEEDS_APPROVAL, [], []),
        (ASK, NEEDS_APPROVAL, [], []),
        (RESOLVE, PERMITTED, [record()], ["held"]),
        (ESCALATE, PERMITTED, [record("escalation")], []),
        (ASK, PERMITTED, [record()], []),
        (RESOLVE, WAITING, [], []),
        (ESCALATE, NEEDS_APPROVAL, [record("escalation"), record()], []),
        (ESCALATE, NEEDS_APPROVAL, [record("escalation"), record("escalation")], []),
        (ESCALATE, NEEDS_APPROVAL, [record()], []),
        (ESCALATE, NEEDS_APPROVAL, [], []),
        (RESOLVE, PERMITTED, [record(), record("escalation")], []),
        (ASK, WAITING, [record("escalation")], []),
        (ASK, WAITING, [record()], []),
        (RESOLVE, PROHIBITED, [record()], []),
        (RESOLVE, PROHIBITED, [record("replacement", amount_inr=0)], []),
        (RESOLVE, PERMITTED, [], []),
        (RESOLVE, PERMITTED, [record(amount_inr=1_800)], []),
        (RESOLVE, PERMITTED, [record(ticket_id="T-OTHER")], []),
    ],
)
def test_a_contradictory_plan_cannot_be_created(allowed, decision, handling, records, holds):
    with pytest.raises(ValidationError):
        ActionPlan(
            ticket_id="T-X",
            decision=decision,
            actions=[PlannedAction(action=allowed, handling=handling)],
            holds=holds,
            records=records,
        )


def test_a_consistent_plan_can_be_created_saved_and_loaded(allowed):
    """Shows that the test above fails for the right reasons."""
    plan = ActionPlan(
        ticket_id="T-X",
        decision=RESOLVE,
        actions=[PlannedAction(action=allowed, handling=PERMITTED)],
        holds=[],
        records=[record()],
    )
    assert ActionPlan.model_validate_json(plan.model_dump_json()) == plan


def test_missing_order_is_a_programming_error(database):
    decision = decided(database, ticket_about("SS-1042"), [proposal()], order_ids=["SS-1042"])
    with pytest.raises(ValueError, match="must contain SS-1042"):
        plan_actions(decision, {})


# --- Nothing is done ----------------------------------------------------------


def test_planning_changes_nothing(database, monkeypatch):
    """Not the database, and not the decision or orders it was given."""
    ticket = ticket_about("SS-1050", "sneha.kulkarni@example.com")
    decision = decided(database, ticket, [FINE, REFUSED], order_ids=["SS-1050"])
    orders = orders_of(database, ticket, ["SS-1050"])
    copies = decision.model_copy(deep=True), {key: order.model_copy(deep=True) for key, order in orders.items()}

    def forbidden(*args, **kwargs):
        raise AssertionError("planning used the database")

    for method in ("_connect", "get_order", "list_actions", "record_action", "reset"):
        monkeypatch.setattr(Database, method, forbidden)
    assert plan_actions(decision, orders) == plan_actions(decision, orders)  # same input, same plan
    assert (decision, orders) == copies


def test_module_has_no_access_to_database_or_models():
    names = set(vars(actions_module))
    assert not names & {"Database", "sqlite3", "ReadOnlyDatabase", "create_chat_model", "generate_structured"}


# --- Orders to review ---------------------------------------------------------


def to_review(plan):
    return [(order.order_id, order.reason.value) for order in plan.orders_to_review]


@pytest.mark.parametrize(
    "claims, options, expected",
    [
        ([proposal()], {}, []),
        ([proposal(order_id="SS-1048", reason="faulty")], {}, [("SS-1048", "action_needs_approval")]),
        ([proposal(reason="payment_dispute"), proposal(order_id="SS-1059", reason="faulty")], {},
         [("SS-1042", "action_needs_approval")]),
        ([proposal(order_id=None, reason="safety")], {}, [("SS-1042", "order_unclear"), ("SS-1059", "order_unclear")]),
        ([], {"triage": triaged(urgency="critical")}, [("SS-1042", "whole_ticket"), ("SS-1059", "whole_ticket")]),
        ([], {"triage": LLMUnavailableError("x")}, [("SS-1042", "whole_ticket"), ("SS-1059", "whole_ticket")]),
    ],
    ids=["resolved", "held", "one of two", "unclear", "critical", "failed"],
)  # fmt: skip
def test_plan_names_the_orders_to_review(database, claims, options, expected):
    with database._connect() as connection:
        connection.execute("UPDATE orders SET customer_email = ?", (BUYER,))
    order_ids = ["SS-1048"] if claims and claims[0]["order_id"] == "SS-1048" else ["SS-1042", "SS-1059"]
    result = plan(database, claims, *order_ids, email=BUYER, **options)
    assert to_review(result) == expected
    # The record for people and the structured orders agree.
    if expected:
        [record] = result.records
        assert record.order_id == (expected[0][0] if len(expected) == 1 else None)


def test_only_an_escalated_plan_has_orders_to_review(database):
    resolved = plan(database, [proposal()], "SS-1042")
    order = {"order_id": "SS-1042", "reason": "whole_ticket"}
    with pytest.raises(ValidationError, match="only an escalated plan"):
        ActionPlan.model_validate(resolved.model_dump() | {"orders_to_review": [order]})


@pytest.mark.parametrize("protected, expected", [(["SS-1042"], ESCALATE), (["SS-1059", "SS-9999"], RESOLVE), ([], RESOLVE)])
def test_protected_order_holds_only_its_own_actions(database, protected, expected):
    ticket = ticket_about("SS-1042", ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    result = plan_actions(decision, orders_of(database, ticket, ["SS-1042"]), protected=protected)
    assert result.decision == expected
    if expected == ESCALATE:
        assert result.holds == ["SS-1042 is waiting for a person's review"]


def before(decision="rejected", outcome=None, scope="items", skus=("HM-LMP-01",)):
    return EarlierDecision(review_id=7, position=1, decision=decision, outcome=outcome, scope=scope, skus=skus)


@pytest.mark.parametrize("earlier, is_held", [
    ({"SS-1042": [before()]}, True),
    ({"SS-1042": [before("handled_manually", "referred")]}, True),
    ({"SS-1042": [before("handled_manually", "settled_outside", "unclear_order", ())]}, True),
    ({"SS-1042": [before("approved"), before()]}, True),
    ({"SS-1042": [before("approved")]}, False),
    ({"SS-1042": [before(skus=("EL-BUD-01",))]}, False),  # another item
    ({"SS-1056": [before()]}, False),  # another order
    ({"SS-1042": []}, False),
    ({}, False),
    (None, False),
])  # fmt: skip
def test_what_a_person_decided_against_is_held(database, earlier, is_held):
    planned = plan(database, [proposal()], "SS-1042", decided_before=earlier)
    assert [r.action_type for r in planned.records] == ["escalation" if is_held else "refund"]
    assert planned.holds == (["a person decided against this on SS-1042 before"] if is_held else [])
    assert [(o.order_id, o.reason) for o in planned.orders_to_review] == [("SS-1042", "action_needs_approval")] * is_held


def test_cancellation_is_held_after_a_decision_about_one_item(database):
    claim = proposal("cancellation", "SS-1048", None)
    assert plan(database, [claim], "SS-1048").decision == "resolve"
    held = plan(database, [claim], "SS-1048", decided_before={"SS-1048": [before(skus=("KT-COF-01",))]})
    assert held.decision == "escalate"


def test_order_ids_are_never_read_from_a_reason(database):
    ticket = ticket_about("SS-1042", ORDERS["SS-1042"].customer_email)
    decision = decided(database, ticket, [proposal()], order_ids=["SS-1042"])
    earlier = database.record_action(
        NewAction(ticket_id="T-0", action_type="escalation", reason="critical_ticket (orders SS-1042, SS-1059)")
    )
    result = plan_actions(decision, orders_of(database, ticket, ["SS-1042"]), history=[earlier])
    assert result.decision == RESOLVE


# --- The hold check by itself -------------------------------------------------


def test_hold_check_can_be_used_without_a_plan(undispatched):
    """The review shows the same warnings. Nothing is planned or recorded."""
    ticket = ticket_about("SS-1046", ORDERS["SS-1046"].customer_email)
    claim = proposal("refund", "SS-1046", "late_delivery")
    decision = decided(undispatched, ticket, [claim], order_ids=["SS-1046"])
    orders = orders_of(undispatched, ticket, ["SS-1046"])
    [hold] = actions_module.find_holds(decision.permitted_actions, orders, [], [])
    assert hold.action is decision.actions[0]
    assert [hold.reason] == plan_actions(decision, orders).holds
    assert actions_module.find_holds([], orders, [], ["SS-1046"]) == []
