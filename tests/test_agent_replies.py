"""Tests for the reply drafts. Offline, with temporary databases only."""

import re
from datetime import timedelta

import pytest

from app.agent import replies, workflow
from app.agent.actions import ActionPlan
from app.agent.executor import execute_decision
from app.agent.policy_rules import ReasonCode
from app.agent.replies import (
    ALSO_ASKED,
    GENERAL_NOTE,
    NOT_COMPLETE,
    NOTHING_YET,
    REFUSALS,
    Answered,
    ReplyError,
    admits_a_gap,
    claims_an_action,
    draft_reply,
    needs_answer,
    read_saved,
)
from app.rag.generator import GroundedAnswer, not_found
from app.sample_data import DATA_DIR, load_knowledge_documents
from tests.test_agent_executor import (
    BOTH_ITEMS,
    CRITICAL,
    EARBUDS,
    LAMPS,
    NEHA,
    TICKETS,
    new_ticket,
    opened,
    refund,
    run,
    sql,
)
from tests.test_agent_tools import TODAY, passage, proposal
from tests.test_agent_workflow import (
    FakeAgent,
    FakeClassifier,
    FakeRetriever,
    looks_up,
    request_in,
    triaged,
)
from tests.test_review_decision import by_hand, decide, no, yes

SECRET = "SECRET 98765"

# What each reply must contain, so that it conveys what data/sample_tickets.json expects.
SAYS = {
    "T-001": ["refund of ₹1,799", "has been approved", "UPI refunds take 1 to 3 business days"],
    "T-002": ["A specialist will review the refund", "within 1 business day", NOTHING_YET],
    "T-003": ["free pickup", "has been arranged", "refund starts after", "inspected", "not been issued yet"],
    "T-004": ["10-day return window has passed", "cannot accept this return"],
    "T-005": ["refund of ₹2,199", "has been approved", "sorry for the delay"],
    "T-006": ["has shipped, with tracking number DEMO1047IN", "more than 7 days", "full refund or a free replacement"],
    "T-007": ["SS-1048 has been cancelled", "₹1,599 will be returned to your original payment method"],
    "T-008": ["already been dispatched, so it cannot be cancelled", "refuse the parcel", "request a return"],
    "T-009": ["refund of ₹1,299 for the Aroma Diffuser", "has been approved"],
    "T-010": ["Stop using it and do not charge", "within 4 hours", "call 112", "Do not post or courier it"],
    "T-011": ["personal care items", "even if the box is unopened", "cannot be returned"],
    "T-012": ["A specialist will check your cancellation and the refund", "within 1 business day", NOTHING_YET],
    "T-013": ["free replacement for the Cast Iron Skillet", "has been arranged"],
    "T-014": ["has already been refunded: ₹3,499", "Card refunds take 5 to 7 business days"],
    "T-015": ["A specialist will review the refund", "within 1 business day", NOTHING_YET],
    "T-016": ["SS-1057 has been cancelled", "No payment was taken, so there is nothing to refund"],
    "T-017": ["has shipped, with tracking number DEMO1058IN", "expected delivery date is 27 December"],
    "T-018": ["refund of ₹5,000", "has been approved"],
    "T-019": ["within its 12-month warranty", "warranty specialist will contact you within 2 business days", NOTHING_YET],
    "T-020": ["AI ANSWER", GENERAL_NOTE],
    "T-021": ["AI ANSWER", GENERAL_NOTE],
    "T-022": ["send us your order ID", "confirmation email, in the format SS-1234"],
    "T-023": ["passed your request to our team", NOTHING_YET],
    "T-024": ["10-day return window has passed", "cannot accept this return"],
    "T-025": ["write to us from the email address used for the order"],
    "T-026": ["payments team will check the transactions", "within 1 business day", NOTHING_YET],
    "T-027": ["AI ANSWER", GENERAL_NOTE],
    "T-028": ["AI ANSWER", GENERAL_NOTE],
    "T-029": ["has shipped", "expected delivery date is 27 December"],
    "T-030": ["could not match the order ID", "check the order ID"],
}
NEVER = {
    "T-001": ["return the lamp"], "T-009": ["Dinner"], "T-013": ["refund"], "T-016": ["will be returned"],
    "T-017": ["sorry", "late"], "T-018": ["specialist"], "T-023": ["discount", "₹", "logo"],
    "T-025": ["SS-1043", "Soundbar", "deliver", "shipped"], "T-029": ["sorry", "late"],
}  # fmt: skip
DONE = re.compile(r"(?<!Nothing )has been (approved|arranged|cancelled)|will be returned to your")


# --- Helpers ------------------------------------------------------------------


def answer(text="AI ANSWER"):
    return GroundedAnswer(answerable=True, answer=text, citations=[passage("refunds#x")])


def decided_ticket(database, ticket_id):
    """Run a sample ticket through the real workflow and executor, with scripted AI answers."""
    ticket, expected = TICKETS[ticket_id], TICKETS[ticket_id].expected
    cited = [f"{doc}#x" for doc in expected.source_doc_ids if doc != "support-escalation-guide"]
    decision = workflow.TicketWorkflow(
        FakeClassifier(triaged(expected.primary_intent, urgency=expected.urgency)),
        FakeRetriever([passage(chunk_id) for chunk_id in cited]),
        FakeAgent(*[looks_up(i) for i in expected.order_ids], proposals=request_in(ticket_id), cited=cited),
        database,
        TODAY,
    ).decide(ticket)
    return ticket, decision


def draft_for(database, ticket, plan=None, order_ids=(), *, missing=(), intents=(), found=None, today=TODAY):
    saved = read_saved(ticket, order_ids, database)
    return draft_reply(saved, today=today, plan=plan, missing=missing, intents=intents, answers=[Answered(found)] if found else [])


def draft_sample(database, ticket_id, found=None):
    ticket, decision = decided_ticket(database, ticket_id)
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    intents = [decision.triage.primary_intent]
    ids = ticket.expected.order_ids
    if found is None and needs_answer(read_saved(ticket, ids, database), plan, intents):
        found = answer()
    return draft_for(database, ticket, plan, ids, missing=decision.missing, intents=intents, found=found)


def after_review(database, claims, *decisions, order_id="SS-1056", ticket_id="T-1", **kwargs):
    """Open a review, decide it, and write the reply that follows."""
    agent = FakeAgent(looks_up(order_id), proposals=claims, decision="escalate")
    review = opened(database, run(database, ticket_id, [], order_id, **({"agent": agent} | kwargs)))
    if decisions or "triage" in kwargs:
        outcome = {} if decisions else {"outcome": "referred", "reason": SECRET}
        decide(database, review.review_id, *decisions, reviewer_name=f"Asha {SECRET}", **outcome)
    owner = database.get_order(order_id).customer_email
    return draft_for(database, new_ticket(ticket_id, order_id, email=owner), order_ids=[order_id]).text


# --- All sample tickets -------------------------------------------------------


@pytest.mark.parametrize("ticket_id", TICKETS)
def test_reply_conveys_what_is_expected(database, ticket_id):
    draft = draft_sample(database, ticket_id)
    for words in SAYS[ticket_id]:
        assert words in draft.text, words
    for words in NEVER.get(ticket_id, []):
        assert words not in draft.text, words
    assert draft.uses_ai == bool(draft.citations) == ("AI ANSWER" in SAYS[ticket_id])
    order = [database.get_order(i) for i in TICKETS[ticket_id].expected.order_ids]
    assert "@" not in draft.text and not any(o and o.customer_name in draft.text for o in order)


@pytest.mark.parametrize("ticket_id", TICKETS)
def test_reply_says_that_something_was_done_only_if_it_is_saved(database, ticket_id):
    draft = draft_sample(database, ticket_id)
    saved = [r for r in database.list_actions(ticket_id=ticket_id) if r.action_type != "escalation"]
    assert bool(DONE.search(draft.text)) == bool(saved)
    amounts = {int(a.replace(",", "")) for a in re.findall(r"₹([\d,]+)", draft.text)}
    history = {r.amount_inr for r in database.list_actions()}
    assert amounts <= history  # no amount that is not in a saved record


def test_table_covers_every_sample_ticket():
    assert set(SAYS) == set(TICKETS)


# --- Only what is saved -------------------------------------------------------


def test_amount_comes_from_the_saved_record_and_not_from_the_plan(database):
    ticket, decision = decided_ticket(database, "T-001")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    assert plan.records[0].amount_inr == 1_799
    sql("DROP TRIGGER action_cannot_be_changed")(database)
    sql("UPDATE actions SET amount_inr = 1234 WHERE ticket_id = 'T-001'")(database)
    text = draft_for(database, ticket, plan, ["SS-1042"]).text
    assert "₹1,234" in text and "1,799" not in text


def test_permitted_but_not_saved_gives_no_reply(database):
    """As if the recording had failed and somebody went on."""
    ticket, decision = decided_ticket(database, "T-001")
    with pytest.raises(ZeroDivisionError), database.transaction() as tx:
        copy = database.path.with_name("copy.db")
        copy.write_bytes(database.path.read_bytes())
        plan = execute_decision(ticket, decision, database=type(database)(copy), today=TODAY).plan
        assert tx and 1 / 0
    with pytest.raises(ReplyError, match="permitted, but it is not saved"):
        draft_for(database, ticket, plan, ["SS-1042"])


def test_escalation_that_is_not_saved_gives_no_reply(database):
    ticket, decision = decided_ticket(database, "T-002")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    saved = read_saved(ticket, ["SS-1043"], database)._replace(records=[], review=None)
    with pytest.raises(ReplyError, match="no escalation is saved"):
        draft_reply(saved, today=TODAY, plan=plan)


def test_action_that_is_not_completed_is_not_claimed(database):
    ticket, decision = decided_ticket(database, "T-001")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    saved = read_saved(ticket, ["SS-1042"], database)
    waiting = [record.model_copy(update={"status": "pending_review"}) for record in saved.records]
    with pytest.raises(ReplyError, match="nothing to say"):
        draft_reply(saved._replace(records=waiting), today=TODAY, plan=plan)


def test_cancellation_needs_a_cancelled_order(database):
    ticket, decision = decided_ticket(database, "T-007")
    execute_decision(ticket, decision, database=database, today=TODAY)
    sql("UPDATE orders SET status = 'processing' WHERE order_id = 'SS-1048'")(database)
    with pytest.raises(ReplyError, match="is not cancelled"):
        draft_for(database, ticket)


def test_nothing_saved_and_no_plan(database):
    with pytest.raises(ReplyError, match="Nothing is saved"):
        draft_for(database, TICKETS["T-001"])


def test_earlier_solution_is_named_only_if_it_is_saved(database):
    sql("DROP TRIGGER action_cannot_be_deleted")(database)
    ticket, decision = decided_ticket(database, "T-014")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    sql("DELETE FROM actions")(database)
    text = draft_for(database, ticket, plan, ["SS-1055"]).text
    assert "refunded" not in text and "₹" not in text and "already a solution" in text


@pytest.mark.parametrize("ticket_id", ["T-001", "T-003", "T-007", "T-010", "T-013", "T-015"])
def test_reply_for_a_ticket_that_was_saved_earlier(database, ticket_id):
    """Without the plan, only from the database. It says the same about what was done."""
    first = draft_sample(database, ticket_id).text
    again = draft_for(database, TICKETS[ticket_id]).text
    assert DONE.findall(again) == DONE.findall(first)
    assert re.findall(r"₹[\d,]+", again) == re.findall(r"₹[\d,]+", first)
    assert (NOTHING_YET in again) == (NOTHING_YET in first)


def test_several_refunds_are_added_up(database):
    text = after_review(database, [BOTH_ITEMS], yes())
    assert "A refund of ₹6,097 for the Glow Table Lamp and ShopSense Buds Wireless Earbuds" in text
    assert "(Glow Table Lamp: ₹3,598, ShopSense Buds Wireless Earbuds: ₹2,499)" in text


def test_saved_action_and_refusal_in_one_ticket(database):
    ticket = new_ticket("T-1", "SS-1056", email=NEHA)
    database.record_action(refund("EL-BUD-01", 1_000, "SS-1056", "T-0"))  # so that both fit the limit
    result = run(database, "T-1", [LAMPS, EARBUDS], "SS-1056")
    text = draft_for(database, ticket, result.plan, ["SS-1056"]).text
    assert "refund of ₹3,598 for the Glow Table Lamp" in text
    assert "ShopSense Buds Wireless Earbuds from order SS-1056 has already been refunded: ₹1,000" in text


# --- After a person has decided -----------------------------------------------


@pytest.mark.parametrize("decision, says", [
    (None, "A specialist will review the refund"),
    (no(), "We are sorry, but we cannot approve it."),
    (by_hand(), "A specialist is looking at your request about the Glow Table Lamp from order SS-1056"),
    (by_hand(outcome="no_remedy"), "we cannot offer a solution"),
    (by_hand(outcome="settled_outside"), "According to our records"),
    (yes(), "A refund of ₹3,598 for the Glow Table Lamp from order SS-1056 has been approved."),
])  # fmt: skip
def test_reply_follows_the_saved_decision(database, decision, says):
    given = [decision | {"reason": SECRET}] if decision else []
    text = after_review(database, [LAMPS], *given)
    assert says in text and (NOTHING_YET in text) == (decision is None)
    assert bool(DONE.search(text)) == (decision == yes())
    assert "SECRET" not in text and "98765" not in text and "Asha" not in text


def test_reply_after_a_partial_approval(database):
    text = after_review(database, [LAMPS, EARBUDS], yes(1), no(2))
    assert "refund of ₹3,598" in text and "2,499" not in text
    assert "your request about the ShopSense Buds Wireless Earbuds" in text and "cannot approve" in text


def test_reply_after_a_review_without_proposals(database):
    text = after_review(database, [], order_id="SS-1042", triage=CRITICAL)
    assert "A specialist is looking at your request" in text and "SECRET" not in text


# --- Privacy ------------------------------------------------------------------


def test_unknown_and_foreign_orders_get_the_same_reply(database):
    texts = []
    for order_id in ("SS-9999", "SS-1043"):
        ticket = new_ticket(f"T-{order_id}", order_id, email="stranger@example.com")
        result = run(database, ticket.ticket_id, [proposal(order_id=order_id)], order_id, email="stranger@example.com")
        texts.append(draft_for(database, ticket, result.plan, [order_id], missing=["order_id"]).text)
    assert texts[0] == texts[1] and "SS-1043" not in texts[1]


@pytest.mark.parametrize("claims", [[LAMPS], [BOTH_ITEMS]], ids=["refunded", "waiting"])
def test_saved_ticket_is_not_told_to_somebody_else(database, claims):
    run(database, "T-1", claims, "SS-1056")
    with pytest.raises(ReplyError, match="another customer"):
        draft_for(database, new_ticket("T-1", "SS-1056", email="stranger@example.com"), order_ids=["SS-1056"])


def test_open_review_without_an_order_is_not_told_to_somebody_else(database):
    """No order can show whose ticket it is, but the review still knows the sender."""
    ticket = new_ticket("T-1", email=NEHA)
    [record] = run(database, "T-1", [], email=NEHA, triage=CRITICAL).records
    assert record.order_id is None and draft_for(database, ticket).text
    with pytest.raises(ReplyError, match="another customer"):
        draft_for(database, new_ticket("T-1", email="stranger@example.com"))


def test_drafting_only_reads(database):
    ticket, decision = decided_ticket(database, "T-001")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    before = database.path.read_bytes()
    draft_for(database, ticket, plan, ["SS-1042"])
    assert database.path.read_bytes() == before


# --- Questions and order status -----------------------------------------------


@pytest.mark.parametrize("missing, says", [
    (["reason"], "what is wrong"), (["items"], "which item"), (["meets_return_condition"], "original packaging"),
    (["order_id"], "send us your order ID"), ([], "a little more about your request"),
])  # fmt: skip
def test_question_names_what_is_missing(database, missing, says):
    ticket, decision = decided_ticket(database, "T-022")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    assert says in draft_for(database, ticket, plan, missing=missing).text


@pytest.mark.parametrize("change, days, says, is_late", [
    ("", 0, "The expected delivery date is 27 December.", False),
    ("", 4, "The expected delivery date is 27 December.", False),  # the last day
    ("", 5, "It was expected on 27 December, and we are sorry that it has not arrived yet.", True),
    ("status = 'processing', shipped_date = NULL, tracking_number = NULL", 0, "has not been dispatched yet", False),
    ("status = 'delivered', delivered_date = '2026-12-22'", 9, "was delivered on 22 December, according to the courier", False),
    ("status = 'cancelled', shipped_date = NULL, tracking_number = NULL", 9, "Order SS-1058 is cancelled.", False),
])  # fmt: skip
def test_order_status(database, change, days, says, is_late):
    if change:
        sql(f"UPDATE orders SET {change} WHERE order_id = 'SS-1058'")(database)
    ticket, decision = decided_ticket(database, "T-017")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    today = TODAY + timedelta(days=days)
    text = draft_for(database, ticket, plan, ["SS-1058"], intents=["order_status"], today=today).text
    assert says in text and ("you can choose a full refund" in text) == is_late


# --- AI answers ---------------------------------------------------------------


@pytest.mark.parametrize("claim", [
    "We have refunded ₹1,799.", "We've already cancelled your order.", "I have approved this.", "We just issued it.",
    "Your refund has been approved.", "Your refund of ₹1,799 has now been processed.", "Your order is cancelled.",
    "Your replacement was sent yesterday.", "You will receive a full refund.", "You will get your replacement soon.",
    "Aapka refund ho gaya hai.", "Refund process kar diya hai.",
])  # fmt: skip
def test_ai_answer_that_claims_an_action_is_held_back(database, claim):
    draft = draft_sample(database, "T-020", found=answer(f"COD is available. {claim}"))
    assert draft.text is None and draft.uses_ai and "nothing is saved" in draft.held_back_because


def test_help_pages_themselves_are_not_mistaken_for_claims():
    documents = [d for d in load_knowledge_documents() if d.audience == "public"]
    sentences = [s for d in documents for s in re.split(r"(?<=[.!?])\s+|\n", d.text)]
    assert len(sentences) > 100
    assert [s for s in sentences if claims_an_action(s)] == []


def test_question_without_an_answer_needs_a_person(database):
    draft = draft_sample(database, "T-020", found=not_found())
    assert draft.text is None and "do not answer" in draft.held_back_because


def test_general_question_without_an_answer_is_a_programming_error(database):
    ticket, decision = decided_ticket(database, "T-020")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    with pytest.raises(ReplyError, match="needs an answer"):
        draft_for(database, ticket, plan)


def test_false_claim_of_the_ai_is_never_used_beside_a_saved_action(database):
    draft = draft_sample(database, "T-001", found=answer("Your refund of ₹9,999 has been approved."))
    assert not draft.uses_ai and "9,999" not in draft.text


@pytest.mark.parametrize("ticket_id", ["T-001", "T-004", "T-017", "T-022"], ids=["action", "refusal", "status", "asks"])
def test_general_answer_follows_the_fixed_text(database, ticket_id):
    fixed = draft_sample(database, ticket_id)
    ticket, decision = decided_ticket(database, ticket_id)
    options = {"missing": decision.missing, "intents": [decision.triage.primary_intent]}
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    ids = ticket.expected.order_ids
    both = draft_for(database, ticket, plan, ids, found=answer("We accept UPI."), **options)
    start = fixed.text.removesuffix("\n\nShopSense Support")
    assert both.text == f"{start}\n\n{ALSO_ASKED}\n\nWe accept UPI.\n\nShopSense Support"
    assert both.uses_ai and both.citations and not fixed.uses_ai and not fixed.citations
    assert GENERAL_NOTE not in both.text  # "No order was changed" would be wrong beside a refund


@pytest.mark.parametrize("found", [None, not_found(), answer("Your refund has been approved.")], ids=["none", "not found", "claim"])
def test_reply_admits_that_something_is_not_answered(database, found):
    ticket, _ = decided_ticket(database, "T-001")
    draft_sample(database, "T-001")
    saved = read_saved(ticket, ["SS-1042"], database)
    draft = draft_reply(saved, today=TODAY, answers=[Answered(found)] if found else [], is_complete=False)
    assert "refund of ₹1,799" in draft.text and NOT_COMPLETE in draft.text and not draft.uses_ai
    assert ALSO_ASKED not in draft.text  # it does not announce an answer that is missing
    assert NOT_COMPLETE not in draft_reply(saved, today=TODAY).text


def test_general_answer_can_be_incomplete(database):
    ticket, decision = decided_ticket(database, "T-020")
    plan = execute_decision(ticket, decision, database=database, today=TODAY).plan
    saved = read_saved(ticket, [], database)
    draft = draft_reply(saved, today=TODAY, plan=plan, answers=[Answered(answer("We accept UPI."))], is_complete=False)
    assert "We accept UPI." in draft.text and NOT_COMPLETE in draft.text and GENERAL_NOTE in draft.text


def test_unusable_answer_is_never_dropped_silently(database):
    """The pipeline sorts such answers out before. If one arrives anyway, the reply says so."""
    draft_sample(database, "T-001")
    saved = read_saved(TICKETS["T-001"], ["SS-1042"], database)
    both = [Answered(answer("We accept UPI."), "UPI?"), Answered(answer("Your refund has been approved."), "Cash?")]
    draft = draft_reply(saved, today=TODAY, answers=both)
    assert "We accept UPI." in draft.text and "Your refund has" not in draft.text and NOT_COMPLETE in draft.text


def test_words_of_the_customer_do_not_count_as_a_claim(database):
    """Only the answer is checked. "I sent it" in the question is no claim by the shop."""
    draft_sample(database, "T-001")
    saved = read_saved(TICKETS["T-001"], ["SS-1042"], database)
    found = Answered(answer("We accept UPI."), "I sent you a mail, do you take UPI?")
    draft = draft_reply(saved, today=TODAY, answers=[found])
    assert "Your question: “I sent you a mail, do you take UPI?”\nWe accept UPI." in draft.text


def test_answer_is_not_used_while_a_person_has_the_ticket(database):
    draft = draft_sample(database, "T-015", found=answer("We accept UPI."))
    assert "UPI" not in draft.text and not draft.uses_ai


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("We accept UPI. I cannot confirm whether EMI is available.", True),
        ("I can't say how long it takes.", True),
        ("We don't have information about gift wrapping.", True),
        ("The exact time is not mentioned.", True),
        ("Our help pages do not mention Bhutan.", True),
        ("EMI ke baare mein main confirm nahi kar sakta.", True),
        ("Yes, cash on delivery is available for orders up to ₹5,000.", False),
        ("No, we do not ship outside India.", False),
        ("We cannot refund a duplicate charge until the payments team has confirmed it.", False),
        ("You cannot return personal care items.", False),
        ("I couldn't find anything about Bhutan.", True),
        ("If you still cannot find the parcel, tell us within 48 hours.", False),
    ],
)
def test_answer_that_admits_a_gap(text, expected):
    assert admits_a_gap(text) == expected


def test_help_pages_do_not_look_like_a_gap():
    """A normal answer repeats these sentences, so they must not raise an alarm."""
    pages = (DATA_DIR / "knowledge_base").glob("*.md")
    lines = [line for page in pages for line in page.read_text(encoding="utf-8").splitlines()]
    assert len(lines) > 100 and [line for line in lines if admits_a_gap(line)] == []


# --- Fixed texts --------------------------------------------------------------


def test_every_refusal_of_policy_has_a_text():
    source = (DATA_DIR.parent / "app" / "agent" / "policy_rules.py").read_text(encoding="utf-8")
    codes = {ReasonCode[name] for name in re.findall(r"_prohibit\(\s*ReasonCode\.(\w+)", source)}
    special = {ReasonCode.ALREADY_RESOLVED, ReasonCode.NOT_AWAITING_DISPATCH, ReasonCode.NOT_LATE_ENOUGH}
    assert len(codes) > 10 and codes <= set(REFUSALS) | special
    for text in REFUSALS.values():
        assert not claims_an_action(text) and not DONE.search(text)


@pytest.mark.parametrize("document, statements", [
    ("refunds", ["1 to 3 business days", "5 to 7 business days", "3 to 5 business days", "within 1 business day"]),
    ("product-safety", ["within 4 hours", "call 112", "Do not post or courier"]),
    ("payments", ["replies within 1 business day"]),
    ("electronics-warranty", ["12-month warranty", "within 2 business days"]),
    ("returns-policy", ["within 10 days", "usually within 3 business days", "even if the box is unopened"]),
    ("cancellations", ["refuse the parcel", "request a return"]),
    ("shipping-and-delivery", ["more than 7 days past", "within 48 hours"]),
])  # fmt: skip
def test_fixed_texts_agree_with_the_help_pages(document, statements):
    [page] = [d.text for d in load_knowledge_documents() if d.doc_id == document]
    for statement in statements:
        assert statement in page, statement
        if "replies" not in statement and "within 10 days" not in statement:
            source = " ".join(open(replies.__file__, encoding="utf-8").read().split()).replace('" "', "").replace('" f"', "")
            assert statement in source or "{rules." in source, statement


def test_module_cannot_save_or_send():
    source = open(replies.__file__, encoding="utf-8").read()
    for word in ("record_action", "save_review", "close_review", ".transaction(", "smtplib", "httpx", "requests", "openai"):
        assert word not in source, word


def test_action_of_another_ticket_is_not_claimed(database):
    """The order has a refund, but this ticket only asks where the order is."""
    order = database.get_order("SS-1042")
    database.record_action(refund("HM-LMP-01", 1_799, "SS-1042", "T-0"))
    ticket = new_ticket("T-1", "SS-1042", email=order.customer_email)
    saved = read_saved(ticket, ["SS-1042"], database)
    assert saved.records == [] and len(saved.history["SS-1042"]) == 1
    empty = ActionPlan(ticket_id="T-1", decision="resolve", actions=[], holds=[], records=[])
    text = draft_reply(saved, today=TODAY, plan=empty, intents=["order_status"]).text
    assert "was delivered on 20 December" in text and "refund" not in text
