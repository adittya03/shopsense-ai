"""Draft the reply to the customer from what was SAVED. Nothing is sent.

The database is the only source for what happened. A sentence that says that something was
approved, arranged or cancelled is written only from a saved, completed action, with the amount
of that record. What the agent suggested or the workflow decided is not enough.

All texts about money, refusals and escalations are fixed. An AI answer is used only for general
questions, comes from the help pages, and is held back if it claims that something was done. If a
fixed text is needed too, the answer follows it and is introduced as general information.

The fixed texts repeat statements of the knowledge base. A test compares the two.
"""

import re
from collections.abc import Collection, Iterable, Sequence
from datetime import date
from typing import NamedTuple

from app import business_rules as rules
from app.agent.actions import ActionPlan, Handling
from app.agent.decisions import ORDER_QUESTIONS
from app.agent.policy_rules import (
    ClaimReason,
    PolicyResult,
    PolicyVerdict,
    ReasonCode,
    find_customer_order,
)
from app.database import Database
from app.rag.generator import GroundedAnswer
from app.schemas import (
    ActionRecord,
    ActionStatus,
    ActionType,
    Decision,
    Intent,
    ManualOutcome,
    Order,
    OrderStatus,
    PaymentMethod,
    RetrievedPassage,
    ReviewDecision,
    ReviewRecord,
    StrictModel,
    Ticket,
    normalize_order_id,
)

# --- Fixed texts --------------------------------------------------------------

# From the Refunds page
REFUND_TIMES = {
    PaymentMethod.UPI: "UPI refunds take 1 to 3 business days.",
    PaymentMethod.CARD: "Card refunds take 5 to 7 business days.",
    PaymentMethod.CASH_ON_DELIVERY: "For cash on delivery orders, the bank transfer takes 3 to 5 business days. "
    "We send you a secure link for your bank details. Please never send them by email or chat.",
}
SAFETY = (
    "Your message is being handled by a person with priority.\n\n"
    "If a product smokes, sparks, smells of burning, swells, leaks or is too hot to touch:\n"
    "- Stop using it and do not charge or open it. If it is safe, switch it off and unplug it.\n"
    "- Keep people and anything flammable away from it.\n"
    "- If there is fire, or smoke that does not stop, leave the area and call 112.\n"
    "- Do not post or courier it. Our safety team will arrange a suitable collection.\n\n"
    "For a safety problem, our safety team will contact you within 4 hours."
)
NOTHING_YET = "Nothing has been approved or changed for this request yet."
GENERAL_NOTE = "This is general information from our help pages. No order was changed."
ALSO_ASKED = "You also asked something general. This is the information from our help pages:"
# Neither says that the question was answered, nor promises that somebody will answer it.
NOT_COMPLETE = "Please note that this message does not answer everything that you asked."
LATE_CHOICE = (
    f"If an order is more than {rules.DELAY_REMEDY_AFTER_DAYS} days past its expected delivery "
    "date, you can choose a full refund or a free replacement."
)
ORDER_ID_HELP = "The order ID is in your confirmation email, in the format SS-1234."

QUESTIONS = {
    "reason": "Please tell us what is wrong with the item, or why you are asking for this.",
    "items": "Please tell us which item it is about, and how many are affected.",
    "meets_return_condition": "Please tell us whether the item is unused, complete and in its "
    "original packaging.",
}

# Why something is not possible. Each is true for every order that gets this code.
REFUSALS = {
    ReasonCode.NOT_DELIVERED_YET: "The order has not been delivered yet, so this is not possible now.",
    ReasonCode.RETURN_WINDOW_CLOSED: f"The {rules.RETURN_WINDOW_DAYS}-day return window has passed, "
    "so we cannot accept this return.",
    ReasonCode.NOT_RETURNABLE: "This type of item cannot be returned because of a change of mind. "
    "For personal care items, this applies even if the box is unopened, for hygiene reasons.",
    ReasonCode.RETURN_CONDITION_NOT_MET: "We can only take back an item that is unused, complete and "
    "in its original packaging.",
    ReasonCode.REFUND_ONLY_AFTER_INSPECTION: "An unwanted item is collected and inspected first. A "
    "refund starts only after that. Please tell us if you would like a free pickup.",
    ReasonCode.NO_EXCHANGES: "We do not offer exchanges. You can return the item and place a new order.",
    ReasonCode.PICKUP_NOT_OFFERED: "For this problem, you can choose a refund or a replacement instead "
    "of a pickup.",
    ReasonCode.DAMAGE_WINDOW_CLOSED: f"The {rules.DAMAGE_REPORT_WINDOW_DAYS} days for reporting a "
    "damaged, faulty or wrong item have passed.",
    ReasonCode.WARRANTY_EXPIRED: f"The {rules.ELECTRONICS_WARRANTY_MONTHS}-month warranty has ended.",
    ReasonCode.NO_WARRANTY: f"The {rules.DAMAGE_REPORT_WINDOW_DAYS} days for reporting a fault have "
    "passed, and only electronics have a warranty.",
    ReasonCode.ACCIDENTAL_DAMAGE: "Accidental damage is not covered.",
    ReasonCode.WHOLE_ORDER_ONLY: "Only a whole order can be cancelled. We cannot remove single items.",
}
APOLOGIES = {
    ClaimReason.LATE_DELIVERY: "We are sorry for the delay.",
    ClaimReason.ARRIVED_DAMAGED: "We are sorry that your order arrived damaged.",
    ClaimReason.FAULTY: "We are sorry that the product does not work.",
    ClaimReason.WRONG_ITEM: "We are sorry that we sent the wrong item.",
}

# An AI answer must not say that something was done. This is a second net: a list of phrases can
# never be complete, so GENERAL_NOTE is always added too.
_DONE = (
    r"(?:refunded|cancell?ed|approved|issued|processed|arranged|replaced|credited|initiated|"
    r"scheduled|booked|dispatched|sent|resolved)"
)
_CLAIMS = re.compile(
    rf"\b(?:we|i)(?:['’]ve|\s+have|\s+had)?\s+(?:\w+\s+){{0,2}}{_DONE}\b"
    rf"|\byour\s+(?:[\w₹,-]+\s+){{0,6}}(?:is|are|was|were|has|have)\s+(?:\w+\s+){{0,3}}{_DONE}\b"
    r"|\byou\s+will\s+(?:receive|get)\s+(?:a|your|the)\s+(?:\w+\s+){0,2}(?:refund|replacement|pickup)\b"
    r"|\b(?:refund|replacement|pickup|cancellation)\s+(?:\w+\s+){0,3}(?:ho\s+ga[iy]?[aei]|ho\s+chuk|kar\s+di)",
    re.IGNORECASE,
)

# The answer model is told to say so if the help pages cover only part of a question. This list
# cannot be complete either. A wrong match only means that a person looks at the ticket.
_GAPS = re.compile(
    r"\b(?:can\s*not|can['’]t|could\s+not|couldn['’]t|unable\s+to|not\s+able\s+to)\s+"
    r"(?:\w+\s+){0,2}(?:confirm|verify|tell|say|answer)\b"
    r"|\b(?:i|we)\s+(?:can\s*not|can['’]t|could\s+not|couldn['’]t)\s+find\b"  # not "if you cannot find"
    r"|\b(?:do\s+not|don['’]t|does\s+not|doesn['’]t)\s+(?:\w+\s+){0,2}"
    r"(?:have\s+(?:any\s+|this\s+|that\s+|more\s+)?(?:information|details)|mention|specify)\b"
    r"|\b(?:is|are)\s+not\s+(?:mentioned|specified|covered\s+in\s+(?:our|the)\s+help)\b"
    r"|\bconfirm\s+nah[i]n?\b",
    re.IGNORECASE,
)


# --- Models -------------------------------------------------------------------


class ReplyDraft(StrictModel):
    """A suggestion for the reply. It has not been sent."""

    text: str | None  # None if it was held back, so a person must write the reply
    held_back_because: str | None = None
    uses_ai: bool = False  # True if an AI wrote part of it
    citations: list[RetrievedPassage] = []


class Answered(NamedTuple):
    """An answer from the help pages, and its question if the reply must name it."""

    answer: GroundedAnswer
    question: str | None = None  # needed if a short "Yes" could belong to another question


class SavedTicket(NamedTuple):
    """What the database holds now. Every statement about something done comes from here."""

    records: list[ActionRecord]  # of this ticket
    review: ReviewRecord | None
    orders: dict[str, Order]  # only the sender's own
    history: dict[str, list[ActionRecord]]  # all actions on these orders
    # The ticket names an order that is unknown or somebody else's. Both look the same.
    has_unmatched_order: bool = False


class ReplyError(RuntimeError):
    """The saved data do not fit the ticket, so no reply may be written."""


# --- Reading back -------------------------------------------------------------


def read_saved(ticket: Ticket, order_ids: Iterable[str], database: Database) -> SavedTicket:
    """Read what was saved for a ticket, in one snapshot. Never writes.

    order_ids are IDs from the ticket. Those of other customers are left out.
    """
    with database.snapshot() as snapshot:
        records = snapshot.list_actions(ticket_id=ticket.ticket_id)
        review = next(
            filter(None, (snapshot.get_review(r.action_id) for r in records if _is_escalation(r))), None
        )
        recorded = {record.order_id for record in records if record.order_id}
        orders = {}
        written = list(order_ids)
        for order_id in dict.fromkeys([*written, *sorted(recorded)]):
            if order := find_customer_order(snapshot, order_id, ticket.customer_email):
                orders[order.order_id] = order
        if recorded - orders.keys() or (
            review and review.customer_email not in (None, ticket.customer_email)
        ):
            raise ReplyError(f"Ticket {ticket.ticket_id} was saved for another customer.")
        history = {order_id: snapshot.list_actions(order_id=order_id) for order_id in orders}
    unmatched = any(normalize_order_id(order_id) not in orders for order_id in written)
    return SavedTicket(records, review, orders, history, unmatched)


# --- Writing ------------------------------------------------------------------


def needs_answer(saved: SavedTicket, plan: ActionPlan, intents: Collection[Intent]) -> bool:
    """True if only the help pages can answer the ticket, because nothing else is to be said."""
    return not (
        saved.records
        or plan.decision != Decision.RESOLVE
        or _refused(plan)
        or (saved.orders and set(intents) & ORDER_QUESTIONS)
    )


def draft_reply(
    saved: SavedTicket,
    *,
    today: date,
    plan: ActionPlan | None = None,
    missing: Collection[str] = (),
    intents: Collection[Intent] = (),
    answers: Sequence[Answered] = (),
    is_complete: bool = True,
) -> ReplyDraft:
    """Write the reply. What was saved always comes before what was planned.

    plan is None if an earlier run had saved the ticket. answers are required if needs_answer()
    says so. Otherwise they follow the fixed text, but not while a person has the whole ticket.
    is_complete is False if a question of the customer is not answered. The reply then says so.
    """
    if any(_is_escalation(record) for record in saved.records):
        return _fixed(_after_escalation(saved, plan))
    if saved.records:
        texts = [*_done(saved), *_refusals(saved, plan, today)]
        return _with_answers(_fixed_body(texts), answers, is_complete)
    if plan is None:
        raise ReplyError("Nothing is saved for this ticket, and there is no plan either.")
    if any(planned.handling == Handling.PERMITTED for planned in plan.actions):
        raise ReplyError("An action was permitted, but it is not saved.")

    if plan.decision == Decision.ASK_CUSTOMER:
        texts = _questions(missing, saved.has_unmatched_order)
        return _with_answers(_fixed_body(texts), answers, is_complete)
    if plan.decision == Decision.ESCALATE:
        raise ReplyError("The ticket needs a person, but no escalation is saved.")
    if refusals := _refusals(saved, plan, today):
        return _with_answers(_fixed_body(refusals), answers, is_complete)
    if not needs_answer(saved, plan, intents):
        is_late = any(
            order.status in (OrderStatus.PROCESSING, OrderStatus.SHIPPED)
            and order.expected_delivery < today
            for order in saved.orders.values()
        )
        states = [_order_status(order, today) for order in saved.orders.values()]
        body = _fixed_body([*states, LATE_CHOICE if is_late else ""])
        return _with_answers(body, answers, is_complete)
    return _from_help_pages(answers, is_complete)


def _fixed_body(paragraphs: Iterable[str]) -> list[str]:
    """The same sentence is not repeated."""
    body = list(dict.fromkeys(filter(None, paragraphs)))
    if not body:
        raise ReplyError("There is nothing to say.")
    return body


def _letter(body: Iterable[str]) -> str:
    return "\n\n".join(["Hello,", *body, "ShopSense Support"])


def _fixed(paragraphs: Iterable[str]) -> ReplyDraft:
    """A reply without any AI text."""
    return ReplyDraft(text=_letter(_fixed_body(paragraphs)))


def _with_answers(body: list[str], answers: Sequence[Answered], is_complete: bool) -> ReplyDraft:
    """The fixed text first, then the answers to general questions that can be used."""
    usable = [item for item in answers if is_reliable(item.answer)]
    note = [] if is_complete and len(usable) == len(answers) else [NOT_COMPLETE]
    if not usable:
        return ReplyDraft(text=_letter([*body, *note]))
    text = _letter([*body, ALSO_ASKED, *_answer_texts(usable), *note])
    return ReplyDraft(text=text, uses_ai=True, citations=_sources(usable))


def _answer_texts(answers: Sequence[Answered]) -> list[str]:
    return [
        f"Your question: “{item.question}”\n{item.answer.answer}" if item.question else item.answer.answer
        for item in answers
    ]


def _sources(answers: Sequence[Answered]) -> list[RetrievedPassage]:
    return list({p.chunk_id: p for item in answers for p in item.answer.citations}.values())


# --- What was done ------------------------------------------------------------


def _is_escalation(record: ActionRecord) -> bool:
    return record.action_type == ActionType.ESCALATION


def _done(saved: SavedTicket) -> list[str]:
    """One paragraph for each kind of saved action. Only completed ones count."""
    done = [
        r for r in saved.records if not _is_escalation(r) and r.status == ActionStatus.COMPLETED
    ]
    lines = [_apology(done)]
    for order_id in dict.fromkeys(record.order_id for record in done):
        order = saved.orders[order_id]
        of_order = [record for record in done if record.order_id == order_id]
        for kind in dict.fromkeys(record.action_type for record in of_order):
            lines.append(_describe(kind, [r for r in of_order if r.action_type == kind], order))
    return lines


def _describe(kind: ActionType, records: Sequence[ActionRecord], order: Order) -> str:
    names = _names([record.sku for record in records], order)
    amount = sum(record.amount_inr for record in records)
    if kind == ActionType.REFUND:
        parts = (
            f" ({', '.join(f'{_names([r.sku], order)}: ₹{r.amount_inr:,}' for r in records)})"
            if len(records) > 1
            else ""
        )
        return (
            f"A refund of ₹{amount:,} for the {names}{parts} from order {order.order_id} has been "
            f"approved. {REFUND_TIMES[order.payment_method]}"
        )
    if kind == ActionType.REPLACEMENT:
        return f"A free replacement for the {names} from order {order.order_id} has been arranged."
    if kind == ActionType.RETURN_PICKUP:
        return (
            f"A free pickup for the {names} from order {order.order_id} has been arranged, usually "
            "within 3 business days. Your refund starts after our warehouse has inspected the "
            "returned item. It has not been issued yet."
        )
    if order.status != OrderStatus.CANCELLED:
        raise ReplyError(f"A cancellation is saved, but {order.order_id} is not cancelled.")
    money = (
        f"₹{amount:,} will be returned to your original payment method. "
        f"{REFUND_TIMES[order.payment_method]}"
        if amount
        else "No payment was taken, so there is nothing to refund."
    )
    return f"Order {order.order_id} has been cancelled. {money}"


def _apology(records: Sequence[ActionRecord]) -> str:
    """The record keeps the reason of the claim."""
    return next((APOLOGIES[r.reason] for r in records if r.reason in APOLOGIES), "")


def _names(skus: Iterable[str | None], order: Order) -> str:
    names = {item.sku: item.name for item in order.items}
    found = [names[sku] for sku in skus if sku in names]
    return " and ".join([", ".join(found[:-1]), found[-1]] if len(found) > 1 else found) or "order"


# --- What is not possible, or not known ---------------------------------------


def _refused(plan: ActionPlan | None) -> list[PolicyResult]:
    results = [planned.action.result for planned in plan.actions] if plan else []
    return [result for result in results if result.verdict == PolicyVerdict.PROHIBITED]


def _refusals(saved: SavedTicket, plan: ActionPlan | None, today: date) -> list[str]:
    texts = []
    for planned in plan.actions if plan else []:
        if planned.action.result.verdict != PolicyVerdict.PROHIBITED:
            continue
        order = saved.orders.get(normalize_order_id(planned.action.request.order_id or ""))
        for reason in planned.action.result.reasons:
            if reason.code == ReasonCode.ALREADY_RESOLVED:
                texts.append(_already_resolved(saved, order, reason.sku))
            elif reason.code == ReasonCode.NOT_AWAITING_DISPATCH:
                texts.append(_cannot_be_cancelled(order))
            elif reason.code == ReasonCode.NOT_LATE_ENOUGH:
                texts += [_order_status(order, today) if order else "", LATE_CHOICE]
            elif reason.code in REFUSALS:
                texts.append(REFUSALS[reason.code])
    return texts


def _already_resolved(saved: SavedTicket, order: Order | None, sku: str | None) -> str:
    """Only what an earlier saved action confirms."""
    earlier = [
        record
        for record in (saved.history.get(order.order_id, []) if order else [])
        if record.status == ActionStatus.COMPLETED
        and not _is_escalation(record)
        and (sku is None or record.sku in (sku, None))
    ]
    if len(earlier) != 1:
        return "There is already a solution for this, and each item can have only one."
    [record] = earlier
    if record.action_type == ActionType.REFUND:
        return (
            f"The {_names([record.sku], order)} from order {order.order_id} has already been refunded: "
            f"₹{record.amount_inr:,}. Each item can be refunded once. "
            f"{REFUND_TIMES[order.payment_method]}"
        )
    what = {
        ActionType.REPLACEMENT: "a replacement",
        ActionType.RETURN_PICKUP: "a return pickup",
        ActionType.CANCELLATION: "a cancellation",
    }[record.action_type]
    return (
        f"There is already {what} for the {_names([record.sku], order)} from order {order.order_id}. "
        "Each item can have only one solution."
    )


def _cannot_be_cancelled(order: Order | None) -> str:
    if order is None or order.status not in (OrderStatus.SHIPPED, OrderStatus.DELIVERED):
        return "This order can no longer be cancelled."
    if order.status == OrderStatus.DELIVERED:
        return (
            f"Order {order.order_id} has already been delivered, so it cannot be cancelled. You can "
            "request a return under our Returns Policy."
        )
    return (
        f"Order {order.order_id} has already been dispatched, so it cannot be cancelled. You can "
        "refuse the parcel when the courier arrives, or accept it and request a return under our "
        "Returns Policy."
    )


def _questions(missing: Collection[str], has_unmatched_order: bool) -> list[str]:
    """Never says whether an order exists, because it could be somebody else's."""
    lines = []
    if "order_id" in missing and has_unmatched_order:
        lines.append(
            "We could not match the order ID with your email address. Please check the order ID, and "
            f"write to us from the email address used for the order. {ORDER_ID_HELP}"
        )
    elif "order_id" in missing:
        lines.append(f"Please send us your order ID, so that we can help. {ORDER_ID_HELP}")
    lines += [QUESTIONS[name] for name in QUESTIONS if name in missing]
    return lines or [
        f"Please tell us a little more about your request, with your order ID if you have one. {ORDER_ID_HELP}"
    ]


def _order_status(order: Order, today: date) -> str:
    expected = f"{order.expected_delivery.day} {order.expected_delivery:%B}"
    if order.status == OrderStatus.DELIVERED:
        delivered = f"{order.delivered_date.day} {order.delivered_date:%B}"
        return (
            f"Order {order.order_id} was delivered on {delivered}, according to the courier. If you "
            "have not received it, please check with your neighbours, building security and family, "
            "and tell us within 48 hours of the delivery."
        )
    if order.status == OrderStatus.CANCELLED:
        return f"Order {order.order_id} is cancelled."
    if order.status == OrderStatus.SHIPPED:
        state = f"has shipped, with tracking number {order.tracking_number}"
    else:
        state = "is being prepared and has not been dispatched yet"
    if today <= order.expected_delivery:
        return f"Order {order.order_id} {state}. The expected delivery date is {expected}."
    return (
        f"Order {order.order_id} {state}. It was expected on {expected}, and we are sorry that it has "
        "not arrived yet."
    )


# --- When a person is needed --------------------------------------------------


def _after_escalation(saved: SavedTicket, plan: ActionPlan | None) -> list[str]:
    review = saved.review
    if review is None or review.closed_at is None:
        return [_waiting(saved, plan), NOTHING_YET]
    if not review.actions:
        return [_manual("your request", review.outcome)]
    texts = _done(saved)
    for action in review.actions:
        order = saved.orders.get(action.order_id or "")
        about = f"your request about {_about(action.affected_skus, order)}"
        if action.decision == ReviewDecision.REJECTED:
            texts.append(f"A member of our team has checked {about}. We are sorry, but we cannot approve it.")
        elif action.decision == ReviewDecision.HANDLED_MANUALLY:
            texts.append(_manual(about, action.outcome))
    if any(a.decision == ReviewDecision.APPROVED for a in review.actions) and not any(
        not _is_escalation(record) for record in saved.records
    ):
        raise ReplyError("An approval is saved, but no action for it.")
    return texts


def _about(skus: list[str], order: Order | None) -> str:
    return f"the {_names(skus, order)} from order {order.order_id}" if order else "your order"


def _manual(about: str, outcome: ManualOutcome | None) -> str:
    return {
        ManualOutcome.REFERRED: f"A specialist is looking at {about} and will continue with you.",
        ManualOutcome.NO_REMEDY: f"A member of our team has checked {about}. We are sorry, but we "
        "cannot offer a solution for it.",
        ManualOutcome.SETTLED_OUTSIDE: f"According to our records, {about} has already been settled "
        "with you directly.",
    }[outcome]


def _waiting(saved: SavedTicket, plan: ActionPlan | None) -> str:
    """Who continues. The most urgent reason comes first."""
    planned = plan.actions if plan else []
    codes = {reason.code for p in planned for reason in p.action.result.reasons}
    proposals = [action.proposal for action in saved.review.actions] if saved.review else []
    claims = {proposal.get("reason") for proposal in proposals}
    kinds = {proposal.get("action_type") for proposal in proposals}
    is_critical = saved.review is not None and saved.review.opened_because == "critical_ticket"
    if is_critical or ReasonCode.SAFETY_REPORT in codes or ClaimReason.SAFETY in claims:
        return SAFETY
    if ReasonCode.PAYMENT_DISPUTE in codes or ClaimReason.PAYMENT_DISPUTE in claims:
        return (
            "Our payments team will check the transactions and reply within 1 business day. Please "
            "send us the date of both charges if you have not done so."
        )
    if ReasonCode.WARRANTY_CLAIM in codes:
        return (
            f"The product is within its {rules.ELECTRONICS_WARRANTY_MONTHS}-month warranty. A warranty "
            "specialist will contact you within 2 business days."
        )
    when = " and reply within 1 business day" if ReasonCode.OVER_REFUND_LIMIT in codes else " and reply to you"
    if ActionType.CANCELLATION in kinds:
        return f"A specialist will check your cancellation and the refund{when}."
    if ActionType.REFUND in kinds:
        return f"A specialist will review the refund{when}."
    return "We have passed your request to our team. A person will look at it and reply to you."


# --- General questions --------------------------------------------------------


def _from_help_pages(answers: Sequence[Answered], is_complete: bool) -> ReplyDraft:
    """Use checked answers with sources, or hold the reply back."""
    if not answers:
        raise ReplyError("A general question needs an answer from the help pages.")
    if not all(item.answer.answerable for item in answers):
        reason = "The help pages do not answer the question."
        return ReplyDraft(text=None, held_back_because=reason)
    if not all(is_reliable(item.answer) for item in answers):
        reason = "The AI answer claims that something was done, but nothing is saved."
        return ReplyDraft(text=None, held_back_because=reason, uses_ai=True)
    note = [] if is_complete else [NOT_COMPLETE]
    text = _letter([*_answer_texts(answers), *note, GENERAL_NOTE])
    return ReplyDraft(text=text, uses_ai=True, citations=_sources(answers))


def is_reliable(answer: GroundedAnswer) -> bool:
    """True if a customer may read it: it has sources and does not claim that something was done."""
    return answer.answerable and not claims_an_action(answer.answer)


def claims_an_action(text: str) -> bool:
    return bool(_CLAIMS.search(text))


def admits_a_gap(text: str) -> bool:
    """True if the answer itself says that it does not cover everything."""
    return bool(_GAPS.search(text))
