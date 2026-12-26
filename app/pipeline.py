"""Take one ticket from its text to a saved result and a reply draft.

    preflight -> decide (AI) -> answer general questions (AI) -> save -> read back -> draft the reply

This only connects finished parts and contains no store policy. TicketWorkflow decides,
execute_decision checks everything again and saves, and app/agent/replies.py writes only what
was saved. It never decides a human review.

"Saving" means writing to the demo database. No payment provider, courier or customer is
contacted, and the reply is not sent.

A question without a reliable answer always needs a person:

    nothing else to do, and no order in the ticket    saved as an escalation with a review
    anything else                                     shown to the operator, but NOT stored

An escalation protects the orders in its ticket. A harmless question must therefore not become
one if the ticket names an order, because that would stop a later, justified refund.
"""

import logging
import re
from datetime import date
from typing import NamedTuple

from app.agent.actions import ActionPlan
from app.agent.decisions import (
    ORDER_QUESTIONS,
    DecisionRule,
    TicketDecision,
    all_intents,
)
from app.agent.executor import execute_decision
from app.agent.replies import (
    Answered,
    ReplyDraft,
    ReplyError,
    admits_a_gap,
    claims_an_action,
    draft_reply,
    read_saved,
)
from app.agent.workflow import (
    EXPLANATIONS,
    INCOMPLETE_CHECK,
    TicketWorkflow,
    create_workflow,
)
from app.config import Settings, get_settings
from app.database import Database, DatabaseError
from app.llm import LLMError, LLMOutputError
from app.rag.assistant import KnowledgeAssistant, create_assistant
from app.rag.generator import not_found
from app.rag.ingest import KnowledgeIndexError
from app.rag.multi_question import split_questions
from app.schemas import (
    ActionRecord,
    ActionStatus,
    ActionType,
    Decision,
    Intent,
    RetrievedPassage,
    StrictModel,
    Ticket,
    TriageResult,
)
from app.triage.entities import ORDER_ID, clean_entities

logger = logging.getLogger(__name__)

DEMO_FILE = "review-demo.db"  # of app/review_cli.py, with prewritten AI answers


class NotReadyError(RuntimeError):
    """The database must not be used yet. No AI was called, and nothing was saved."""


class TechnicalFailureError(RuntimeError):
    """Something did not work, so there is no result. Nothing was saved, and the ticket can be
    tried again. The message contains no text of the customer."""


class OpenQuestion(StrictModel):
    """A question of the customer that the reply does not answer completely. It is not stored."""

    question: str
    why: str


class TicketOutcome(StrictModel):
    """What is saved for a ticket, and the suggested reply."""

    ticket_id: str
    decision: TicketDecision | None  # None if the ticket had been saved before
    plan: ActionPlan | None
    records: list[ActionRecord]  # read back from the database
    review_id: int | None  # the review that waits for a person, or that a person has decided
    already_recorded: bool
    reply: ReplyDraft
    # Certain: these are not answered. A person must handle them.
    open_questions: list[OpenQuestion] = []
    # Uncertain: a person should check that the reply covers them.
    questions_to_check: list[str] = []

    @property
    def needs_person(self) -> bool:
        """True if a person must still do something before the ticket is finished."""
        waits = self.review_id is not None and any(
            record.action_id == self.review_id and record.status == ActionStatus.PENDING_REVIEW
            for record in self.records
        )
        return bool(waits or self.open_questions or self.reply.text is None)


def check_ready(database: Database) -> int:
    """Refuse to go on if saved results would not be protected. Never writes.

    Returns the number of triggers that were checked.
    """
    if database.path.resolve().name == DEMO_FILE:
        raise NotReadyError("This is the review demo, which must not get live results. Correct DATABASE_PATH.")
    triggers = database.check_protections()
    if waiting := database.list_escalations_without_review():
        numbers = ", ".join(str(escalation.action_id) for escalation in waiting)
        raise NotReadyError(
            f"{len(waiting)} older escalation(s) have no review (action {numbers}). A person must "
            "resolve them first, because it is not known which orders they protect."
        )
    return triggers


class TicketPipeline:
    """Processes tickets. One instance can be shared, because it keeps no ticket data."""

    def __init__(
        self,
        workflow: TicketWorkflow,
        assistant: KnowledgeAssistant,
        database: Database,
        today: date,
    ):
        self._workflow = workflow
        self._assistant = assistant
        self._database = database
        self._today = today

    def process(self, ticket: Ticket) -> TicketOutcome:
        """Decide a ticket, save the result once, and draft the reply.

        A ticket that was saved before keeps its result, and no AI is asked. Raises
        NotReadyError, or TechnicalFailureError if there is no result. In both cases, nothing
        was saved. A DatabaseError is passed on from the preflight, and from reading back. Then
        a second call shows what is saved.
        """
        check_ready(self._database)
        saved = read_saved(ticket, [], self._database)
        if saved.records:
            # Which questions were open is not stored, so a person checks all of them. While a
            # review waits, the reviewer has the whole ticket anyway.
            waits = saved.review is not None and saved.review.closed_at is None
            questions = [] if waits else find_questions(f"{ticket.subject}\n{ticket.body}")
            answers = _Answers(to_check=[q.shown for q in questions])
            return self._outcome(ticket, None, None, answers, already_recorded=True)

        decision = self._workflow.decide(ticket)
        if decision.decided_by == DecisionRule.STEP_FAILED:
            raise _failure(ticket, decision.reasoning)  # written by our code, not by the AI
        if INCOMPLETE_CHECK in decision.evidence_problems:
            raise _failure(ticket, INCOMPLETE_CHECK)
        # Before anything is saved, so that a technical failure leaves the ticket as it was.
        decision, answers = self._answer_questions(ticket, decision)
        try:
            result = execute_decision(
                ticket, decision, database=self._database, today=self._today
            )
        except DatabaseError as error:
            raise _failure(ticket, f"The result could not be saved. {error}") from error
        return self._outcome(
            ticket, decision, result.plan, answers, already_recorded=result.already_recorded
        )

    def _answer_questions(
        self, ticket: Ticket, decision: TicketDecision
    ) -> tuple[TicketDecision, "_Answers"]:
        """Answer the general questions from the passages that were already found.

        The decision changes only if a ticket asks nothing else, has no reliable answer and
        names no order. It then becomes an escalation, without any action to approve.
        """
        text = f"{ticket.subject}\n{ticket.body}"
        intents = all_intents(decision.triage)
        questions = find_questions(text)
        if decision.decision == Decision.ESCALATE:
            # A person reads the whole ticket, so no answer is prepared.
            asked = Intent.GENERAL_ENQUIRY in intents
            return decision, _Answers(to_check=[q.shown for q in questions if asked])

        has_own_order = bool(read_saved(ticket, _order_ids(ticket, decision.triage), self._database).orders)
        only_asks = (
            decision.decision == Decision.RESOLVE
            and not decision.actions
            and not (has_own_order and intents & ORDER_QUESTIONS)
        )
        if only_asks:
            # The background matters: "I live in Kathmandu. Can you ship a lamp?"
            asked = (
                [_Asked(q.shown, q.with_background) for q in questions]
                if len(questions) > 1
                else [_Asked(questions[0].shown if questions else ticket.subject, text)]
            )
            answers = self._ask(ticket, decision, asked, name_questions=len(asked) > 1)
            if not answers.reliable and not ORDER_ID.search(text):
                return _needs_person(decision, answers.open_questions), _Answers()
            return decision, answers

        independent = [q for q in questions if not q.is_about_the_request]
        if Intent.GENERAL_ENQUIRY not in intents:
            return decision, _Answers(to_check=[q.shown for q in independent])
        if not independent:
            why = "The ticket contains something general, but it is not clear which part. Read all of it."
            shown = " ".join(q.shown for q in questions) or ticket.subject
            return decision, _Answers(open_questions=[OpenQuestion(question=shown, why=why)])
        asked = [_Asked(q.shown, q.shown) for q in independent]
        answers = self._ask(ticket, decision, asked, name_questions=True)
        return decision, answers._replace(
            to_check=[q.shown for q in questions if q.is_about_the_request]
        )

    def _ask(
        self,
        ticket: Ticket,
        decision: TicketDecision,
        asked: "list[_Asked]",
        *,
        name_questions: bool,
    ) -> "_Answers":
        """Each question gets its own check, so that a good answer cannot hide a missing one.

        With name_questions, the reply repeats the question. A short "Yes" could otherwise be
        read as the answer to something that is still open.
        """
        evidence = _evidence(decision)
        reliable: list[Answered] = []
        still_open = []
        for number, question in enumerate(asked):
            why = None
            if number >= MAX_ANSWERS:
                why = f"Only the first {MAX_ANSWERS} questions are answered automatically."
            else:
                try:
                    answer = self._assistant.answer(question.text, evidence)
                except LLMOutputError:
                    why = "The AI answer failed the checks, so it is not shown."
                except (LLMError, KnowledgeIndexError) as error:
                    reason = f"The question could not be answered. {error}"
                    raise _failure(ticket, reason) from error
                else:
                    if not answer.answerable:
                        why = "The help pages do not answer it."
                    elif claims_an_action(answer.answer):
                        why = "The AI answer claims that something was done, so it is not shown."
                    else:
                        reliable.append(Answered(answer, question.shown if name_questions else None))
                        if admits_a_gap(answer.answer):
                            why = "The answer says that it does not cover everything."
            if why:
                still_open.append(OpenQuestion(question=question.shown, why=why))
        return _Answers(reliable, still_open, asked=[q.shown for q in asked])

    def _outcome(
        self,
        ticket: Ticket,
        decision: TicketDecision | None,
        plan: ActionPlan | None,
        answers: "_Answers | None" = None,
        *,
        already_recorded: bool,
    ) -> TicketOutcome:
        """Read back what is saved, and write the reply from that."""
        answers = answers or _Answers()
        triage = decision.triage if decision else None
        saved = read_saved(ticket, _order_ids(ticket, triage), self._database)
        review_id = next(
            (r.action_id for r in saved.records if r.action_type == ActionType.ESCALATION), None
        )
        if review_id is not None and answers.asked:
            # The last check found a reason for a review, so the reply contains no answer.
            answers = _Answers(to_check=[*answers.asked, *answers.to_check])
        try:
            reply = draft_reply(
                saved,
                today=self._today,
                plan=plan,
                missing=decision.missing if decision else (),
                intents=all_intents(triage),
                answers=answers.reliable or ([Answered(not_found())] if answers.open_questions else []),
                is_complete=not answers.open_questions,
            )
            if reply.text is None and answers.open_questions:
                why = " ".join(dict.fromkeys(item.why for item in answers.open_questions))
                reply = reply.model_copy(update={"held_back_because": why})
        except ReplyError as error:
            if not saved.records:
                raise
            # The saved result stays valid. Only the text is missing.
            logger.error("Ticket %s: no reply (%s)", ticket.ticket_id, error)
            reply = ReplyDraft(text=None, held_back_because=f"No reply could be written. {error}")

        logger.info("Ticket %s: %d record(s) saved", ticket.ticket_id, len(saved.records))
        return TicketOutcome(
            ticket_id=ticket.ticket_id,
            decision=decision,
            plan=plan,
            records=saved.records,
            review_id=review_id,
            already_recorded=already_recorded,
            reply=reply,
            open_questions=answers.open_questions,
            questions_to_check=answers.to_check,
        )


def create_pipeline(settings: Settings | None = None) -> TicketPipeline:
    """Create the pipeline with live AI from the app's settings.

    Raises ConfigurationError without an API key, or KnowledgeIndexError if the internal guide
    cannot be read.
    """
    settings = settings or get_settings()
    return TicketPipeline(
        workflow=create_workflow(settings),
        assistant=create_assistant(settings),
        database=Database(settings.database_path),
        today=settings.today,
    )


def format_outcome(ticket: Ticket, outcome: TicketOutcome) -> str:
    """Describe the result for a person. Leaves out the customer's email address."""
    lines = [f"Ticket {ticket.ticket_id}: {ticket.subject}", ticket.body, ""]
    if outcome.already_recorded:
        lines += ["This ticket had already been saved. Nothing was added, and this is the saved result."]
    if outcome.plan and outcome.decision:
        lines.append(f"DECISION: {outcome.plan.decision} (rule: {outcome.decision.decided_by})")
        lines += [f"  Held back: {hold}" for hold in outcome.plan.holds]
        for planned in outcome.plan.actions:
            request, result = planned.action.request, planned.action.result
            reasons = " ".join(reason.message for reason in result.reasons)
            lines.append(f"  {request.action_type} for {request.order_id or 'no order'}: {result.verdict}. {reasons}")

    lines += ["", "SAVED IN THE DATABASE (no money is paid, and nobody is contacted):"]
    for record in outcome.records:
        about = " ".join(filter(None, [record.order_id or "no order", record.sku]))
        lines.append(
            f"  action {record.action_id}: {record.action_type} · {about} · ₹{record.amount_inr:,} · {record.status}"
        )
    if not outcome.records:
        lines.append("  nothing, because this ticket needs no action")
    if outcome.review_id is not None:
        lines.append(f"  Review: python -m app.review_cli show {outcome.review_id}")

    if outcome.open_questions:
        lines += ["", "!!! OPEN FOR A PERSON. This is not stored, so handle it now:"]
        lines += [f"!!!   {item.question}\n!!!     {item.why}" for item in outcome.open_questions]
    if outcome.questions_to_check:
        lines += ["", "CHECK that the customer gets an answer to this too. No AI answered it separately:"]
        lines += [f"  ? {question}" for question in outcome.questions_to_check]
        if outcome.already_recorded:
            lines.append("  Which questions were open in the first run is not stored.")

    reply = outcome.reply
    lines += ["", f"REPLY DRAFT (not sent; {'includes an AI answer' if reply.uses_ai else 'fixed text, no AI'}):"]
    if reply.text is None:
        lines.append(f"  None. A person must write it. {reply.held_back_because}")
    else:
        lines += [f"  | {line}" for line in reply.text.split("\n")]
        lines += [f"  Source: {p.title} > {p.section}" for p in reply.citations]
    return "\n".join(lines)


def _failure(ticket: Ticket, reason: str) -> TechnicalFailureError:
    logger.warning("Ticket %s: technical failure, nothing saved", ticket.ticket_id)
    return TechnicalFailureError(
        f"{reason}\nNothing was saved for ticket {ticket.ticket_id}, so it can be tried again. If it "
        "is about safety or cannot wait, a person must read it now."
    )


# --- Questions ----------------------------------------------------------------

MAX_ANSWERS = 3  # limits the cost of a message full of questions


class _Asked(NamedTuple):
    shown: str  # to the operator
    text: str  # to the answer model


class _Answers(NamedTuple):
    reliable: list[Answered] = []
    open_questions: list[OpenQuestion] = []
    to_check: list[str] = []
    asked: list[str] = []  # all questions that were sent to the answer model


class Question(NamedTuple):
    """One question of the customer, which can have several sentences."""

    shown: str
    with_background: str  # with the statements before it
    is_about_the_request: bool  # "Can I return it?" belongs to the request, not to the help pages


# The end of a sentence. The "." in "Rs. 500" and "no. 5" is not one.
_SENTENCE = re.compile(r"(?<=[?!।])\s+|(?<=\.)(?<!\brs\.)(?<!\bno\.)\s+|\n+", re.IGNORECASE)
# Questions without a question mark: "Please tell me whether you ship to Nepal."
_ASKS = re.compile(
    r"\b(?:tell\s+me|let\s+me\s+know|like\s+to\s+know|want\s+to\s+know|wondering|"
    r"bata(?:o|iye|\s+do|\s+dijiye))\s+(?:me\s+)?(?:if|whether|how|what|when|where|which|who|why|about)\b",
    re.IGNORECASE,
)
# These words need the sentence before them: "Is there a maximum for it?" The same words often
# refer to nothing: "Is it possible to pay by EMI?", "Is there a gift box?", "lamps that glow".
_REFERS_BACK = re.compile(
    r"\b(?:"
    r"its?(?!\s+(?:also\s+)?(?:possible|okay|ok|true|safe|allowed|easy)\s+(?:to|if|that|for)\b)"
    r"|they|them|(?<!\bis\s)(?<!\bare\s)there|(?:this|that|another|the\s+other)\s+ones?"
    r"|(?:is|are|for|with|of|on|about|do|does|can|will|like|than)\s+(?:this|that|these|those)"
    r"(?=\W*$|\s+(?:work|apply|mean|cost|include|happen|possible|also|too|for|in|to|by|be|free|available)\b)"
    r"|iska|iske|iski|uska|uske|uski|yeh|woh"
    r")\b",
    re.IGNORECASE,
)
# "What do I do?" says nothing on its own either.
_NO_TOPIC = re.compile(
    r"^\W*(?:(?:and|so|also|then|but|please|hi|hello|now)\W+)*(?:why(?:\s+not)?|how|really|when|"
    r"how\s+(?:much|long|come)|what\s+(?:now|next|(?:do|should|can)\s+i\s+do(?:\s+now)?|are\s+my\s+options)|"
    r"(?:can|could|will|would)\s+you\s+(?:please\s+)?help(?:\s+me)?)\W*$",
    re.IGNORECASE,
)
_OWN_ORDER = re.compile(
    r"\b(?:my|mera|meri|mere)\s+(?:\w+\s+)?(?:orders?|parcels?|packages?|delivery|refund|replacement|"
    r"money|payment|paisa|paise)\b",
    re.IGNORECASE,
)


def find_questions(text: str) -> list[Question]:
    """Find the questions in a ticket with fixed rules. No AI is involved.

    A sentence that needs the question before it ("Is there a maximum for it?") continues that
    question. One that stands alone is an independent question. A question that names the
    customer's own order, or needs a statement before it, is about the request itself.
    """
    known = split_questions(text)  # also finds questions without a question mark
    groups: list[tuple[list[str], list[str], bool]] = []  # (background, sentences, about request)
    background: list[str] = []
    for sentence in filter(None, (part.strip() for part in _SENTENCE.split(text))):
        for clause in _clauses(sentence):
            if not ("?" in clause or _ASKS.search(clause) or any(part in clause for part in known)):
                background.append(clause)
                continue
            names_order = bool(ORDER_ID.search(clause) or _OWN_ORDER.search(clause))
            continues = bool(_REFERS_BACK.search(clause) or _NO_TOPIC.search(clause))
            if continues and not names_order and groups and not background:
                groups[-1][1].append(clause)
            else:
                groups.append((background, [clause], names_order or continues))
            background = []

    found: dict[str, Question] = {}
    for before, sentences, is_about_the_request in groups:
        shown = " ".join(sentences)
        key = " ".join(re.findall(r"\w+", shown.casefold()))  # the subject often repeats the text
        found.setdefault(key, Question(shown, " ".join([*before, shown]), is_about_the_request))
    return list(found.values())


def _clauses(sentence: str) -> list[str]:
    """Split "Do you take cards and do you ship to Nepal?", but only if no words get lost."""
    parts = split_questions(sentence)
    left_out = len(sentence.split()) - sum(len(part.split()) for part in parts)
    return parts if len(parts) > 1 and left_out <= 2 * (len(parts) - 1) else [sentence]


def _needs_person(decision: TicketDecision, unanswered: list[OpenQuestion]) -> TicketDecision:
    """The same decision as an escalation. It has no actions, so nothing can be approved."""
    rule = DecisionRule.NO_EVIDENCE
    reasons = " ".join(dict.fromkeys(item.why for item in unanswered))
    comment = decision.reasoning.partition("\n\n")[2]  # the agent's, if there is one
    return TicketDecision.model_validate(
        dict(decision)
        | {
            "decision": Decision.ESCALATE,
            "decided_by": rule,
            "reasoning": "\n\n".join(filter(None, [f"{EXPLANATIONS[rule]} {reasons}", comment])),
        }
    )


def _evidence(decision: TicketDecision) -> list[RetrievedPassage]:
    """What was already found for this ticket. What the agent cited comes first."""
    found = {passage.chunk_id: passage for passage in [*decision.citations, *decision.passages]}
    return list(found.values())


def _order_ids(ticket: Ticket, triage: TriageResult | None) -> list[str]:
    """Only IDs that are written in the ticket."""
    if triage is None:
        return []
    return clean_entities(triage.entities, f"{ticket.subject}\n{ticket.body}").order_ids
