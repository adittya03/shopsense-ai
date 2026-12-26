"""Tests for the way from a ticket to a saved result and a reply. Offline, temporary databases."""

import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from app import pipeline as pipeline_module
from app.agent import workflow
from app.agent.replies import (
    ALSO_ASKED,
    GENERAL_NOTE,
    NOT_COMPLETE,
    NOTHING_YET,
    ReplyError,
)
from app.config import Settings
from app.database import Database, DatabaseError
from app.llm import LLMConfigurationError, LLMOutputError, LLMUnavailableError
from app.pipeline import (
    INCOMPLETE_CHECK,
    NotReadyError,
    TechnicalFailureError,
    TicketPipeline,
    find_questions,
    format_outcome,
)
from app.rag.assistant import KnowledgeAssistant
from app.rag.generator import GroundedAnswer, create_generator, not_found
from app.rag.ingest import KnowledgeIndexError
from tests.fake_openai import text_reply
from tests.test_agent_executor import LAMPS, TICKETS, new_ticket, sql
from tests.test_agent_replies import SAYS
from tests.test_agent_tools import TODAY, passage
from tests.test_agent_workflow import (
    FakeAgent,
    FakeClassifier,
    FakeRetriever,
    looks_up,
    request_in,
    triaged,
)
from tests.test_database import (
    all_rows,
    as_older_version,
    escalate,
    fail,
    journal_mode,  # noqa: F401 (a fixture)
    together,
    watch_statements,
)
from tests.test_review_decision import decide, no, yes

PROJECT = Path(pipeline_module.__file__).parent.parent
REAL_CONNECT = sqlite3.connect
TROUBLE = [
    LLMUnavailableError("OpenAI did not answer."),
    LLMConfigurationError("The key was refused."),
    LLMOutputError("The output was incomplete."),
    KnowledgeIndexError("The index is missing."),
]


# --- Helpers ------------------------------------------------------------------


class FakeAssistant:
    """Stands in for KnowledgeAssistant and counts its calls."""

    def __init__(self, result=None):
        self.result = result or GroundedAnswer(answerable=True, answer="AI ANSWER", citations=[passage("a#x")])
        self.questions, self.evidence = [], []

    def answer(self, question, passages):
        self.questions.append(question)
        self.evidence.append([passage.chunk_id for passage in passages])
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def pipeline_for(database, ticket_id, *, classifier=None, retriever=None, agent=None, assistant=None):
    """The real workflow, executor and replies. Only the AI answers are scripted."""
    expected = TICKETS[ticket_id].expected
    cited = [f"{doc}#x" for doc in expected.source_doc_ids if doc != "support-escalation-guide"]
    made = TicketPipeline(
        workflow.TicketWorkflow(
            classifier or FakeClassifier(triaged(expected.primary_intent, urgency=expected.urgency, order_ids=expected.order_ids)),
            retriever or FakeRetriever([passage(chunk_id) for chunk_id in cited]),
            agent or FakeAgent(*[looks_up(i) for i in expected.order_ids], proposals=request_in(ticket_id), cited=cited),
            database,
            TODAY,
        ),
        assistant or FakeAssistant(),
        database,
        TODAY,
    )
    return made


class MustNotBeUsed:
    """Any use of an AI part fails the test."""

    def __getattr__(self, name):
        pytest.fail(f"the AI was asked ({name})")


def without_ai(database):
    unused = MustNotBeUsed()
    return TicketPipeline(workflow.TicketWorkflow(unused, unused, unused, database, TODAY), unused, database, TODAY)


# --- The whole way ------------------------------------------------------------


@pytest.mark.parametrize("ticket_id", TICKETS)
def test_every_sample_ticket_from_text_to_reply(database, ticket_id):
    ticket, expected = TICKETS[ticket_id], TICKETS[ticket_id].expected
    assistant = FakeAssistant()
    outcome = pipeline_for(database, ticket_id, assistant=assistant).process(ticket)
    assert outcome.plan.decision == expected.decision and not outcome.already_recorded
    assert [record.action_type for record in outcome.records] == expected.action_types
    assert sum(record.amount_inr for record in outcome.records) == expected.amount_inr
    assert outcome.records == database.list_actions(ticket_id=ticket_id)
    assert all(words in outcome.reply.text for words in SAYS[ticket_id])
    is_general = "AI ANSWER" in SAYS[ticket_id]
    assert len(assistant.questions) == is_general == outcome.reply.uses_ai
    assert (outcome.review_id is not None) == (expected.decision == "escalate")


def test_answer_uses_the_passages_of_the_investigation(database):
    """What the agent cited comes first. There is no second search."""
    retriever = FakeRetriever([passage("refunds#x"), passage("returns-policy#x"), passage("electronics-warranty#x")])
    agent = FakeAgent(("search_knowledge", {"question": "x"}), cited=["electronics-warranty#x"])
    assistant = FakeAssistant()
    pipeline_for(database, "T-020", retriever=retriever, agent=agent, assistant=assistant).process(TICKETS["T-020"])
    assert assistant.evidence == [["electronics-warranty#x", "refunds#x", "returns-policy#x"]]
    assert len(retriever.searches) == 2  # by the workflow and by the agent, not for the reply


def test_ticket_review_decision_and_reply(database):
    """From the customer's text to the reply after a person has approved."""
    ticket = TICKETS["T-015"]
    first = pipeline_for(database, "T-015").process(ticket)
    assert first.reply.text.count(NOTHING_YET) == 1 and database.total_returned_inr("SS-1056") == 0
    decide(database, first.review_id, yes())
    second = without_ai(database).process(ticket)
    assert second.already_recorded and second.decision is None and second.review_id == first.review_id
    assert "A refund of ₹6,097" in second.reply.text and NOTHING_YET not in second.reply.text


def test_rejection_is_remembered_in_the_next_ticket(database):
    """T-001 asks for a refund that policy allows, but a person said no before."""
    first = new_ticket("T-0", "SS-1042", email=TICKETS["T-001"].customer_email)
    agent = FakeAgent(looks_up("SS-1042"), proposals=request_in("T-001"), decision="escalate")
    decide(database, pipeline_for(database, "T-001", agent=agent).process(first).review_id, no())
    outcome = pipeline_for(database, "T-001").process(TICKETS["T-001"])
    assert outcome.decision.decision == "resolve" and outcome.plan.decision == "escalate"
    assert outcome.review_id and "approved." not in outcome.reply.text and NOTHING_YET in outcome.reply.text


# --- Preflight ----------------------------------------------------------------


def assert_not_started(database, error, match):
    """Neither AI nor saving. The same check with every AI part forbidden."""
    before = database.path.read_bytes()
    with pytest.raises(error, match=match):
        without_ai(database).process(TICKETS["T-001"])
    assert database.path.read_bytes() == before


@pytest.mark.parametrize("name", ["action_cannot_be_changed", "closed_review_is_final", "decision_against_a_remedy_is_remembered"])
def test_missing_protection_stops_before_the_ai(database, name):
    sql(f"DROP TRIGGER {name}")(database)
    assert_not_started(database, DatabaseError, f"such as {name}")


def test_older_database_stops_before_the_ai(database):
    as_older_version(database, 33)
    assert_not_started(database, DatabaseError, "--upgrade")


@pytest.mark.parametrize("order_id", [None, "SS-1059"], ids=["no order", "with an order"])
def test_older_escalation_stops_before_the_ai(database, order_id):
    waiting = escalate(database, "T-OLD", order_id)
    assert_not_started(database, NotReadyError, rf"action {waiting.action_id}\)")


def test_missing_database_stops_and_is_not_created(tmp_path):
    database = Database(tmp_path / "missing.db")
    with pytest.raises(DatabaseError, match="There is no database"):
        without_ai(database).process(TICKETS["T-001"])
    assert not database.path.exists()


# --- Technical failures -------------------------------------------------------


class Broken:
    def __init__(self, error):
        self.classify = self.search = self.draft = self._raise
        self.error = error

    def _raise(self, *args, **kwargs):
        raise self.error


@pytest.mark.parametrize("error", TROUBLE, ids=lambda error: type(error).__name__)
@pytest.mark.parametrize("part", ["classifier", "retriever", "agent"])
@pytest.mark.parametrize("ticket_id", ["T-001", "T-015"])
def test_technical_failure_saves_nothing_and_can_be_repeated(database, ticket_id, part, error):
    """The verified problem: this used to become a permanent escalation that blocked the order."""
    before = database.path.read_bytes()
    with pytest.raises(TechnicalFailureError) as failure:
        pipeline_for(database, ticket_id, **{part: Broken(error)}).process(TICKETS[ticket_id])
    assert str(error) in str(failure.value) and "Nothing was saved" in str(failure.value)
    assert "a person must read it now" in str(failure.value)
    assert database.path.read_bytes() == before

    outcome = pipeline_for(database, ticket_id).process(TICKETS[ticket_id])  # the AI works again
    assert [r.action_type for r in outcome.records] == TICKETS[ticket_id].expected.action_types


def test_failure_in_the_middle_of_the_investigation(database):
    """The agent had already read the order and suggested a refund."""
    before = database.path.read_bytes()
    agent = FakeAgent(looks_up("SS-1042"), proposals=request_in("T-001"), error=TROUBLE[0])
    with pytest.raises(TechnicalFailureError):
        pipeline_for(database, "T-001", agent=agent).process(TICKETS["T-001"])
    assert database.path.read_bytes() == before


UNAVAILABLE = [error for error in TROUBLE if not isinstance(error, LLMOutputError)]


@pytest.mark.parametrize("error", UNAVAILABLE, ids=lambda error: type(error).__name__)
def test_failure_while_answering_a_question(database, error):
    before = all_rows(database)
    with pytest.raises(TechnicalFailureError, match="could not be answered"):
        pipeline_for(database, "T-020", assistant=FakeAssistant(error)).process(TICKETS["T-020"])
    assert all_rows(database) == before
    assert pipeline_for(database, "T-020").process(TICKETS["T-020"]).reply.text


def test_evidence_that_could_not_be_checked_is_a_technical_failure(database, monkeypatch):
    def broken(*args, **kwargs):
        raise DatabaseError("locked")

    monkeypatch.setattr(workflow, "_find_changed_facts", broken)
    before = all_rows(database)
    with pytest.raises(TechnicalFailureError, match=INCOMPLETE_CHECK) as failure:
        pipeline_for(database, "T-015").process(TICKETS["T-015"])
    assert "Because." not in str(failure.value)  # the agent's own words are not repeated
    assert all_rows(database) == before
    monkeypatch.undo()
    assert pipeline_for(database, "T-015").process(TICKETS["T-015"]).review_id


def test_ticket_without_text(database):
    empty = TICKETS["T-001"].model_copy(update={"subject": " ", "body": " "})
    error = workflow.EmptyTicketError("Ticket T-001 has no text.")
    with pytest.raises(TechnicalFailureError, match="has no text"):
        pipeline_for(database, "T-001", classifier=Broken(error)).process(empty)
    assert len(database.list_actions()) == 1


def test_programming_error_is_not_hidden(database):
    before = all_rows(database)
    with pytest.raises(KeyError):
        pipeline_for(database, "T-001", agent=Broken(KeyError("mistake"))).process(TICKETS["T-001"])
    assert all_rows(database) == before


@pytest.mark.parametrize("ticket_id", ["T-001", "T-015"])
def test_failure_at_any_step_saves_all_or_nothing(database, tmp_path, monkeypatch, ticket_id):
    """Every BEGIN, statement that writes, and COMMIT, from the preflight to reading back."""
    ticket, empty, original = TICKETS[ticket_id], all_rows(database), database.path.read_bytes()
    complete = {"nothing": 0, "everything": 0}
    for statements in range(1, 40):
        copy = Database(tmp_path / f"{statements}.db")
        copy.path.write_bytes(original)
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", watch_statements(fail, statements))
            try:
                outcome = pipeline_for(copy, ticket_id).process(ticket)
            except TechnicalFailureError:
                assert all_rows_later(copy, monkeypatch) == empty  # it says that nothing was saved
            except DatabaseError:
                pass  # in the preflight, or while reading back
            else:
                break
        rows = all_rows(copy)
        complete["nothing" if rows == empty else "everything"] += 1
        again = pipeline_for(copy, ticket_id).process(ticket)
        assert again.already_recorded == (rows != empty)
        assert [r.action_type for r in again.records] == ticket.expected.action_types and again.reply.text
        assert len(copy.list_actions(ticket_id=ticket_id)) == 1  # never twice
    assert outcome.records and complete["nothing"] >= 4 and complete["everything"] >= 1


def all_rows_later(database, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sqlite3, "connect", REAL_CONNECT)
        return all_rows(database)


# --- Exactly once -------------------------------------------------------------


@pytest.mark.parametrize("ticket_id", ["T-001", "T-007", "T-010", "T-015"])
def test_second_run_asks_no_ai_and_changes_nothing(database, ticket_id):
    first = pipeline_for(database, ticket_id).process(TICKETS[ticket_id])
    before = database.path.read_bytes()
    second = without_ai(database).process(TICKETS[ticket_id])
    assert second.already_recorded and second.records == first.records
    assert re.findall(r"₹[\d,]+", second.reply.text) == re.findall(r"₹[\d,]+", first.reply.text)
    assert database.path.read_bytes() == before


def test_the_same_ticket_at_the_same_moment(database, journal_mode):  # noqa: F811
    results = together(*[lambda: pipeline_for(database, "T-001").process(TICKETS["T-001"])] * 4)
    assert not any(isinstance(result, Exception) for result in results)
    assert sum(not result.already_recorded for result in results) == 1
    assert database.total_returned_inr("SS-1042") == 1_799
    assert {result.reply.text for result in results} == {results[0].reply.text}


def test_result_that_was_saved_without_a_reply(database, monkeypatch):
    """The program stops between saving and replying. The next run writes the reply."""
    pipeline = pipeline_for(database, "T-001")
    with monkeypatch.context() as patch:
        patch.setattr(pipeline_module, "draft_reply", lambda *args, **kwargs: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            pipeline.process(TICKETS["T-001"])
    assert database.total_returned_inr("SS-1042") == 1_799
    assert "refund of ₹1,799" in without_ai(database).process(TICKETS["T-001"]).reply.text


def test_missing_reply_does_not_undo_what_is_saved(database):
    pipeline_for(database, "T-007").process(TICKETS["T-007"])
    sql("UPDATE orders SET status = 'processing' WHERE order_id = 'SS-1048'")(database)
    outcome = without_ai(database).process(TICKETS["T-007"])
    assert outcome.records and outcome.reply.text is None and "No reply" in outcome.reply.held_back_because
    assert outcome.needs_person


def test_saved_ticket_is_not_shown_to_somebody_else(database):
    pipeline_for(database, "T-001").process(TICKETS["T-001"])
    other = TICKETS["T-001"].model_copy(update={"customer_email": "stranger@example.com"})
    with pytest.raises(ReplyError, match="another customer"):
        without_ai(database).process(other)


# --- Limits of this module ----------------------------------------------------


def test_logs_contain_no_personal_data(database, caplog):
    caplog.set_level("DEBUG")
    for ticket_id in ("T-001", "T-015"):
        pipeline_for(database, ticket_id).process(TICKETS[ticket_id])
    with pytest.raises(TechnicalFailureError):
        pipeline_for(database, "T-002", agent=Broken(TROUBLE[0])).process(TICKETS["T-002"])
    logged = "\n".join(r.getMessage() for r in caplog.records if r.name.startswith("app."))
    assert "nothing saved" in logged and "record(s) saved" in logged
    assert "@" not in logged and "smashed" not in logged and "₹" not in logged


def test_pipeline_has_no_policy_and_decides_no_review():
    source = Path(pipeline_module.__file__).read_text(encoding="utf-8")
    for word in ("review_decision", "decide_review", "close_review", "save_review", "record_action", ".transaction(",
                 "business_rules", "evaluate_request", "check_proposals", "sqlite3"):  # fmt: skip
        assert word not in source, word


def test_agent_cannot_start_the_pipeline():
    for path in (PROJECT / "app" / "agent").rglob("*.py"):
        if path.name != "__main__.py":  # the command that a person starts
            source = path.read_text(encoding="utf-8")
            assert "app.pipeline" not in source and "TicketPipeline" not in source, path


def test_pipeline_does_not_load_the_human_decision():
    program = "import sys, app.pipeline; print('app.review_decision' in sys.modules, 'app.review_cli' in sys.modules)"
    done = subprocess.run([sys.executable, "-B", "-c", program], cwd=PROJECT, capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["False", "False"]


def test_scripted_request_is_the_expected_one():
    """So that the tests about lamps really concern the order in T-015."""
    assert request_in("T-015")[0]["order_id"] == LAMPS["order_id"] == "SS-1056"


# --- Questions beside a request, and questions without a reliable answer ------

COD = "Do you accept cash on delivery?"
NEPAL = "Do you ship to Nepal?"
YES = GroundedAnswer(answerable=True, answer="Yes, we do.", citations=[passage("payments#x")])
CLAIM = GroundedAnswer(answerable=True, answer="Your refund has been approved.", citations=[passage("refunds#x")])
PARTLY = GroundedAnswer(answerable=True, answer="Yes. I cannot confirm the fee.", citations=[passage("payments#x")])
UNRELIABLE = {"not found": not_found(), "claim": CLAIM, "failed check": LLMOutputError("An invented source.")}


class Answers:
    """Answers every question by a word in it. The same questions always get the same answers."""

    def __init__(self, **by_word):
        self.by_word, self.questions = by_word, []

    def answer(self, question, passages):
        self.questions.append(question)
        [result] = [result for word, result in self.by_word.items() if word in question]
        if isinstance(result, Exception):
            raise result
        return result


def with_text(ticket_id, text, subject="Help"):
    return TICKETS[ticket_id].model_copy(update={"subject": subject, "body": text})


def handle(database, ticket_id, text, *secondary, assistant, **options):
    """Process a sample ticket with another text. Triage also finds the secondary intents."""
    expected = TICKETS[ticket_id].expected
    triage = triaged(expected.primary_intent, *secondary, urgency=expected.urgency, order_ids=expected.order_ids)
    made = pipeline_for(database, ticket_id, classifier=FakeClassifier(triage), assistant=assistant, **options)
    return made.process(with_text(ticket_id, text))


BROKEN = "Order SS-1042 arrived broken. Please refund me."


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # One question in several sentences
        (f"{COD} Is there a maximum for it?", [f"{COD} Is there a maximum for it?"]),
        (f"{COD} Does that work for Nepal?", [f"{COD} Does that work for Nepal?"]),
        ("Do you gift wrap? How much? Why not?", ["Do you gift wrap? How much? Why not?"]),
        (f"I live in Kathmandu.\nI like lamps. {NEPAL}", [NEPAL]),
        (f"{NEPAL}\ndo you ship to nepal", [NEPAL]),
        # Independent questions
        (f"{COD} {NEPAL}", [COD, NEPAL]),
        (f"Do you take cards and {NEPAL.lower()}", ["Do you take cards", NEPAL.lower()]),
        (f"{COD} Is it possible to pay by EMI?", [COD, "Is it possible to pay by EMI?"]),
        (f"{COD} Do you sell lamps that are waterproof?", [COD, "Do you sell lamps that are waterproof?"]),
        (f"{COD} Is there weekend delivery?", [COD, "Is there weekend delivery?"]),
        (f"{COD} Are you open this Sunday?", [COD, "Are you open this Sunday?"]),
        ("Kya aap Nepal bhejte ho? COD milega kya?", ["Kya aap Nepal bhejte ho?", "COD milega kya?"]),
        # Without a question mark
        ("Please tell me whether you ship to Nepal.", ["Please tell me whether you ship to Nepal."]),
        # Nothing may get lost where a sentence cannot be split cleanly
        ("Do you ship to Nepal and what are my options?", ["Do you ship to Nepal and what are my options?"]),
        # No question
        ("The lamp is lovely. Please refund SS-1042.", []),
        ("I paid Rs. 500 for no. 5.", []),
        ("", []),
    ],
)
def test_questions_in_a_ticket(text, expected):
    assert [question.shown for question in find_questions(text)] == expected


@pytest.mark.parametrize(
    ("text", "about_the_request"),
    [
        ("The box is unopened. Can I return it?", True),
        ("It smokes! What do I do??", True),
        ("It broke. What are my options?", True),
        ("Where is order SS-1058?", True),
        ("When will my parcel arrive?", True),
        (f"{BROKEN} Also, do you accept cash on delivery?", False),
        (f"{BROKEN} {NEPAL}", False),
        (f"{BROKEN} Is it possible to pay by EMI?", False),
    ],
)
def test_question_about_the_request_itself(text, about_the_request):
    [question] = find_questions(text)
    assert question.is_about_the_request == about_the_request


def test_question_after_a_request_is_not_a_continuation_of_the_one_before_it():
    found = find_questions(f"{NEPAL} Please refund SS-1042. How long will it take?")
    assert [(q.shown, q.is_about_the_request) for q in found] == [(NEPAL, False), ("How long will it take?", True)]


def test_action_and_an_answered_question(database):
    assistant = Answers(cash=YES)
    outcome = handle(database, "T-001", f"{BROKEN} {COD}", "general_enquiry", assistant=assistant)
    assert assistant.questions == [COD]  # without the request, which is not a question for the help pages
    assert [(r.action_type, r.amount_inr, r.status) for r in outcome.records] == [("refund", 1_799, "completed")]
    text = outcome.reply.text
    assert text.index("refund of ₹1,799") < text.index(ALSO_ASKED) < text.index("Yes, we do.")
    assert NOT_COMPLETE not in text and GENERAL_NOTE not in text
    assert not outcome.needs_person and not outcome.open_questions and outcome.review_id is None
    assert "!!!" not in shown(outcome)


@pytest.mark.parametrize("result", UNRELIABLE.values(), ids=UNRELIABLE)
def test_action_and_a_question_without_a_reliable_answer(database, result):
    """The action is saved and not blocked. A person is told, and the reply does not hide it."""
    outcome = handle(database, "T-001", f"{BROKEN} {COD}", "general_enquiry", assistant=Answers(cash=result))
    assert [(r.action_type, r.status) for r in outcome.records] == [("refund", "completed")]
    assert outcome.review_id is None and database.list_open_reviews() == []
    assert database.total_returned_inr("SS-1042") == 1_799

    assert outcome.needs_person and [item.question for item in outcome.open_questions] == [COD]
    assert "refund of ₹1,799" in outcome.reply.text and NOT_COMPLETE in outcome.reply.text
    assert ALSO_ASKED not in outcome.reply.text and not outcome.reply.uses_ai
    output = shown(outcome)
    assert "!!! OPEN FOR A PERSON" in output and f"!!!   {COD}" in output
    assert output.index("!!! OPEN") < output.index("REPLY DRAFT")


def test_one_good_answer_does_not_hide_a_missing_one(database):
    assistant = Answers(cash=YES, Nepal=not_found())
    outcome = handle(database, "T-001", f"{BROKEN} {COD} {NEPAL}", "general_enquiry", assistant=assistant)
    assert assistant.questions == [COD, NEPAL]
    # A bare "Yes, we do." could be read as the answer to the question that is still open.
    assert f"Your question: “{COD}”\nYes, we do." in outcome.reply.text
    assert NOT_COMPLETE in outcome.reply.text and "Nepal" not in outcome.reply.text
    assert [item.question for item in outcome.open_questions] == [NEPAL]


def test_answer_that_admits_a_gap_is_used_but_stays_open(database):
    outcome = handle(database, "T-020", COD, assistant=Answers(cash=PARTLY))
    assert "I cannot confirm the fee." in outcome.reply.text and NOT_COMPLETE in outcome.reply.text
    assert outcome.needs_person and "does not cover everything" in outcome.open_questions[0].why
    assert outcome.records == []


def test_general_ticket_with_one_open_question_keeps_the_answer(database):
    before = all_rows(database)
    outcome = handle(database, "T-020", f"{COD} {NEPAL}", assistant=Answers(cash=YES, Nepal=not_found()))
    assert f"Your question: “{COD}”\nYes, we do." in outcome.reply.text
    assert NOT_COMPLETE in outcome.reply.text and "Nepal" not in outcome.reply.text
    assert outcome.needs_person and [item.question for item in outcome.open_questions] == [NEPAL]
    assert all_rows(database) == before


@pytest.mark.parametrize("result", UNRELIABLE.values(), ids=UNRELIABLE)
def test_general_question_without_a_reliable_answer_gets_a_review(database, result):
    outcome = handle(database, "T-020", COD, assistant=Answers(cash=result))
    assert (outcome.decision.decision, outcome.decision.decided_by) == ("escalate", "no_evidence")
    assert outcome.needs_person and outcome.review_id
    review = database.get_review(outcome.review_id)
    assert review.actions == [] and review.opened_because == "no_evidence" and COD in review.ticket_text
    assert "A person will look at it" in outcome.reply.text and "approved." not in outcome.reply.text
    assert "Every check passed" not in outcome.decision.reasoning and "Because." in outcome.decision.reasoning
    again = without_ai(database).process(with_text("T-020", COD))
    assert again.needs_person and again.records == outcome.records and again.questions_to_check == []


@pytest.mark.parametrize("result", UNRELIABLE.values(), ids=UNRELIABLE)
def test_open_question_about_an_own_order_never_blocks_that_order(database, result):
    """Condition 1: a person is told, but nothing is saved, so a later refund goes through."""
    before = all_rows(database)
    ticket = TICKETS["T-001"].model_copy(
        update={"ticket_id": "T-900", "subject": "Lamp", "body": "I have order SS-1042. How do I dim the lamp?"}
    )
    triage = triaged("general_enquiry", order_ids=["SS-1042"])
    outcome = pipeline_for(
        database,
        "T-001",
        classifier=FakeClassifier(triage),
        agent=FakeAgent(looks_up("SS-1042"), cited=[]),
        assistant=Answers(dim=result),
    ).process(ticket)
    assert outcome.needs_person and outcome.reply.text is None and outcome.reply.held_back_because
    assert outcome.records == [] and all_rows(database) == before
    assert "!!! OPEN FOR A PERSON" in shown(outcome, ticket)

    later = pipeline_for(database, "T-001").process(TICKETS["T-001"])
    assert [(r.action_type, r.status) for r in later.records] == [("refund", "completed")]


def test_unverified_order_id_also_prevents_an_escalation(database):
    """Triage missed the ID, so the code looks at the text itself."""
    before = all_rows(database)
    outcome = handle(database, "T-020", f"About SS-1042. {COD}", assistant=Answers(cash=not_found()))
    assert outcome.needs_person and outcome.records == [] and all_rows(database) == before


@pytest.mark.parametrize("error", UNAVAILABLE, ids=lambda error: type(error).__name__)
def test_technical_failure_in_the_second_question_saves_nothing(database, error):
    before = all_rows(database)
    text = f"{BROKEN} {COD} {NEPAL}"
    with pytest.raises(TechnicalFailureError, match="Nothing was saved") as failure:
        handle(database, "T-001", text, "general_enquiry", assistant=Answers(cash=YES, Nepal=error))
    assert COD not in str(failure.value) and NEPAL not in str(failure.value)
    assert all_rows(database) == before
    again = handle(database, "T-001", text, "general_enquiry", assistant=Answers(cash=YES, Nepal=YES))
    assert not again.already_recorded and database.total_returned_inr("SS-1042") == 1_799


def test_status_or_missing_details_with_a_question(database):
    late = handle(database, "T-006", f"Where is SS-1047? {COD}", "general_enquiry", assistant=Answers(cash=YES))
    assert "SS-1047" in late.reply.text and "Yes, we do." in late.reply.text
    asks = handle(database, "T-030", f"I want to return SS-9999. {COD}", "general_enquiry", assistant=Answers(cash=not_found()))
    assert "could not match" in asks.reply.text and NOT_COMPLETE in asks.reply.text and asks.needs_person
    assert late.records == asks.records == []


def test_general_part_that_cannot_be_found_is_open(database):
    text = "Order SS-1042 arrived broken. Can I get my refund? Your packaging idea interests me."
    outcome = handle(database, "T-001", text, "general_enquiry", assistant=Answers())
    assert outcome.records and outcome.needs_person and NOT_COMPLETE in outcome.reply.text
    assert "not clear which part" in outcome.open_questions[0].why


def test_question_that_triage_did_not_see_is_shown_without_asking_the_ai(database):
    outcome = handle(database, "T-001", f"{BROKEN} {COD}", assistant=Answers())
    assert outcome.questions_to_check == [COD] and not outcome.open_questions
    assert outcome.records and "CHECK that the customer" in shown(outcome) and "!!!" not in shown(outcome)


def test_question_about_the_request_is_shown_beside_a_general_one(database):
    text = f"Order SS-1042 arrived broken. When will my refund arrive? {COD}"
    assistant = Answers(cash=YES)
    outcome = handle(database, "T-001", text, "general_enquiry", assistant=assistant)
    assert assistant.questions == [COD] and outcome.questions_to_check == ["When will my refund arrive?"]
    assert f"“{COD}”\nYes, we do." in outcome.reply.text  # it does not look like an answer about the refund


def test_only_three_questions_are_answered_and_the_others_stay_open(database):
    questions = [COD, NEPAL, "Do you sell gift cards?", "Do you repair speakers?", "Do you ship to Bhutan?"]
    assistant = Answers(cash=YES, Nepal=YES, gift=YES)
    outcome = handle(database, "T-020", " ".join(questions), assistant=assistant)
    assert assistant.questions == [f"Help {COD}", *questions[1:3]]  # the subject is background
    assert [item.question for item in outcome.open_questions] == questions[3:] and outcome.needs_person
    assert outcome.reply.text.count("Your question: ") == 3 and len(outcome.reply.citations) == 1


def test_background_belongs_to_its_question(database):
    assistant = Answers(cash=YES, Kathmandu=YES)
    handle(database, "T-020", f"{COD} I live in Kathmandu. Can you ship a lamp here?", assistant=assistant)
    assert assistant.questions[1] == "I live in Kathmandu. Can you ship a lamp here?"


def test_review_that_waits_gets_no_answer_but_a_notice(database):
    text = f"In order SS-1056 everything is broken. Refund all of it. {COD}"
    outcome = handle(database, "T-015", text, "general_enquiry", assistant=Answers())
    assert outcome.review_id and outcome.needs_person and outcome.questions_to_check == [COD]
    assert not outcome.reply.uses_ai and COD in database.get_review(outcome.review_id).ticket_text


def test_last_check_opens_a_review_after_the_question_was_answered(database):
    """Another ticket is escalated in the meantime, so the refund must wait. The answer is not used."""

    class Meanwhile(Answers):
        def answer(self, question, passages):
            escalate(database, "T-M", "SS-1042")
            return super().answer(question, passages)

    outcome = handle(database, "T-001", f"{BROKEN} {COD}", "general_enquiry", assistant=Meanwhile(cash=YES))
    assert outcome.plan.decision == "escalate" and outcome.review_id
    assert database.total_returned_inr("SS-1042") == 0
    assert not outcome.reply.uses_ai and outcome.questions_to_check == [COD] and not outcome.open_questions


def test_repeated_run_warns_that_open_questions_were_not_stored(database):
    text = f"{BROKEN} {COD}"
    first = handle(database, "T-001", text, "general_enquiry", assistant=Answers(cash=not_found()))
    before = database.path.read_bytes()
    second = without_ai(database).process(with_text("T-001", text))
    assert second.records == first.records and database.path.read_bytes() == before
    assert second.questions_to_check == [COD] and "is not stored" in shown(second)
    assert "refund of ₹1,799" in second.reply.text and COD not in second.reply.text


def test_mixed_ticket_at_the_same_moment_is_saved_once(database, journal_mode):  # noqa: F811
    def one_run():
        return handle(database, "T-001", f"{BROKEN} {COD}", "general_enquiry", assistant=Answers(cash=not_found()))

    results = together(*[one_run] * 4)
    assert not any(isinstance(result, Exception) for result in results)
    assert sum(not result.already_recorded for result in results) == 1
    assert database.total_returned_inr("SS-1042") == 1_799 and database.list_open_reviews() == []


@pytest.mark.parametrize(
    ("reply", "is_answered"),
    [
        ({"answerable": True, "answer": "Yes, we do.", "cited_chunk_ids": ["refunds#x"]}, True),
        ({"answerable": False, "answer": "", "cited_chunk_ids": []}, False),
        ({"answerable": True, "answer": "Yes, we do.", "cited_chunk_ids": ["invented#x"]}, False),
        ({"answerable": True, "answer": "Up to ₹7,777.", "cited_chunk_ids": ["refunds#x"]}, False),
    ],
    ids=["answered", "not answered", "invented source", "invented amount"],
)
def test_the_real_answer_checks_decide_what_the_customer_reads(database, fake_openai, reply, is_answered):
    """Only OpenAI is replaced, by a local server. The assistant cannot search."""
    fake_openai.reply = text_reply(reply)
    assistant = KnowledgeAssistant(MustNotBeUsed(), create_generator(Settings()))
    outcome = handle(database, "T-001", f"{BROKEN} {COD}", "general_enquiry", assistant=assistant)
    assert ("Yes, we do." in outcome.reply.text) == is_answered
    assert (NOT_COMPLETE in outcome.reply.text) == outcome.needs_person == (not is_answered)
    assert "7,777" not in outcome.reply.text and "refund of ₹1,799" in outcome.reply.text
    assert len(outcome.records) == 1


def test_open_questions_are_not_logged(database, caplog):
    caplog.set_level("DEBUG")
    handle(database, "T-001", f"{BROKEN} {COD}", "general_enquiry", assistant=Answers(cash=not_found()))
    assert COD not in caplog.text


def shown(outcome, ticket=TICKETS["T-001"]):
    return format_outcome(ticket.model_copy(update={"subject": "-", "body": "-"}), outcome)
