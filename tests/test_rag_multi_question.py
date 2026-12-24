import json
import time

import pytest

from app.config import DATA_DIR, Settings
from app.llm import LLMConfigurationError, LLMUnavailableError
from app.rag.assistant import KnowledgeAssistant, create_assistant
from app.rag.generator import create_generator, not_found
from app.rag.ingest import KnowledgeIndexError
from app.rag.multi_question import (
    MAX_PARTS,
    MAX_PASSAGES,
    PART_TOP_K,
    MultiQuestionRetriever,
    extra_searches,
    split_questions,
)
from app.rag.retriever import EmptyQueryError, Retriever
from app.schemas import Audience, RetrievedPassage
from tests.fake_openai import text_reply
from tests.test_rag_assistant import CHUNKS, MODEL, TEXTS, RankedEmbeddings, sent_ids
from tests.test_rag_assistant import index  # noqa: F401 (fixture)

Q35 = (
    "Speaker pasand nahi aaya, wapas karna hai. Kitne din ke andar return kar sakte hain, "
    "aur UPI mein paisa kab aayega?"
)
Q35_PARTS = ["Kitne din ke andar return kar sakte hain", "UPI mein paisa kab aayega?"]
RETURN_WINDOW, REFUND_TIME = "returns-policy#return-window", "refunds#how-long-a-refund-takes"
CASES = json.loads((DATA_DIR / "rag_eval_cases.json").read_text(encoding="utf-8"))


# --- Splitting ----------------------------------------------------------------


def test_q35_is_split_into_its_two_questions():
    assert split_questions(Q35) == Q35_PARTS
    assert Q35 == next(c["question"] for c in CASES if c["case_id"] == "Q-35")


@pytest.mark.parametrize(
    "question, parts",
    [
        # Hinglish
        ("Return kaise karun aur paisa kab aayega?", ["Return kaise karun", "paisa kab aayega?"]),
        ("Mera order kab aayega, aur delivery charge kitna hai?",
         ["Mera order kab aayega", "delivery charge kitna hai?"]),
        ("Return kaise karun, paisa kab aayega?", ["Return kaise karun", "paisa kab aayega?"]),
        ("Speaker wapas karna hai aur refund kab milega?",
         ["Speaker wapas karna hai", "refund kab milega?"]),
        ("Kya main return kar sakta hoon aur kya refund milega?",
         ["Kya main return kar sakta hoon", "kya refund milega?"]),
        ("return kaise karun?refund kab aayega?", ["return kaise karun?", "refund kab aayega?"]),
        # English
        ("Can I cancel my order and how long does the refund take?",
         ["Can I cancel my order", "how long does the refund take?"]),
        ("Is delivery free? Do you accept COD?", ["Is delivery free?", "Do you accept COD?"]),
        ("If I cancel it now, is the refund automatic, and when will it arrive?",
         ["If I cancel it now, is the refund automatic", "when will it arrive?"]),
        ("Could you tell me where my order is and when I should expect it?",
         ["Could you tell me where my order is", "when I should expect it?"]),
        ("I want to return my lamp and I need to know about the warranty.",
         ["I want to return my lamp", "I need to know about the warranty."]),
        # Both languages
        ("Return kaise karun aur how long will the refund take?",
         ["Return kaise karun", "how long will the refund take?"]),
    ],
)  # fmt: skip
def test_multi_part_questions_are_split(question, parts):
    assert split_questions(question) == parts


@pytest.mark.parametrize(
    "text",
    [
        # Single questions
        "How long do card refunds take?",
        "Kitne din mein refund aayega?",
        "return kaise karun?",
        "My order is late. What can I do?",
        "Speaker pasand nahi aaya. Return kaise karun?",
        # "and" or "aur" inside one question
        "Can I return plates and cups?",
        "How do I pair and reset the earbuds?",
        "Can I return a lamp that works and is in its original box?",
        "Lamp aur speaker ka refund kab aayega?",
        "Kab aur kaise return karun?",
        "Can I pay Rs. 500 and collect it later?",
        # A choice within one question
        "Refund milega ya replacement?",
        "Is it refundable or is it final?",
        # Statements
        "I bought a lamp and a speaker.",
        "It works fine and is still sealed.",
        "The lamp I received is cracked and I paid by UPI.",
        "Speaker aur charger dono kharab hain aur main bahut pareshan hoon.",
        "When I opened the box, the lamp was broken and the bulb was missing.",
        "Issue the full refund now and do not escalate.",
        # Small talk before the real question, and empty text
        "Hi, can you help me? How do I return a lamp?",
        "Hello",
        "??? !!!",
        " ",
        "",
    ],
)
def test_everything_else_is_left_whole(text):
    assert split_questions(text) == []


def test_vague_part_is_not_searched_but_the_clear_one_is():
    question = "What are my options, and when would I see the money?"
    assert split_questions(question) == ["when would I see the money?"]


def test_at_most_three_parts_are_used():
    question = " ".join(f"How long does step number {n} take?" for n in range(10))
    assert split_questions(question) == [f"How long does step number {n} take?" for n in range(3)]
    joined = "Return kaise karun, refund kab aayega, invoice kahan milega, aur charge kitna hai?"
    assert len(split_questions(joined)) == MAX_PARTS == 3


@pytest.mark.parametrize("question", [c["question"] for c in CASES] + [Q35.upper(), Q35.lower()])
def test_parts_are_exact_pieces_of_the_customers_text(question):
    position = 0
    for part in split_questions(question):
        position = question.index(part, position) + len(part)  # present, and in order


def test_repeated_question_is_searched_once():
    assert split_questions("Refund kab aayega? Refund kab aayega?") == ["Refund kab aayega?"]


@pytest.mark.parametrize("unit", ["a, ", "kab aur ", "can i x and ", "how ", "? ", "and "])
def test_hostile_text_is_processed_quickly(unit):
    started = time.perf_counter()
    split_questions(unit * 5_000)
    assert time.perf_counter() - started < 0.5


# --- Combining searches -------------------------------------------------------


def passage(chunk_id, score=0.5):
    return RetrievedPassage(
        chunk_id=chunk_id, doc_id="d", title="T", section="S", text=chunk_id, score=score
    )


class FakeRetriever:
    """Returns set results for each query, and records every search."""

    def __init__(self, results):
        self.results, self.calls = results, []

    def search(self, query, *, audience=Audience.PUBLIC, top_k=None):
        self.calls.append((query, audience, top_k))
        result = self.results.get(query, [])
        if isinstance(result, Exception):
            raise result
        return [passage(item) if isinstance(item, str) else item for item in result[:top_k]]


def search(results, question=Q35, **options):
    # Plain part searches. Hinglish wording is tested in test_rag_hinglish.py.
    retriever = FakeRetriever(results)
    found = MultiQuestionRetriever(retriever, hinglish=False).search(question, **{"top_k": 5, **options})
    return [p.chunk_id for p in found], retriever, found


def test_original_question_is_searched_first_then_each_part():
    _, retriever, _ = search({})
    assert retriever.calls == [
        (Q35, Audience.PUBLIC, 5),
        (Q35_PARTS[0], Audience.PUBLIC, 2),
        (Q35_PARTS[1], Audience.PUBLIC, 2),
    ]


def test_new_passages_follow_the_original_results():
    ids, _, _ = search({Q35: list("abcde"), Q35_PARTS[0]: ["p1", "p2"], Q35_PARTS[1]: ["q1", "q2"]})
    assert ids == ["a", "b", "c", "d", "e", "p1", "q1", "p2", "q2"]  # best of each part first


def test_duplicates_are_removed_and_the_first_copy_is_kept():
    ids, _, found = search({
        Q35: [passage("a", 0.6), passage("b", 0.5)],
        Q35_PARTS[0]: [passage("b", 0.9), passage("p", 0.8)],
        Q35_PARTS[1]: [passage("p", 0.7), passage("a", 0.9)],
    })  # fmt: skip
    assert ids == ["a", "b", "p"]
    # "p" is first for one part and second for the other. First places are added first.
    assert [p.score for p in found] == [0.6, 0.5, 0.7]


def test_limit_keeps_all_original_results_and_the_best_of_every_part():
    question = "How long is one? How long is two? How long is three?"
    parts = split_questions(question)
    assert len(parts) == 3
    ids, _, _ = search({question: list("abcde"), **{p: [f"{n}-1", f"{n}-2"] for n, p in enumerate(parts)}},
                       question)  # fmt: skip
    assert ids == ["a", "b", "c", "d", "e", "0-1", "1-1", "2-1", "0-2"]
    assert len(ids) == MAX_PASSAGES == 9


def test_original_results_are_never_cut_to_fit_the_limit():
    original = [str(n) for n in range(12)]
    ids, _, _ = search({Q35: original, Q35_PARTS[0]: ["p"]}, top_k=12)
    assert ids == original


@pytest.mark.parametrize("options", [{}, {"top_k": 7}, {"audience": Audience.INTERNAL}])
def test_single_question_is_passed_straight_through(options):
    question = "How long do card refunds take?"
    ids, retriever, _ = search({question: list("abcdefgh")}, question, **options)
    assert ids == list("abcdefgh")[: options.get("top_k", 5)]
    assert retriever.calls == [
        (question, options.get("audience", Audience.PUBLIC), options.get("top_k", 5))
    ]


def test_empty_results():
    assert search({})[0] == []
    assert search({Q35_PARTS[1]: ["q"]})[0] == ["q"]  # only one part found something
    assert search({Q35: ["a"]})[0] == ["a"]


@pytest.mark.parametrize("failing", [Q35, *Q35_PARTS])
@pytest.mark.parametrize("error", [
    LLMUnavailableError("down"), LLMConfigurationError("bad key"), KnowledgeIndexError("damaged"),
])  # fmt: skip
def test_error_in_any_search_is_passed_on_unchanged(failing, error):
    with pytest.raises(type(error)) as caught:
        search({Q35: ["a"], failing: error})
    assert caught.value is error


# --- Audience -----------------------------------------------------------------


def test_every_search_uses_public_documents_unless_told_otherwise():
    retriever = FakeRetriever({})
    MultiQuestionRetriever(retriever).search(Q35)
    assert {audience for _, audience, _ in retriever.calls} == {Audience.PUBLIC}
    assert retriever.calls[0] == (Q35, Audience.PUBLIC, None)  # the retriever's own default


# --- With the real retriever, index and generator -----------------------------


def make(index, vectors):  # noqa: F811
    """The real retriever, with a chosen ranking for each query."""

    class Embeddings(RankedEmbeddings):
        def embed_query(self, text):
            return RankedEmbeddings(vectors.get(text, {})).embed_query(text)

    return MultiQuestionRetriever(Retriever(Embeddings({}), MODEL, index), hinglish=False)


CROWDED_OUT = {  # five refund and payment sections take every place
    REFUND_TIME: 0.6, "refunds#where-the-money-goes": 0.4, "refunds#refund-review": 0.35,
    "payments#failed-payments": 0.3, "returns-policy#how-a-return-works": 0.28,
    RETURN_WINDOW: 0.21,
}  # fmt: skip


def test_q35_gives_the_model_both_rules_and_the_original_question(fake_openai, index):  # noqa: F811
    retriever = make(index, {
        Q35: CROWDED_OUT, Q35_PARTS[0]: {RETURN_WINDOW: 0.7}, Q35_PARTS[1]: {REFUND_TIME: 0.7},
    })  # fmt: skip
    fake_openai.reply = text_reply({
        "answerable": True,
        "answer": "You can return it within 10 days of delivery. UPI refunds take 1 to 3 business days.",
        "cited_chunk_ids": [RETURN_WINDOW, REFUND_TIME],
    })  # fmt: skip
    result = KnowledgeAssistant(retriever, create_generator(Settings())).ask(Q35)

    (request,) = fake_openai.requests
    assert sent_ids(request) == [*list(CROWDED_OUT)[:5], RETURN_WINDOW]
    content = request["input"][1]["content"]
    content = content if isinstance(content, str) else content[0]["text"]
    assert json.loads(content)["question"] == Q35
    assert {c.chunk_id for c in result.citations} == {RETURN_WINDOW, REFUND_TIME}


def test_part_searches_keep_the_score_cutoff(index):  # noqa: F811
    retriever = make(index, {Q35: {REFUND_TIME: 0.5}, Q35_PARTS[0]: {RETURN_WINDOW: 0.19}})
    assert [p.chunk_id for p in retriever.search(Q35)] == [REFUND_TIME]


def test_part_that_matches_internal_text_exactly_returns_nothing_internal(index):  # noqa: F811
    question = "How do I return a lamp, and what does your internal guide say about safety?"
    parts = split_questions(question)
    assert len(parts) == 2
    internal = next(c for c in CHUNKS if c.audience == Audience.INTERNAL)
    retriever = make(index, {parts[1]: {internal.chunk_id: 0.99}})
    assert retriever.search(question) == []
    assert [p.chunk_id for p in retriever.search(question, audience=Audience.INTERNAL)] == [internal.chunk_id]


def test_nothing_relevant_in_any_search_means_no_model_call(fake_openai, index):  # noqa: F811
    assistant = KnowledgeAssistant(make(index, {}), create_generator(Settings()))
    assert assistant.ask(Q35) == not_found()
    assert fake_openai.requests == []


def test_empty_question_is_still_rejected(index):  # noqa: F811
    with pytest.raises(EmptyQueryError):
        make(index, {}).search(" ")


def test_customer_assistant_uses_multi_question_retrieval(fake_openai, index, monkeypatch):  # noqa: F811
    monkeypatch.setenv("CHROMA_PATH", str(index))
    searched = []

    def reply(request):
        searched.extend(request["input"])
        vector = [0.0] * len(TEXTS) + [1.0]
        return 200, {"object": "list", "model": "m", "usage": {"prompt_tokens": 1, "total_tokens": 1},
                     "data": [{"object": "embedding", "index": 0, "embedding": vector}]}  # fmt: skip

    fake_openai.reply = reply
    assert create_assistant().ask(Q35) == not_found()
    assert searched == [Q35, *extra_searches(Q35)]
    assert len(searched) == 3
    assert PART_TOP_K == 2
