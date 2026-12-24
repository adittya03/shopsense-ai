import hashlib
import json
import time

import pytest

from app.config import DATA_DIR, Settings
from app.rag import hinglish
from app.rag.assistant import KnowledgeAssistant
from app.rag.generator import create_generator, not_found
from app.rag.hinglish import TABLE_PATH, TABLE_SHA256, is_hinglish, normalise
from app.rag.ingest import KnowledgeIndexError
from app.rag.multi_question import MAX_PASSAGES, MultiQuestionRetriever, extra_searches, split_questions
from app.rag.retriever import Retriever
from app.sample_data import load_knowledge_documents, load_sample_tickets
from app.schemas import Audience
from tests.fake_openai import text_reply
from tests.test_rag_assistant import CHUNKS, MODEL, RankedEmbeddings, sent_ids
from tests.test_rag_assistant import index  # noqa: F401 (fixture)
from tests.test_rag_multi_question import FakeRetriever

TABLE = json.loads(TABLE_PATH.read_text(encoding="utf-8"))
H04 = (
    "Do baar payment kat gaya. Paisa wapas kaise milega, aur GST invoice kahan se download karun?"
)
H04_SEARCHES = [
    "two times payment deducted. money back how get",
    "GST invoice kahan se download karun?",  # only small words understood, so kept as typed
]
SINGLE = "Speaker chal nahi raha hai, kya karun?"
CHARGED_TWICE, INVOICES = "payments#charged-twice", "payments#invoices"


def questions(name):
    data = json.loads((DATA_DIR / name).read_text(encoding="utf-8"))
    return data["cases"] if isinstance(data, dict) else data


MAIN = questions("rag_eval_cases.json")
HOLDOUT = questions("rag_holdout_cases.json")


# --- The frozen table ---------------------------------------------------------


def test_table_is_exactly_the_frozen_version():
    content = TABLE_PATH.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(content).hexdigest() == TABLE_SHA256
    assert TABLE_SHA256 == "11fb57121840d3203da121a63c82a48af89bddda708f6f054a15c3448a682c0c"
    assert TABLE["version"] == hinglish.TABLE_VERSION == 1


@pytest.mark.parametrize("example", TABLE["examples"], ids=lambda e: e["input"][:30])
def test_code_reproduces_every_frozen_example(example):
    assert is_hinglish(example["input"]) == example["detected"]
    if example["detected"]:
        assert normalise(example["input"]) == (example["normalised"] if example["reliable"] else None)


def test_changed_or_missing_table_is_refused(tmp_path):
    changed = tmp_path / "table.json"
    changed.write_bytes(TABLE_PATH.read_bytes().replace(b'"money back"', b'"cash back"'))
    with pytest.raises(KnowledgeIndexError, match="has been changed"):
        hinglish._load_table(changed)
    with pytest.raises(KnowledgeIndexError, match="cannot be read"):
        hinglish._load_table(tmp_path / "none.json")


def test_windows_line_endings_do_not_count_as_a_change(tmp_path):
    copy = tmp_path / "table.json"
    copy.write_bytes(TABLE_PATH.read_bytes().replace(b"\n", b"\r\n"))
    assert hinglish._load_table(copy) == hinglish._load_table()


def test_no_spelling_has_two_meanings_and_ambiguous_words_are_never_alone():
    rules = hinglish._load_table().spelling_rules
    meanings: dict[tuple, str] = {}
    for section in ("content_phrases", "small_words"):
        for english, spellings in TABLE[section].items():
            for spelling in spellings:
                words = tuple(hinglish._simplify(word, rules) for word in spelling.split())
                assert meanings.setdefault(words, english) == english, spelling
    for word in TABLE["never_translate_alone"]:
        assert (hinglish._simplify(word, rules),) not in meanings


# --- Detection and wording ----------------------------------------------------


@pytest.mark.parametrize("text", [
    "Paisa wapas kaise milega", "PAISA WAPAS KAISE MILEGA?", "Paissa waapas kaise milega",
    "paisa vapas kese milegaa", "paisa wapis kaise milegi",
])  # fmt: skip
def test_spelling_variants_give_the_same_search(text):
    assert is_hinglish(text)
    assert normalise(text).rstrip("?") == "money back how get"


@pytest.mark.parametrize(
    "text",
    [
        "Do you deliver to me?", "How do I pair the earbuds?", "Is the main box in use?",
        "Is this item bad, or can I use it?", "Can I see the thin one rather than this?",
        "What do I do to return the lamp to you?", "", "?!", "नमस्ते, ऑर्डर कब आएगा?",
    ],
)  # fmt: skip
def test_other_text_is_not_treated_as_hinglish(text):
    assert not is_hinglish(text)
    assert extra_searches(text) == split_questions(text)


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Mujhe do lamp chahiye", None),  # "do" could be "two" or "give": not guessed
        ("Paisa do baar kat gaya", "money two times deducted"),  # clear inside a phrase
        ("Main box kharab hai", "Main box faulty"),
        ("Pair karne ka tarika batao, paisa wapas nahi chahiye", None),
    ],
)
def test_ambiguous_words(text, expected):
    result = normalise(text)
    if expected:
        assert result == expected
    else:
        words = (result or text).lower().split()
        assert "two" not in words and "give" not in words and "foot" not in words


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Order nahi mila", "Order not received"),
        ("Refund nhi aaya abhi tak", "Refund not received now until"),
        ("Speaker chal nahi raha hai", "Speaker not working"),
        ("Lamp pasand nahi aaya", "Lamp not liked"),
        ("Mujhe refund nahi chahiye, paisa rakho", "refund do not want money rakho"),
        ("Paisa kab milega, order cancel nahi hua", "money when get order cancel not hua"),
    ],
)
def test_negation_is_never_lost(text, expected):
    assert normalise(text) == expected


def test_every_not_phrase_in_the_table_keeps_a_negative_meaning():
    for english, spellings in TABLE["content_phrases"].items():
        if any({"nahi", "nhi"} & set(spelling.split()) for spelling in spellings):
            assert "not" in english.split() or english in ("unused", "missed delivery"), english


@pytest.mark.parametrize("text", [
    "Tracking mein update kab dikhega", "Ye kab tak hoga?", "bhai kuch samajh nahi aa raha", "?", "",
])  # fmt: skip
def test_text_without_a_known_phrase_is_not_reliable(text):
    assert normalise(text) is None


def test_numbers_and_product_names_are_kept():
    assert normalise("₹5,000 paisa wapas SS-1042 USB-C") == "₹5,000 money back SS-1042 USB-C"


def test_hostile_text_is_processed_quickly():
    started = time.perf_counter()
    for unit in ("paisa ", "kab kya ", "a", "aa ", "nahi mila "):
        extra_searches(unit * 5_000)
    assert time.perf_counter() - started < 2


# --- Extra searches -----------------------------------------------------------


def test_h04_uses_the_background_and_falls_back_for_the_unclear_part():
    assert extra_searches(H04) == H04_SEARCHES
    assert extra_searches(H04, hinglish=False) == split_questions(H04)


def test_background_goes_with_the_next_part_only():
    question = "Speaker kharab hai. Return kaise karun? Refund kab milega aur invoice kahan milega?"
    assert extra_searches(question) == ["Speaker faulty. Return how?", "Refund kab milega", "invoice kahan milega?"]


def test_single_question_gets_one_search_or_none():
    assert extra_searches(SINGLE) == ["Speaker not working what?"]
    assert extra_searches(SINGLE, hinglish=False) == []
    assert extra_searches("Tracking mein update kab dikhega") == []


ENGLISH = [
    *(c["question"] for c in MAIN if c["case_id"] != "Q-35"),
    *(c["question"] for c in HOLDOUT if "hinglish" not in c.get("tags", []) and c["case_id"] != "H-19"),
    *(ticket.body for ticket in load_sample_tickets() if ticket.ticket_id != "T-029"),
    *(document.text for document in load_knowledge_documents()),
]


def test_english_searches_are_exactly_as_before():
    assert len(ENGLISH) > 120
    for text in ENGLISH:
        assert not is_hinglish(text), text
        assert extra_searches(text) == split_questions(text)
        plain, current = FakeRetriever({}), FakeRetriever({})
        MultiQuestionRetriever(plain, hinglish=False).search(text, top_k=5)
        MultiQuestionRetriever(current).search(text, top_k=5)
        assert current.calls == plain.calls


# --- Combining results --------------------------------------------------------


def test_original_question_is_searched_first_and_all_searches_are_public():
    retriever = FakeRetriever({})
    MultiQuestionRetriever(retriever).search(H04, top_k=5)
    assert retriever.calls == [
        (H04, Audience.PUBLIC, 5),
        (H04_SEARCHES[0], Audience.PUBLIC, 2),
        (H04_SEARCHES[1], Audience.PUBLIC, 2),
    ]


def test_original_results_are_kept_without_duplicates_and_within_the_limit():
    retriever = FakeRetriever({
        H04: list("abcde"), H04_SEARCHES[0]: ["c", "p"], H04_SEARCHES[1]: ["q", "r"],
    })  # fmt: skip
    ids = [p.chunk_id for p in MultiQuestionRetriever(retriever).search(H04, top_k=5)]
    assert ids == ["a", "b", "c", "d", "e", "q", "p", "r"]
    assert len(ids) <= MAX_PASSAGES


def make(index, vectors):  # noqa: F811
    class Embeddings(RankedEmbeddings):
        def embed_query(self, text):
            return RankedEmbeddings(vectors.get(text, {})).embed_query(text)

    return MultiQuestionRetriever(Retriever(Embeddings({}), MODEL, index))


def test_h04_evidence_reaches_the_model_with_the_original_question(fake_openai, index):  # noqa: F811
    crowd = ["refunds#where-the-money-goes", "refunds#refund-review", "payments#failed-payments",
             "refunds#refunds-already-issued", INVOICES]  # fmt: skip
    retriever = make(index, {
        H04: dict(zip(crowd, [0.5, 0.45, 0.4, 0.35, 0.3], strict=True)) | {CHARGED_TWICE: 0.278},
        H04_SEARCHES[0]: {CHARGED_TWICE: 0.57},
    })  # fmt: skip
    fake_openai.reply = text_reply({
        "answerable": True, "answer": "Please send your order ID.", "cited_chunk_ids": [CHARGED_TWICE],
    })  # fmt: skip
    result = KnowledgeAssistant(retriever, create_generator(Settings())).ask(H04)
    (request,) = fake_openai.requests
    assert sent_ids(request) == [*crowd, CHARGED_TWICE]
    content = request["input"][1]["content"]
    content = content if isinstance(content, str) else content[0]["text"]
    assert json.loads(content)["question"] == H04
    assert "two times" not in json.dumps(request)  # the search text never reaches the model
    assert result.citations[0].chunk_id == CHARGED_TWICE


def test_normalised_search_cannot_reach_internal_documents_or_skip_the_cutoff(
    fake_openai, index  # noqa: F811
):
    internal = next(c.chunk_id for c in CHUNKS if c.audience == Audience.INTERNAL)
    search = extra_searches(SINGLE)[0]
    assistant = KnowledgeAssistant(
        make(index, {search: {internal: 0.9, CHARGED_TWICE: 0.19}}), create_generator(Settings())
    )
    assert assistant.ask(SINGLE) == not_found()
    assert fake_openai.requests == []


def test_changed_table_stops_the_search_instead_of_being_ignored(monkeypatch):
    def refuse():
        raise KnowledgeIndexError("The Hinglish phrase table has been changed")

    monkeypatch.setattr(hinglish, "_load_table", refuse)
    with pytest.raises(KnowledgeIndexError, match="has been changed"):
        MultiQuestionRetriever(FakeRetriever({})).search("Paisa wapas kaise milega")
