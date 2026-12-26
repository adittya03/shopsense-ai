"""Test how the assistant connects the retriever to the answer generator."""

import json
import math

import pytest
from langchain_core.embeddings import Embeddings

from app.config import Settings
from app.rag.assistant import KnowledgeAssistant
from app.rag.chunking import chunk_documents
from app.rag.generator import NOT_FOUND_REPLY, create_generator, not_found
from app.rag.ingest import build_index
from app.rag.retriever import DEFAULT_TOP_K, Retriever
from app.sample_data import load_knowledge_documents
from app.schemas import Audience, RetrievedPassage
from evals import rag as evaluation
from tests.fake_openai import text_reply

CHUNKS = chunk_documents(load_knowledge_documents())
TEXTS = [chunk.embedding_text for chunk in CHUNKS]
MODEL = "text-embedding-3-small"

QUESTION = "My power bank has swollen. Is it too late to contact you?"
NEEDED = "product-safety#what-we-do"  # ranked fifth for this question in the live evaluation
RANKED = [
    "product-safety#what-to-do",
    "product-safety#warning-signs",
    "damaged-defective-wrong-items#unsafe-products",
    "product-care-and-setup#power-bank",
    NEEDED,
    "electronics-warranty#what-is-covered",
]


# --- The request and the hand-over --------------------------------------------


class RecordingRetriever:
    def __init__(self, passages):
        self.passages, self.calls = passages, []

    def search(self, *args, **options):
        self.calls.append((args, options))
        return self.passages


class RecordingGenerator:
    def __init__(self):
        self.calls, self.result = [], not_found()

    def generate(self, question, passages):
        self.calls.append((question, passages))
        return self.result


def ask(passages):
    retriever, generator = RecordingRetriever(passages), RecordingGenerator()
    return KnowledgeAssistant(retriever, generator).ask(QUESTION), retriever, generator


def test_exactly_five_public_passages_are_requested_in_one_search():
    _, retriever, _ = ask([])
    assert retriever.calls == [((QUESTION,), {"audience": Audience.PUBLIC, "top_k": 5})]


@pytest.mark.parametrize("count", [0, 1, 5])
def test_passages_go_to_the_generator_unchanged_and_its_answer_is_returned(count):
    passages = [
        RetrievedPassage(chunk_id=f"d#{n}", doc_id="d", title="T", section="S", text=str(n), score=0.5)
        for n in range(count)
    ]
    result, _, generator = ask(passages)
    assert generator.calls == [(QUESTION, passages)]
    assert result is generator.result


def test_answer_from_known_passages_does_not_search():
    retriever, generator = RecordingRetriever([]), RecordingGenerator()
    known = [RetrievedPassage(chunk_id="d#1", doc_id="d", title="T", section="S", text="x", score=0.5)]
    assert KnowledgeAssistant(retriever, generator).answer(QUESTION, known) is generator.result
    assert retriever.calls == [] and generator.calls == [(QUESTION, known)]


# --- With the real retriever and generator ------------------------------------


class RankedEmbeddings(Embeddings):
    """Gives the question a known ranking: the sections in `scores`, best first."""

    def __init__(self, scores):
        self._scores = scores

    def embed_documents(self, texts):
        return [[float(text == other) for other in TEXTS] + [0.0] for text in texts]

    def embed_query(self, text):
        vector = [self._scores.get(chunk.chunk_id, 0.0) for chunk in CHUNKS]
        # The last value makes the length 1, so each number above is the exact score.
        return [*vector, math.sqrt(1 - sum(value**2 for value in vector))]


@pytest.fixture(scope="module")
def index(tmp_path_factory):
    path = tmp_path_factory.mktemp("assistant-index")
    build_index(CHUNKS, RankedEmbeddings({}), MODEL, path)
    return path


def make(index, scores):
    retriever = Retriever(RankedEmbeddings(scores), MODEL, index)
    return KnowledgeAssistant(retriever, create_generator(Settings())), retriever


def sent_ids(request):
    content = request["input"][1]["content"]
    data = json.loads(content if isinstance(content, str) else content[0]["text"])
    return [passage["chunk_id"] for passage in data["passages"]]


SCORES = dict(zip(RANKED, [0.45, 0.43, 0.41, 0.39, 0.369, 0.33], strict=True))


def test_rule_ranked_fifth_reaches_the_model_and_can_be_cited(fake_openai, index):
    """Regression for Q-33. The answer was not possible from the first four passages."""
    assistant, retriever = make(index, SCORES)
    assert NEEDED not in [p.chunk_id for p in retriever.search(QUESTION)]

    fake_openai.reply = text_reply({
        "answerable": True,
        "answer": "It is not too late. Our safety team handles reports however long ago you bought it.",
        "cited_chunk_ids": [NEEDED],
    })  # fmt: skip
    result = assistant.ask(QUESTION)
    assert sent_ids(fake_openai.requests[0]) == RANKED[:5]  # best first, and not the sixth
    assert [citation.chunk_id for citation in result.citations] == [NEEDED]


def test_weak_passages_are_still_dropped_rather_than_filling_five_places(fake_openai, index):
    assistant, _ = make(index, {RANKED[0]: 0.6, RANKED[1]: 0.3, RANKED[2]: 0.1})
    fake_openai.reply = text_reply({"answerable": False, "answer": "x", "cited_chunk_ids": []})
    assert assistant.ask(QUESTION).answer == NOT_FOUND_REPLY
    assert sent_ids(fake_openai.requests[0]) == RANKED[:2]


def test_nothing_relevant_still_means_no_model_call(fake_openai, index):
    assistant, _ = make(index, {})
    assert assistant.ask(QUESTION) == not_found()
    assert fake_openai.requests == []


def test_internal_passages_cannot_take_the_extra_place(fake_openai, index):
    internal = {c.chunk_id: 0.35 for c in CHUNKS if c.audience == Audience.INTERNAL}
    assistant, _ = make(index, {**internal, RANKED[0]: 0.25})
    fake_openai.reply = text_reply({"answerable": False, "answer": "", "cited_chunk_ids": []})
    assistant.ask(QUESTION)
    assert sent_ids(fake_openai.requests[0]) == RANKED[:1]


# --- The benchmark ------------------------------------------------------------


def test_retriever_default_and_retrieval_benchmark_stay_at_four(fake_openai, index):
    _, retriever = make(index, SCORES)
    assert DEFAULT_TOP_K == evaluation.DEFAULT_TOP_K == 4
    assert [p.chunk_id for p in retriever.search(QUESTION)] == RANKED[:4]
