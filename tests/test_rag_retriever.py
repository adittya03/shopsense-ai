import re
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.embeddings import Embeddings

from app.config import ConfigurationError, Settings
from app.llm import LLMConfigurationError, LLMUnavailableError
from app.rag import retriever as retriever_module
from app.rag.chunking import chunk_documents
from app.rag.ingest import COLLECTIONS, KnowledgeIndexError, build_index, open_index
from app.rag.retriever import (
    MAX_QUERY_CHARS,
    MAX_TOP_K,
    EmptyQueryError,
    Retriever,
    create_retriever,
    main,
)
from app.sample_data import SampleDataError, load_knowledge_documents
from app.schemas import Audience, RetrievedPassage
from tests.fake_openai import error_reply
from tests.test_rag_embeddings import vectors_reply

CHUNKS = {chunk.chunk_id: chunk for chunk in chunk_documents(load_knowledge_documents())}
INTERNAL_IDS = {i for i, chunk in CHUNKS.items() if chunk.audience == Audience.INTERNAL}
MODEL = "text-embedding-3-small"


def words(text):
    return re.findall(r"[a-z]{4,}", text.lower())


VOCABULARY = {
    word: position
    for position, word in enumerate(
        sorted({word for chunk in CHUNKS.values() for word in words(chunk.embedding_text)})
    )
}


class WordEmbeddings(Embeddings):
    """Texts that share words get similar vectors, so ranking works offline.

    This tests the retriever's logic. It says nothing about OpenAI's embeddings.
    """

    def __init__(self):
        self.queries = []
        self.error = None

    def embed_documents(self, texts):
        return [self._vector(text) for text in texts]

    def embed_query(self, text):
        self.queries.append(text)
        if self.error:
            raise self.error
        return self._vector(text)

    @staticmethod
    def _vector(text):
        vector = [0.0] * len(VOCABULARY)
        for word in words(text):
            if word in VOCABULARY:
                vector[VOCABULARY[word]] += 1.0
        return vector


@pytest.fixture(scope="module")
def built_index(tmp_path_factory):
    """One index shared by tests that only read it."""
    path = tmp_path_factory.mktemp("index")
    build_index(list(CHUNKS.values()), WordEmbeddings(), MODEL, path)
    return path


@pytest.fixture
def own_index(tmp_path):
    """A separate index for tests that change it."""
    build_index(list(CHUNKS.values()), WordEmbeddings(), MODEL, tmp_path)
    return tmp_path


def make(path, **options):
    return Retriever(options.pop("embeddings", None) or WordEmbeddings(), MODEL, path, **options)


def ids(passages):
    return [passage.chunk_id for passage in passages]


# --- Public and internal retrieval --------------------------------------------


def test_public_search_returns_the_matching_passage_with_its_source(built_index):
    best = make(built_index).search("cancel order after dispatch refuse the parcel")[0]
    source = CHUNKS["cancellations#after-dispatch"]
    assert isinstance(best, RetrievedPassage)
    assert best.model_dump(exclude={"score"}) == {
        "chunk_id": source.chunk_id,
        "doc_id": "cancellations",
        "title": "Order Cancellations",
        "section": "After dispatch",
        "text": source.text,
    }
    assert 0 < best.score <= 1


def test_internal_search_returns_only_internal_passages(built_index):
    passages = make(built_index).search(
        "always escalate safety warranty claims", audience=Audience.INTERNAL
    )
    assert passages[0].chunk_id == "support-escalation-guide#always-escalate"
    assert set(ids(passages)) <= INTERNAL_IDS


def test_search_is_public_unless_internal_is_requested(built_index):
    assert not set(ids(make(built_index).search("always escalate safety warranty claims"))) & INTERNAL_IDS


@pytest.mark.parametrize("chunk_id", sorted(INTERNAL_IDS))
def test_public_search_never_returns_internal_text_even_for_an_exact_copy(built_index, chunk_id):
    query = CHUNKS[chunk_id].embedding_text
    everything = {"top_k": MAX_TOP_K, "min_score": -1}
    public = make(built_index, **everything).search(query)
    assert len(public) == MAX_TOP_K
    assert not set(ids(public)) & INTERNAL_IDS

    internal = make(built_index, **everything).search(query, audience=Audience.INTERNAL)
    assert internal[0].chunk_id == chunk_id  # the text can be found, but only here


def test_internal_passage_in_the_public_collection_is_blocked(own_index):
    leaked = CHUNKS["support-escalation-guide#always-escalate"]
    with open_index(own_index) as client:
        client.get_collection(COLLECTIONS[Audience.PUBLIC], embedding_function=None).add(
            ids=[leaked.chunk_id],
            embeddings=WordEmbeddings().embed_documents([leaked.embedding_text]),
            documents=[leaked.text],
            metadatas=[{"doc_id": leaked.doc_id, "title": leaked.title,
                        "section": leaked.section, "audience": "internal"}],
        )
    with pytest.raises(KnowledgeIndexError, match="another audience"):
        make(own_index).search(leaked.embedding_text)


def test_unknown_audience_is_rejected(built_index):
    embeddings = WordEmbeddings()
    with pytest.raises(ValueError):
        make(built_index, embeddings=embeddings).search("refund", audience="admin")
    assert embeddings.queries == []


# --- Ranking and limits -------------------------------------------------------


def test_results_are_sorted_and_limited(built_index):
    passages = make(built_index).search("refund order delivery days")
    assert len(passages) == 4
    scores = [passage.score for passage in passages]
    assert scores == sorted(scores, reverse=True)


def test_top_k_can_be_set_once_or_for_each_search(built_index):
    retriever = make(built_index, top_k=2, min_score=-1)
    assert len(retriever.search("refund")) == 2
    assert len(retriever.search("refund", top_k=7)) == 7
    assert len(retriever.search("refund")) == 2


def test_top_k_larger_than_the_collection_returns_everything(built_index):
    passages = make(built_index, min_score=-1).search("refund", audience=Audience.INTERNAL, top_k=20)
    assert set(ids(passages)) == INTERNAL_IDS


@pytest.mark.parametrize("top_k", [0, -1, MAX_TOP_K + 1])
def test_invalid_top_k_is_rejected(built_index, top_k):
    with pytest.raises(ValueError, match="top_k"):
        make(built_index, top_k=top_k)
    with pytest.raises(ValueError, match="top_k"):
        make(built_index).search("refund", top_k=top_k)


def test_passages_below_the_minimum_score_are_dropped(built_index):
    query = "refund order delivery days"
    scores = [p.score for p in make(built_index, min_score=-1).search(query)]
    assert scores[0] > scores[2]
    cutoff = (scores[0] + scores[2]) / 2
    kept = make(built_index, min_score=cutoff).search(query)
    assert [p.score for p in kept] == [s for s in scores if s >= cutoff]


# --- Empty, irrelevant and unusual queries ------------------------------------


@pytest.mark.parametrize("query", ["", "   ", "\n\t"])
def test_empty_query_is_rejected_before_any_embedding_call(built_index, query):
    embeddings = WordEmbeddings()
    with pytest.raises(EmptyQueryError):
        make(built_index, embeddings=embeddings).search(query)
    assert embeddings.queries == []


@pytest.mark.parametrize("audience", list(Audience))
def test_irrelevant_query_returns_nothing(built_index, audience):
    assert make(built_index).search("xylophone quantum zebra", audience=audience) == []


def test_very_long_query_is_shortened(built_index):
    embeddings = WordEmbeddings()
    make(built_index, embeddings=embeddings).search("  refund " + "x" * 10_000)
    assert len(embeddings.queries[0]) == MAX_QUERY_CHARS
    assert embeddings.queries[0].startswith("refund")


# --- Missing, outdated or damaged index ---------------------------------------


def test_missing_index_gives_the_build_command_and_makes_no_embedding_call(tmp_path):
    embeddings = WordEmbeddings()
    with pytest.raises(KnowledgeIndexError, match="not been built.*python -m app.rag.ingest"):
        make(tmp_path / "none", embeddings=embeddings).search("refund")
    assert embeddings.queries == []
    assert not (tmp_path / "none").exists()


def test_index_from_another_embedding_model_is_refused(built_index):
    retriever = Retriever(WordEmbeddings(), "other-model", built_index)
    with pytest.raises(KnowledgeIndexError, match="other-model.*python -m app.rag.ingest"):
        retriever.search("refund")


def test_edited_document_is_noticed_by_a_running_retriever(built_index, monkeypatch):
    retriever = make(built_index)
    assert retriever.search("refund")
    first, *others = load_knowledge_documents()
    edited = [first.model_copy(update={"text": "## New rule\n\nChanged."}), *others]
    monkeypatch.setattr(retriever_module, "load_knowledge_documents", lambda: edited)
    with pytest.raises(KnowledgeIndexError, match="have changed.*python -m app.rag.ingest"):
        retriever.search("refund")


def test_unreadable_documents_are_reported_as_an_index_error(built_index, monkeypatch):
    def broken():
        raise SampleDataError("refunds.md: invalid header")

    monkeypatch.setattr(retriever_module, "load_knowledge_documents", broken)
    with pytest.raises(KnowledgeIndexError, match="refunds.md: invalid header"):
        make(built_index).search("refund")


def test_damaged_database_is_reported(tmp_path):
    (tmp_path / "chroma.sqlite3").write_text("not a database" * 100)
    with pytest.raises(KnowledgeIndexError, match="failed"):
        make(tmp_path).search("refund")


def test_failure_during_the_query_is_reported(built_index):
    class WrongSize(WordEmbeddings):
        def embed_query(self, text):
            return [1.0, 0.0]

    with pytest.raises(KnowledgeIndexError, match="dimension"):
        make(built_index, embeddings=WrongSize()).search("refund")


def test_retriever_keeps_working_after_the_index_is_rebuilt(own_index):
    retriever = make(own_index)
    before = retriever.search("refund")
    build_index(list(CHUNKS.values()), WordEmbeddings(), MODEL, own_index)
    assert ids(retriever.search("refund")) == ids(before)


def test_searches_can_run_at_the_same_time(built_index):
    """ChromaDB fails here without the retriever's lock."""
    retriever = make(built_index)
    expected = ids(retriever.search("refund order delivery days"))
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = pool.map(lambda _: ids(retriever.search("refund order delivery days")), range(24))
    assert all(result == expected for result in results)


def test_openai_calls_are_not_blocked_by_the_database_lock(built_index):
    both_waiting = threading.Barrier(2, timeout=5)

    class SlowEmbeddings(WordEmbeddings):
        def embed_query(self, text):
            both_waiting.wait()  # passes only if two searches are here together
            return super().embed_query(text)

    retriever = make(built_index, embeddings=SlowEmbeddings())
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert all(pool.map(retriever.search, ["refund", "delivery"]))


# --- Embedding failures and settings ------------------------------------------


def test_embedding_failure_is_passed_on_unchanged(built_index):
    embeddings = WordEmbeddings()
    embeddings.error = LLMUnavailableError("OpenAI did not respond in time.")
    with pytest.raises(LLMUnavailableError, match="did not respond in time"):
        make(built_index, embeddings=embeddings).search("refund")


@pytest.fixture
def configured_index(built_index, monkeypatch):
    monkeypatch.setenv("CHROMA_PATH", str(built_index))


@pytest.mark.parametrize(
    "reply, expected",
    [
        (error_reply(401, "Incorrect API key provided: test-key"), LLMConfigurationError),
        (error_reply(429, code="rate_limit_exceeded"), LLMUnavailableError),
        (error_reply(500), LLMUnavailableError),
    ],
)
def test_openai_errors_use_the_existing_types(fake_openai, configured_index, reply, expected):
    fake_openai.reply = reply
    with pytest.raises(expected) as caught:
        create_retriever().search("refund")
    assert "test-key" not in str(caught.value)


def test_configured_retriever_embeds_the_query_with_the_same_model_as_the_index(
    fake_openai, configured_index
):
    vector = WordEmbeddings().embed_documents(["refuse parcel when courier arrives"])[0]
    fake_openai.reply = vectors_reply(vector)
    passages = create_retriever(Settings(), top_k=1).search("Can I cancel?")
    assert ids(passages) == ["cancellations#after-dispatch"]
    (request,) = fake_openai.requests
    assert (request["model"], request["input"]) == (MODEL, ["Can I cancel?"])


def test_missing_key_is_reported(configured_index):
    with pytest.raises(ConfigurationError):
        create_retriever(Settings())


# --- Command line -------------------------------------------------------------


def test_command_prints_scores_and_citations(fake_openai, configured_index, capsys):
    fake_openai.reply = vectors_reply(
        WordEmbeddings().embed_documents(["always escalate safety warranty claims"])[0]
    )
    assert main(["When to escalate?", "--top-k", "1"]) == 0
    assert "support-escalation-guide" not in capsys.readouterr().out
    assert main(["When to escalate?", "--top-k", "1", "--internal"]) == 0
    output = capsys.readouterr().out
    assert "Support Escalation Guide > Always escalate  [support-escalation-guide#always-escalate]" in output


def test_command_says_when_nothing_is_relevant(fake_openai, configured_index, capsys):
    fake_openai.reply = vectors_reply([0.0] * len(VOCABULARY))
    assert main(["xylophone"]) == 0
    assert "No relevant public passages found." in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [[" "], ["refund", "--top-k", "0"]])
def test_command_reports_bad_input_without_a_traceback(
    fake_openai, configured_index, capsys, arguments
):
    assert main(arguments) == 1
    assert "Error: " in capsys.readouterr().err
    assert fake_openai.requests == []
