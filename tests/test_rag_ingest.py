import pytest
from langchain_core.embeddings import Embeddings

from app.llm import LLMUnavailableError
from app.rag import ingest
from app.rag.chunking import chunk_documents
from app.rag.ingest import COLLECTIONS, KnowledgeIndexError, build_index, find_index_problem, open_index
from app.sample_data import load_knowledge_documents
from app.schemas import Audience
from tests.fake_openai import error_reply
from tests.test_rag_embeddings import vectors_reply

CHUNKS = chunk_documents(load_knowledge_documents())
MODEL = "model-e"


class FakeEmbeddings(Embeddings):
    """Gives each text its own vector and remembers what was embedded."""

    def __init__(self, error=None):
        self.texts, self.error = [], error

    def embed_documents(self, texts):
        if self.error:
            raise self.error
        self.texts = texts
        return [[float(n), 1.0, 0.5] for n in range(len(texts))]

    def embed_query(self, text):
        raise NotImplementedError


def build(path, chunks=CHUNKS, **options):
    return build_index(chunks, options.get("embeddings") or FakeEmbeddings(), MODEL, path)


def contents(path, audience):
    with open_index(path) as client:
        collection = client.get_collection(COLLECTIONS[audience], embedding_function=None)
        return collection.get(include=["documents", "metadatas", "embeddings"])


# --- Building -----------------------------------------------------------------


def test_every_chunk_is_stored_with_its_text_source_and_vector(tmp_path):
    info = build(tmp_path)
    assert (info.public_chunks, info.internal_chunks) == (48, 6)

    saved = {}
    for audience in Audience:
        data = contents(tmp_path, audience)
        saved |= {
            i: (d, m, list(v))
            for i, d, m, v in zip(data["ids"], data["documents"], data["metadatas"], data["embeddings"])
        }
    assert len(saved) == len(CHUNKS)
    for number, chunk in enumerate(CHUNKS):
        text, metadata, vector = saved[chunk.chunk_id]
        assert text == chunk.text
        assert metadata == {"doc_id": chunk.doc_id, "title": chunk.title,
                            "section": chunk.section, "audience": chunk.audience.value}
        assert vector == pytest.approx([number, 1.0, 0.5])  # ChromaDB rounds slightly


def test_internal_text_is_never_in_the_public_collection(tmp_path):
    build(tmp_path)
    public, internal = contents(tmp_path, Audience.PUBLIC), contents(tmp_path, Audience.INTERNAL)
    assert {m["audience"] for m in public["metadatas"]} == {"public"}
    assert {m["audience"] for m in internal["metadatas"]} == {"internal"}
    assert not set(public["ids"]) & set(internal["ids"])
    assert not set(public["documents"]) & set(internal["documents"])


def test_title_and_section_are_embedded_with_the_text(tmp_path):
    embeddings = FakeEmbeddings()
    build(tmp_path, embeddings=embeddings)
    assert embeddings.texts == [c.embedding_text for c in CHUNKS]


def test_cosine_distance_is_used(tmp_path):
    build(tmp_path)
    with open_index(tmp_path) as client:
        for name in COLLECTIONS.values():
            collection = client.get_collection(name, embedding_function=None)
            assert collection.configuration["hnsw"]["space"] == "cosine"


def test_rebuilding_removes_deleted_chunks_and_leaves_no_temporary_data(tmp_path):
    build(tmp_path)
    build(tmp_path, CHUNKS[1:])
    ids = contents(tmp_path, Audience.PUBLIC)["ids"]
    assert len(ids) == 47 and CHUNKS[0].chunk_id not in ids
    with open_index(tmp_path) as client:
        assert {c.name for c in client.list_collections()} == set(COLLECTIONS.values())


# --- Failures -----------------------------------------------------------------


def test_failed_embedding_keeps_the_previous_index(tmp_path):
    build(tmp_path)
    with pytest.raises(LLMUnavailableError):
        build(tmp_path, embeddings=FakeEmbeddings(LLMUnavailableError("down")))
    assert find_index_problem(tmp_path, CHUNKS, MODEL) is None


def test_failed_write_keeps_the_previous_index_and_the_next_build_recovers(tmp_path, monkeypatch):
    build(tmp_path)
    write = ingest._write_collection

    def fail_on_internal(client, name, *args):
        if "internal" in name:
            raise OSError("disk full")
        write(client, name, *args)

    monkeypatch.setattr(ingest, "_write_collection", fail_on_internal)
    with pytest.raises(KnowledgeIndexError, match="disk full"):
        build(tmp_path, CHUNKS[1:])
    assert find_index_problem(tmp_path, CHUNKS, MODEL) is None

    monkeypatch.undo()
    build(tmp_path, CHUNKS[1:])
    assert find_index_problem(tmp_path, CHUNKS[1:], MODEL) is None


def test_index_with_no_public_documents_is_refused(tmp_path):
    internal = [c for c in CHUNKS if c.audience == Audience.INTERNAL]
    for chunks in ([], internal):
        with pytest.raises(KnowledgeIndexError, match="no public documents"):
            build(tmp_path, chunks)


def test_duplicate_chunk_ids_are_refused(tmp_path):
    with pytest.raises(KnowledgeIndexError, match="same ID"):
        build(tmp_path, [*CHUNKS, CHUNKS[0]])


def test_unusable_folder_or_damaged_index_gives_a_clear_error(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("not a folder")
    with pytest.raises(KnowledgeIndexError, match="failed"):
        build(blocked)
    (tmp_path / "chroma.sqlite3").write_text("not a database" * 100)
    with pytest.raises(KnowledgeIndexError, match="failed"):
        find_index_problem(tmp_path, CHUNKS, MODEL)


# --- Outdated index -----------------------------------------------------------


def test_missing_index_is_reported_without_creating_files(tmp_path):
    path = tmp_path / "none"
    assert "has not been built" in find_index_problem(path, CHUNKS, MODEL)
    assert not path.exists()


def test_changed_model_or_document_is_detected(tmp_path):
    build(tmp_path)
    assert find_index_problem(tmp_path, CHUNKS, MODEL) is None
    assert "model-e" in find_index_problem(tmp_path, CHUNKS, "other-model")
    edited = [CHUNKS[0].model_copy(update={"text": "New rule."}), *CHUNKS[1:]]
    assert "have changed" in find_index_problem(tmp_path, edited, MODEL)
    published = [c.model_copy(update={"audience": Audience.PUBLIC}) for c in CHUNKS]
    assert "have changed" in find_index_problem(tmp_path, published, MODEL)


def test_half_replaced_index_counts_as_not_built(tmp_path):
    build(tmp_path)
    with open_index(tmp_path) as client:
        internal = client.get_collection(COLLECTIONS[Audience.INTERNAL], embedding_function=None)
        internal.modify(metadata={"embedding_model": MODEL, "fingerprint": "older-build"})
    assert "has not been built" in find_index_problem(tmp_path, CHUNKS, MODEL)
    with open_index(tmp_path) as client:
        client.delete_collection(COLLECTIONS[Audience.INTERNAL])
    assert "has not been built" in find_index_problem(tmp_path, CHUNKS, MODEL)


# --- Command line -------------------------------------------------------------


@pytest.fixture
def index_path(monkeypatch, tmp_path):
    path = tmp_path / "chroma"
    monkeypatch.setenv("CHROMA_PATH", str(path))
    return path


def test_command_builds_then_reports_up_to_date(fake_openai, index_path, capsys):
    fake_openai.reply = lambda body: vectors_reply(*([float(n), 1.0] for n in range(len(body["input"]))))
    assert ingest.main(["--check"]) == 1
    assert fake_openai.requests == []
    assert ingest.main([]) == 0
    assert "Indexed 10 documents" in capsys.readouterr().out
    assert len(fake_openai.requests) == 1  # one request for all 54 chunks
    assert ingest.main(["--check"]) == 0
    assert len(fake_openai.requests) == 1


def test_command_reports_failures_without_a_traceback_or_the_key(fake_openai, index_path, capsys):
    fake_openai.reply = error_reply(401, "Incorrect API key provided: test-key")
    assert ingest.main([]) == 1
    error = capsys.readouterr().err
    assert "LLMConfigurationError" in error and "test-key" not in error
    assert not index_path.exists()


def test_command_without_a_key(index_path, capsys):
    assert ingest.main([]) == 1
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err
