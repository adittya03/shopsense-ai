import pytest

from app.rag.chunking import MAX_SECTION_CHARS, ChunkingError, chunk_document, chunk_documents
from app.sample_data import load_knowledge_documents
from app.schemas import Audience, KnowledgeDocument

DOCUMENTS = load_knowledge_documents()
CHUNKS = chunk_documents(DOCUMENTS)


def document(text, **changes):
    fields = {"doc_id": "demo", "title": "Demo Policy", "category": "test",
              "audience": "public", "last_updated": "2026-01-01", "text": text}
    return KnowledgeDocument(**{**fields, **changes})


def squash(text):
    return " ".join(text.split())


# --- The real knowledge base --------------------------------------------------


def test_every_document_is_chunked_with_unique_ids():
    assert {c.doc_id for c in CHUNKS} == {d.doc_id for d in DOCUMENTS}
    assert len({c.chunk_id for c in CHUNKS}) == len(CHUNKS) == 54


def test_no_text_is_lost_or_changed():
    for source in DOCUMENTS:
        body = "\n".join(line for line in source.text.splitlines() if not line.startswith("#"))
        chunked = "\n".join(c.text for c in CHUNKS if c.doc_id == source.doc_id)
        assert squash(chunked) == squash(body)


def test_audience_is_copied_from_the_document():
    audiences = {d.doc_id: d.audience for d in DOCUMENTS}
    assert all(c.audience == audiences[c.doc_id] for c in CHUNKS)
    assert {c.doc_id for c in CHUNKS if c.audience == Audience.INTERNAL} == {"support-escalation-guide"}


def test_a_rule_stays_whole_in_one_chunk():
    chunk = next(c for c in CHUNKS if c.chunk_id == "cancellations#before-dispatch")
    assert "while its status is Processing" in chunk.text
    assert "We cannot remove individual items" in chunk.text


# --- Splitting rules ----------------------------------------------------------


def test_sections_become_chunks_and_context_is_added_only_for_embedding():
    first, second = chunk_document(document("# Demo Policy\n\nHello.\n\n## Late Orders\n\nWait 7 days."))
    assert (first.chunk_id, first.section, first.text) == ("demo#introduction", "Introduction", "Hello.")
    assert (second.chunk_id, second.text) == ("demo#late-orders", "Wait 7 days.")
    assert second.embedding_text == "Demo Policy > Late Orders\nWait 7 days."


def test_document_without_headings_becomes_one_chunk():
    chunks = chunk_document(document("Just one paragraph."))
    assert [c.chunk_id for c in chunks] == ["demo#introduction"]


def test_smaller_headings_and_lists_stay_inside_their_section():
    (chunk,) = chunk_document(document("## Steps\n\n1. First\n2. Second\n\n### Note\n\nExtra."))
    assert all(part in chunk.text for part in ("1. First", "2. Second", "### Note", "Extra."))


def test_repeated_headings_get_different_ids():
    chunks = chunk_document(document("## Fees\n\nA\n\n## Other\n\nB\n\n## Fees\n\nC"))
    assert [c.chunk_id for c in chunks] == ["demo#fees", "demo#other", "demo#fees-2"]


def test_headings_in_other_scripts_and_symbols_give_valid_ids():
    chunks = chunk_document(document("## वापसी नीति\n\nA\n\n## ???\n\nB"))
    assert len({c.chunk_id for c in chunks}) == 2
    assert chunks[1].chunk_id == "demo#section"


def test_long_section_is_split_within_the_limit():
    text = " ".join(f"Sentence number {n}." for n in range(200))
    chunks = chunk_document(document(f"## Long\n\n{text}"))
    assert len(chunks) > 1
    assert all(len(c.text) <= MAX_SECTION_CHARS and c.section == "Long" for c in chunks)
    assert [c.chunk_id for c in chunks[:2]] == ["demo#long", "demo#long-2"]
    assert all(f"number {n}." in " ".join(c.text for c in chunks) for n in range(200))


def test_document_with_only_headings_is_rejected():
    with pytest.raises(ChunkingError, match="demo"):
        chunk_document(document("# Title\n\n## Empty"))
