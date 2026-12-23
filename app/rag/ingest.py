"""Build the searchable index of the knowledge base.

    python -m app.rag.ingest           # build or rebuild (calls OpenAI)
    python -m app.rag.ingest --check   # is the index up to date? (no API call)

Public and internal documents are stored in separate collections. A search of
the public collection cannot return internal guidance, even if someone forgets
to add a filter.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.api import ClientAPI
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import ChromaError, NotFoundError
from langchain_core.embeddings import Embeddings

from app.config import ConfigurationError, get_settings
from app.llm import LLMError
from app.rag.chunking import Chunk, ChunkingError, chunk_documents
from app.rag.embeddings import create_embeddings
from app.sample_data import SampleDataError, load_knowledge_documents
from app.schemas import Audience

COLLECTIONS = {
    Audience.PUBLIC: "knowledge-public",
    Audience.INTERNAL: "knowledge-internal",
}
REBUILD_COMMAND = "python -m app.rag.ingest"


class KnowledgeIndexError(RuntimeError):
    """The index could not be built or read."""


@dataclass(frozen=True)
class IndexInfo:
    """What an index was built from."""

    embedding_model: str
    fingerprint: str
    public_chunks: int
    internal_chunks: int


@contextmanager
def open_index(path: Path) -> Iterator[ClientAPI]:
    """Open the ChromaDB files in this folder and report failures clearly.

    ChromaDB runs inside this process. No Chroma server is started.
    """
    client = None
    try:
        client = chromadb.PersistentClient(
            str(path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        yield client
    except (ChromaError, OSError) as error:
        raise KnowledgeIndexError(f"The knowledge index at {path} failed: {error}") from error
    finally:
        if client is not None:
            client.close()


def fingerprint(chunks: list[Chunk]) -> str:
    """Identify the indexed content. Any edit to a document changes this value."""
    content = [chunk.model_dump(mode="json") for chunk in chunks]
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def build_index(
    chunks: list[Chunk], embeddings: Embeddings, embedding_model: str, path: Path
) -> IndexInfo:
    """Replace the whole index.

    All embeddings are created first, then both new collections are written under
    temporary names, and only then do they replace the old ones. If OpenAI or a
    write fails, the previous index still works.
    """
    if not any(chunk.audience == Audience.PUBLIC for chunk in chunks):
        raise KnowledgeIndexError("There are no public documents to index.")
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise KnowledgeIndexError("Two chunks have the same ID.")

    vectors = embeddings.embed_documents([chunk.embedding_text for chunk in chunks])
    metadata = {"embedding_model": embedding_model, "fingerprint": fingerprint(chunks)}
    counts = {}

    with open_index(path) as client:
        for audience, name in COLLECTIONS.items():
            entries = [
                (chunk, vector)
                for chunk, vector in zip(chunks, vectors, strict=True)
                if chunk.audience == audience
            ]
            _write_collection(client, _temporary(name), entries, metadata)
            counts[audience] = len(entries)
        for name in COLLECTIONS.values():
            _delete_if_present(client, name)
            client.get_collection(_temporary(name), embedding_function=None).modify(name=name)

    return IndexInfo(**metadata, public_chunks=counts[Audience.PUBLIC],
                     internal_chunks=counts[Audience.INTERNAL])


def _temporary(name: str) -> str:
    return f"{name}-new"


def _write_collection(
    client: ClientAPI, name: str, entries: list[tuple[Chunk, list[float]]], metadata: dict
) -> None:
    _delete_if_present(client, name)  # left over from an interrupted build
    collection = client.create_collection(
        name,
        metadata=metadata,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,  # never fall back to Chroma's built-in model
    )
    if entries:
        collection.add(
            ids=[chunk.chunk_id for chunk, _ in entries],
            embeddings=[vector for _, vector in entries],
            documents=[chunk.text for chunk, _ in entries],
            metadatas=[
                chunk.model_dump(mode="json", include={"doc_id", "title", "section", "audience"})
                for chunk, _ in entries
            ],
        )
    if collection.count() != len(entries):
        raise KnowledgeIndexError(f"Only {collection.count()} of {len(entries)} chunks were saved.")


def _delete_if_present(client: ClientAPI, name: str) -> None:
    try:
        client.delete_collection(name)
    except NotFoundError:
        pass


def read_index_info(path: Path) -> IndexInfo | None:
    """Describe the saved index. Return None if there is no complete index."""
    if not (path / "chroma.sqlite3").is_file():
        return None  # opening the folder would create an empty database
    with open_index(path) as client:
        try:
            public, internal = (
                client.get_collection(COLLECTIONS[audience], embedding_function=None)
                for audience in (Audience.PUBLIC, Audience.INTERNAL)
            )
        except NotFoundError:
            return None
        if public.metadata != internal.metadata:
            return None  # an interrupted build replaced only one of them
        return IndexInfo(
            embedding_model=public.metadata["embedding_model"],
            fingerprint=public.metadata["fingerprint"],
            public_chunks=public.count(),
            internal_chunks=internal.count(),
        )


def find_index_problem(path: Path, chunks: list[Chunk], embedding_model: str) -> str | None:
    """Explain why the index must be rebuilt, or return None if it is up to date."""
    info = read_index_info(path)
    if info is None:
        return "The knowledge index has not been built."
    if info.embedding_model != embedding_model:
        return (
            f"The index was built with {info.embedding_model}, "
            f"but the app is set to use {embedding_model}."
        )
    if info.fingerprint != fingerprint(chunks):
        return "The knowledge-base documents have changed since the index was built."
    return None


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=REBUILD_COMMAND, description="Build the knowledge-base index."
    )
    parser.add_argument("--check", action="store_true", help="only report whether it is up to date")
    args = parser.parse_args(arguments)

    try:
        settings = get_settings()
        path, model = settings.chroma_path, settings.openai_embedding_model
        documents = load_knowledge_documents()
        chunks = chunk_documents(documents)

        if args.check:
            if problem := find_index_problem(path, chunks, model):
                print(f"{problem} Run: {REBUILD_COMMAND}")
                return 1
            print("The knowledge index is up to date.")
            return 0

        info = build_index(chunks, create_embeddings(settings), model, path)
    except (
        ConfigurationError, SampleDataError, ChunkingError, LLMError, KnowledgeIndexError
    ) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(f"Indexed {len(documents)} documents with {info.embedding_model}:")
    print(f"  public    {info.public_chunks} chunks")
    print(f"  internal  {info.internal_chunks} chunks")
    print(f"Saved to {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
