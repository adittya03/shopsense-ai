"""Find the knowledge-base passages that are relevant to a question.

    python -m app.rag.retriever "How long do refunds take?"
    python -m app.rag.retriever --internal "When must a ticket be escalated?"
"""

import argparse
import sys
import threading
from pathlib import Path

from langchain_core.embeddings import Embeddings

from app.config import ConfigurationError, Settings, get_settings
from app.llm import LLMError
from app.rag.chunking import ChunkingError, chunk_documents
from app.rag.embeddings import create_embeddings
from app.rag.ingest import (
    COLLECTIONS,
    REBUILD_COMMAND,
    KnowledgeIndexError,
    find_index_problem,
    open_index,
)
from app.sample_data import SampleDataError, load_knowledge_documents
from app.schemas import Audience, RetrievedPassage

DEFAULT_TOP_K = 4
MAX_TOP_K = 20

# Passages scoring below this are dropped as unrelated. Scores depend on the
# embedding model. This starting value is deliberately low, so that it removes
# clear mismatches without hiding a right answer. Stage 3d tunes it on live data.
DEFAULT_MIN_SCORE = 0.20

# Long tickets are cut to stay within the embedding model's input limit.
MAX_QUERY_CHARS = 4_000

# ChromaDB shares one client per folder inside a process, and closing it in one
# thread can break another thread that is opening it. Only the short database
# steps hold this lock, so slow OpenAI calls still run in parallel.
_DATABASE_LOCK = threading.Lock()


class EmptyQueryError(ValueError):
    """The question has no text to search for."""


class Retriever:
    """Searches one audience's documents at a time.

    Public and internal documents are never mixed in one result, because
    RetrievedPassage does not say which kind a passage is. An internal caller
    that needs both searches twice and always knows which passages may be quoted.
    """

    def __init__(
        self,
        embeddings: Embeddings,
        embedding_model: str,
        index_path: Path,
        *,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ):
        self._embeddings = embeddings
        self._embedding_model = embedding_model
        self._index_path = index_path
        self._top_k = _checked_top_k(top_k)
        self._min_score = min_score

    def search(
        self, query: str, *, audience: Audience = Audience.PUBLIC, top_k: int | None = None
    ) -> list[RetrievedPassage]:
        """Return the most relevant passages, best first.

        The list is empty if nothing is relevant enough. Internal documents are
        searched only when the caller asks for Audience.INTERNAL. The caller is
        responsible for checking that the user is allowed to do so.

        Raises EmptyQueryError, KnowledgeIndexError if the index is missing,
        outdated or unreadable, or an LLMError if the embedding call fails.
        """
        audience = Audience(audience)
        limit = self._top_k if top_k is None else _checked_top_k(top_k)
        query = query.strip()[:MAX_QUERY_CHARS]
        if not query:
            raise EmptyQueryError("The question is empty.")

        self._check_index()  # before the embedding call, which costs money
        vector = self._embeddings.embed_query(query)

        # The collection is opened for each search because a rebuild replaces it.
        with _DATABASE_LOCK, open_index(self._index_path) as client:
            collection = client.get_collection(COLLECTIONS[audience], embedding_function=None)
            found = collection.query(
                query_embeddings=[vector],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )

        rows = zip(
            found["ids"][0], found["documents"][0], found["metadatas"][0], found["distances"][0],
            strict=True,
        )
        return [
            passage
            for row in rows
            if (passage := _to_passage(*row, audience)).score >= self._min_score
        ]

    def _check_index(self) -> None:
        """Refuse to answer from an index that no longer matches the documents."""
        try:
            chunks = chunk_documents(load_knowledge_documents())
        except (SampleDataError, ChunkingError) as error:
            raise KnowledgeIndexError(f"The knowledge base cannot be read: {error}") from error
        with _DATABASE_LOCK:
            problem = find_index_problem(self._index_path, chunks, self._embedding_model)
        if problem:
            raise KnowledgeIndexError(f"{problem} Run: {REBUILD_COMMAND}")


def create_retriever(settings: Settings | None = None, **options) -> Retriever:
    """Create a retriever from the app's settings. Options are top_k and min_score."""
    settings = settings or get_settings()
    return Retriever(
        create_embeddings(settings),
        settings.openai_embedding_model,
        settings.chroma_path,
        **options,
    )


def _checked_top_k(top_k: int) -> int:
    if not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be between 1 and {MAX_TOP_K}.")
    return top_k


def _to_passage(
    chunk_id: str, text: str, metadata: dict, distance: float, audience: Audience
) -> RetrievedPassage:
    # Collections are already separate. If one was ever filled wrongly, stop
    # rather than show internal guidance to a customer.
    if metadata.get("audience") != audience:
        raise KnowledgeIndexError(
            f"The {audience} index contains a document for another audience. Run: {REBUILD_COMMAND}"
        )
    return RetrievedPassage(
        chunk_id=chunk_id,
        doc_id=metadata["doc_id"],
        title=metadata["title"],
        section=metadata["section"],
        text=text,
        score=1 - distance,  # cosine similarity: 1 is the same direction, 0 is unrelated
    )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.rag.retriever", description="Search the knowledge base."
    )
    parser.add_argument("query")
    parser.add_argument("--internal", action="store_true", help="search internal documents instead")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    args = parser.parse_args(arguments)

    sys.stdout.reconfigure(encoding="utf-8")
    audience = Audience.INTERNAL if args.internal else Audience.PUBLIC
    try:
        retriever = create_retriever(top_k=args.top_k, min_score=args.min_score)
        passages = retriever.search(args.query, audience=audience)
    except (ConfigurationError, KnowledgeIndexError, LLMError, ValueError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1

    if not passages:
        print(f"No relevant {audience} passages found.")
    for passage in passages:
        print(f"{passage.score:.3f}  {passage.title} > {passage.section}  [{passage.chunk_id}]")
        print(f"{passage.text}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
