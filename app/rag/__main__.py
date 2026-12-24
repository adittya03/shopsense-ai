"""Ask the public knowledge base a question.

    python -m app.rag "How long do card refunds take?"
"""

import argparse
import sys

from app.config import ConfigurationError
from app.llm import LLMError
from app.rag.assistant import create_assistant
from app.rag.ingest import KnowledgeIndexError
from app.rag.retriever import EmptyQueryError


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.rag", description="Ask the public knowledge base a question."
    )
    parser.add_argument("question")
    args = parser.parse_args(arguments)

    sys.stdout.reconfigure(encoding="utf-8")
    try:
        result = create_assistant().ask(args.question)
    except (ConfigurationError, EmptyQueryError, KnowledgeIndexError, LLMError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(result.answer)
    if result.citations:
        print("\nSources:")
    for passage in result.citations:
        print(f"  {passage.title} > {passage.section}  [{passage.chunk_id}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
