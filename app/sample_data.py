"""Load and validate the files in data/."""

from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from app.config import DATA_DIR
from app.schemas import KnowledgeDocument, KnowledgeQuestion, NewAction, Order, SampleTicket


class SampleDataError(RuntimeError):
    """A data file is missing or does not match its schema."""


def _load_json[T](path: Path, item_type: type[T]) -> list[T]:
    try:
        return TypeAdapter(list[item_type]).validate_json(path.read_bytes())
    except FileNotFoundError as error:
        raise SampleDataError(f"Missing data file: {path}") from error
    except ValidationError as error:
        raise SampleDataError(f"Invalid data in {path}:\n{error}") from error


def load_orders(path: Path = DATA_DIR / "orders.json") -> list[Order]:
    return _load_json(path, Order)


def load_prior_actions(path: Path = DATA_DIR / "prior_actions.json") -> list[NewAction]:
    """Actions that happened before the demo starts, such as an earlier refund."""
    return _load_json(path, NewAction)


def load_sample_tickets(path: Path = DATA_DIR / "sample_tickets.json") -> list[SampleTicket]:
    return _load_json(path, SampleTicket)


def load_knowledge_questions(
    path: Path = DATA_DIR / "knowledge_questions.json",
) -> list[KnowledgeQuestion]:
    return _load_json(path, KnowledgeQuestion)


def load_knowledge_documents(folder: Path = DATA_DIR / "knowledge_base") -> list[KnowledgeDocument]:
    """Read every Markdown document. Each starts with a 'key: value' header."""
    paths = sorted(folder.glob("*.md"))
    if not paths:
        raise SampleDataError(f"No knowledge-base documents found in {folder}")
    documents = [_parse_document(path) for path in paths]
    if len({document.doc_id for document in documents}) != len(documents):
        raise SampleDataError("Two knowledge-base documents have the same doc_id")
    return documents


def _parse_document(path: Path) -> KnowledgeDocument:
    parts = path.read_text(encoding="utf-8").split("---\n", 2)
    if len(parts) != 3 or parts[0].strip():
        raise SampleDataError(f"{path.name}: expected a header between two '---' lines")
    header = dict(line.split(": ", 1) for line in parts[1].splitlines() if ": " in line)
    try:
        return KnowledgeDocument(**header, text=parts[2].strip())
    except (ValidationError, TypeError) as error:
        raise SampleDataError(f"{path.name}: invalid header or empty text:\n{error}") from error
