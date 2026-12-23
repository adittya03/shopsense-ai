"""Split knowledge-base documents into chunks that can be searched.

Each "##" section becomes one chunk, because every section states one complete
rule. Splitting by a fixed size would cut rules in half.
"""

import re
from collections import Counter

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.schemas import Audience, KnowledgeDocument, StrictModel

# No current section is this long. The limit protects search quality if someone
# adds a very long section later.
MAX_SECTION_CHARS = 1_000
OVERLAP_CHARS = 100

INTRODUCTION = "Introduction"  # text that comes before the first "##" heading

_SECTION_SPLITTER = MarkdownHeaderTextSplitter([("#", "title"), ("##", "section")])
_LENGTH_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=MAX_SECTION_CHARS, chunk_overlap=OVERLAP_CHARS
)


class ChunkingError(ValueError):
    """A document has no text that can be indexed."""


class Chunk(StrictModel):
    chunk_id: str  # stable and readable, such as "cancellations#before-dispatch"
    doc_id: str
    title: str
    section: str
    audience: Audience
    text: str

    @property
    def embedding_text(self) -> str:
        """Text used for the embedding.

        "Before dispatch" says little alone, so the document title and section
        are added. The stored text stays exactly as written in the document.
        """
        return f"{self.title} > {self.section}\n{self.text}"


def chunk_documents(documents: list[KnowledgeDocument]) -> list[Chunk]:
    return [chunk for document in documents for chunk in chunk_document(document)]


def chunk_document(document: KnowledgeDocument) -> list[Chunk]:
    """Split one document. Every chunk keeps the document's audience."""
    chunks: list[Chunk] = []
    ids_used: Counter[str] = Counter()
    for part in _SECTION_SPLITTER.split_text(document.text):
        section = part.metadata.get("section", INTRODUCTION)
        for text in _LENGTH_SPLITTER.split_text(part.page_content):
            slug = _slug(section)
            ids_used[slug] += 1
            # A repeated heading, or a long section, gives "-2", "-3" and so on.
            suffix = f"-{ids_used[slug]}" if ids_used[slug] > 1 else ""
            chunks.append(
                Chunk(
                    chunk_id=f"{document.doc_id}#{slug}{suffix}",
                    doc_id=document.doc_id,
                    title=document.title,
                    section=section,
                    audience=document.audience,
                    text=text,
                )
            )
    if not chunks:
        raise ChunkingError(f"{document.doc_id} contains headings but no text.")
    return chunks


def _slug(heading: str) -> str:
    """'Marked as delivered but not received' -> 'marked-as-delivered-but-not-received'."""
    return re.sub(r"[\W_]+", "-", heading.lower()).strip("-") or "section"
