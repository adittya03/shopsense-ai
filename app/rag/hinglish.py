"""Turn Hinglish questions into rough English search text, using a fixed phrase table.

"Paisa wapas kaise milega" becomes "money back how get", which finds the refund rules
in the English help pages. The result is used only for searching. The customer's own
words are what the answer generator receives.

The phrase table is frozen. It is checked against its fingerprint before use, so that
its test results stay meaningful. An improved table must be a new version with a new
fingerprint, tested on new questions.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from app.config import DATA_DIR
from app.rag.ingest import KnowledgeIndexError

TABLE_PATH = DATA_DIR / "hinglish-phrase-table-v1-frozen.json"
TABLE_VERSION = 1
TABLE_SHA256 = "11fb57121840d3203da121a63c82a48af89bddda708f6f054a15c3448a682c0c"

_TOKEN = re.compile(r"[\w₹][\w,.₹-]*\w|\w|[.?!]")
_WORD = re.compile(r"[a-z]+")


@dataclass(frozen=True)
class _Table:
    spelling_rules: tuple[tuple[re.Pattern, str], ...]
    markers: frozenset[str]
    minimum_markers: int
    # Simplified words -> (English meaning, whether it carries real content)
    phrases: dict[tuple[str, ...], tuple[str, bool]]
    longest: int


def is_hinglish(question: str) -> bool:
    """True if the question has enough different common Hindi words.

    A single match is not enough, because a few look like English words.
    """
    table = _load_table()
    words = {_simplify(word, table.spelling_rules) for word in _WORD.findall(question.lower())}
    return len(words & table.markers) >= table.minimum_markers


def normalise(text: str) -> str | None:
    """Return English search text, or None if too little was understood.

    Use this only for text from a question that is_hinglish(). Unknown words stay as
    typed. Translating only small words, such as "kab", does not count as understood.
    """
    table = _load_table()
    tokens = _TOKEN.findall(text)
    simplified = [_simplify(token, table.spelling_rules) for token in tokens]
    output: list[str] = []
    understood = False
    position = 0
    while position < len(tokens):
        for length in range(min(table.longest, len(tokens) - position), 0, -1):
            found = table.phrases.get(tuple(simplified[position : position + length]))
            if found:
                english, has_content = found
                output.append(english)
                understood = understood or has_content
                position += length
                break
        else:
            output.append(tokens[position])
            position += 1
    if not understood:
        return None
    return re.sub(r"\s+([.?!])", r"\1", " ".join(word for word in output if word))


def _simplify(word: str, rules: tuple[tuple[re.Pattern, str], ...]) -> str:
    """Give spellings such as "waapas" and "vapas" the same form."""
    word = word.lower()
    for pattern, replacement in rules:
        word = pattern.sub(replacement, word)
    return word


@lru_cache
def _load_table(path: Path = TABLE_PATH) -> _Table:
    """Read the frozen table. Raises KnowledgeIndexError if it is missing or changed."""
    try:
        content = path.read_bytes()
    except OSError as error:
        raise KnowledgeIndexError(f"The Hinglish phrase table cannot be read: {path}") from error
    # Git may change line endings on Windows. That does not change the table.
    if hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() != TABLE_SHA256:
        raise KnowledgeIndexError(
            f"The Hinglish phrase table has been changed: {path.name}. Restore version "
            f"{TABLE_VERSION}, or give the new table its own version and fingerprint."
        )
    data = json.loads(content)
    rules = tuple((re.compile(pattern), text) for pattern, text in data["spelling_rules"])
    phrases = {
        tuple(_simplify(word, rules) for word in spelling.split()): (english, has_content)
        for section, has_content in (("small_words", False), ("content_phrases", True))
        for english, spellings in data[section].items()
        for spelling in spellings
    }
    return _Table(
        spelling_rules=rules,
        markers=frozenset(_simplify(word, rules) for word in data["detection"]["markers"]),
        minimum_markers=data["detection"]["minimum_different_markers"],
        phrases=phrases,
        longest=max(map(len, phrases)),
    )
