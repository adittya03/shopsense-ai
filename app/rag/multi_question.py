"""Find evidence for every part of a question that asks several things.

One search turns the whole question into a single vector, so one part can hide
another. When a customer clearly asks two or more questions, each part is also
searched on its own and its best passages are added to the normal results.

The parts are exact pieces of the customer's text. If the rules are unsure they do not
split, and the search works exactly as it would without this module.

Hinglish questions also need words that the English help pages use, so their parts are
turned into rough English by a fixed phrase table (see hinglish.py). This affects only
the extra searches. No language model is involved.
"""

import re
from itertools import islice

from app.rag.hinglish import is_hinglish, normalise
from app.rag.retriever import MAX_QUERY_CHARS, Retriever
from app.schemas import Audience, RetrievedPassage

MAX_PARTS = 3  # also limits the cost of a message full of questions
PART_TOP_K = 2
MAX_PASSAGES = 9

MAX_JOINS = 20  # per sentence, so that text full of commas stays quick to process
MIN_WORDS = 3  # shorter pieces, such as "and why?", say too little to search for


# --- Splitting ----------------------------------------------------------------

# Ends of sentences. The "." in "Rs. 500" and "no. 5" is not one.
_SENTENCE_END = re.compile(
    r"(?<=[?!।])(?![?!।])\s*|(?<=\.)(?<!\brs\.)(?<!\bno\.)\s+|\n+", re.IGNORECASE
)
# Places where a second question MIGHT start. Whether it does is decided below, so
# "plates and cups" or "lamp aur speaker" is never split. "Or" and "ya" are left out,
# because they usually offer a choice within one question.
_JOIN = re.compile(r"\s*,?\s+(?:and\s+also|and|also|plus|aur)\s+|\s*,\s+", re.IGNORECASE)

_AUXILIARY = r"(?:can|could|do|does|did|is|are|was|were|will|would|should|may|am|has|have)"
# "Is it safe" is a question, but "is still sealed" and "can be used" are not. The
# difference is the subject that follows.
_SUBJECT = (
    r"(?:i|you|we|they|he|she|it|there|this|that|these|those|the|my|your|our|their|a|an|any|"
    r"cod|cash|upi|emi|delivery|shipping|returns?|refunds?|replacements?|warranty|pickups?|"
    r"payments?|coupons?|gift|cards?|orders?|invoices?|tracking|repairs?)"
)
_ENGLISH_QUESTION = (
    rf"(?:{_AUXILIARY}\s+{_SUBJECT}\b"
    rf"|(?:how|what|when|where|which|who|why)\s+(?:\S+\s+){{0,3}}?{_AUXILIARY}\b"
    r"|how\s+to\b|what\s+happens\b|which\s+\w+\s+\w+)"
)
_ENGLISH_REQUEST = (
    r"(?:(?:please\s+)?(?:tell\s+me|let\s+me\s+know|help\s+me)"
    r"|i\s+(?:want|need|would\s+like)\s+to|i['’]d\s+like\s+to)\b"
)
_LEAD_IN = r"(?:(?:also|so|then|and|but|please|ok|okay|hi|hello|hey|plus|aur)\b[\s,]*)*"
_STARTS_ENGLISH = re.compile(
    rf"{_LEAD_IN}(?:{_ENGLISH_QUESTION}|{_ENGLISH_REQUEST})", re.IGNORECASE
)
# "If I cancel, is the refund automatic" asks its question after a comma.
_CONTAINS_ENGLISH_QUESTION = re.compile(
    rf"(?:^|,\s*){_LEAD_IN}{_ENGLISH_QUESTION}", re.IGNORECASE
)
# Hinglish usually keeps the question word inside the sentence: "paisa kab aayega".
_HINGLISH_QUESTION = re.compile(
    r"\b(?:kitn[aei]|kab|kaise|kais[ai]|kya|kahan|kidhar|kaun|kaunsa|kaunsi|konsa|konsi|"
    r"kyu|kyun|kyon)\b",
    re.IGNORECASE,
)
_HINGLISH_REQUEST = re.compile(
    r"\b(?:chahiye|chahte|chahta|chahti|kar(?:na|ni|wana|vana)\s+hai|kar\s+(?:do|dijiye|dena)|"
    r"batao|bataiye|bata\s+(?:do|dijiye))\b",
    re.IGNORECASE,
)
_SMALL_TALK = re.compile(
    r"\b(?:help\s+me|how\s+are\s+you|ask\s+(?:you\s+)?(?:something|a\s+question)|anyone\s+there|"
    r"meri\s+(?:help|madad))\b",
    re.IGNORECASE,
)
# A question made only of these words, such as "What are my options?", is a real
# question but useless as a search. The original search still covers it.
_VAGUE_WORDS = frozenset(
    "a about after all also am an and any anything are at be but can could did do does else for "
    "from get had happen happens has have he help how i if in is it me my next now of on only "
    "option options or other our please possible should so something still that the them then "
    "there these they this those to too was we were what when where which who why will with "
    "would wrong you your "
    "ab aur hai hain hoga ho ka karna karu karun karoon ke ki ko kab kaise kya main mein mera mere "
    "meri mujhe toh to ye yeh".split()
)


def split_questions(question: str) -> list[str]:
    """Return the parts to search separately, in order, or [] for a single question."""
    return list(_parts_with_background(question))


def extra_searches(question: str, *, hinglish: bool = True) -> list[str]:
    """Return the texts to search in addition to the whole question.

    For English these are the parts of a multi-part question. For Hinglish, each part
    is turned into rough English, together with any background sentence just before it.
    A part that the phrase table does not understand is searched as the customer wrote
    it. A single Hinglish question gets one extra search, or none if not understood.
    """
    parts = _parts_with_background(question)
    if not hinglish or not is_hinglish(question):
        return list(parts)
    if not parts:
        english = normalise(question[:MAX_QUERY_CHARS])
        return [english] if english else []
    searches = [
        normalise(f"{background} {part}") or part for part, background in parts.items()
    ]
    return list(dict.fromkeys(searches))


def _parts_with_background(question: str) -> dict[str, str]:
    """Map each part to the background sentences between it and the part before."""
    pieces: list[tuple[str, bool]] = []  # (text, whether it is a question or request)
    for sentence in _SENTENCE_END.split(question[:MAX_QUERY_CHARS]):
        clauses = _split_sentence(sentence.strip())
        # A request on its own ("I want to return it.") is background to the questions
        # around it. Joined to a question in one sentence, it is a part of its own.
        is_part = len(clauses) > 1 or _is_question(clauses[0])
        pieces.extend((clause, is_part) for clause in clauses)
    pieces = [(text, is_part) for text, is_part in pieces if not (is_part and _SMALL_TALK.search(text))]
    if sum(is_part for _, is_part in pieces) < 2:
        return {}

    parts: dict[str, str] = {}
    background: list[str] = []
    for text, is_part in pieces:
        if not is_part:
            background.append(text)
        elif not _is_vague(text) and text not in parts:
            parts[text] = " ".join(background).strip()
            background = []
    return dict(list(parts.items())[:MAX_PARTS])


def _split_sentence(sentence: str) -> list[str]:
    """Split where a complete question or request is followed by another one."""
    joins = list(islice(_JOIN.finditer(sentence), MAX_JOINS))
    clauses, start = [], 0
    for number, join in enumerate(joins):
        end = joins[number + 1].start() if number + 1 < len(joins) else len(sentence)
        left, right = sentence[start : join.start()], sentence[join.end() : end]
        if _stands_alone(left) and _starts_new_part(right):
            clauses.append(left.strip(" ,"))
            start = join.end()
    return [*clauses, sentence[start:].strip(" ,")]


def _is_question(clause: str) -> bool:
    if len(clause.split()) < MIN_WORDS:
        return False
    return bool(
        clause.endswith("?")
        or _CONTAINS_ENGLISH_QUESTION.search(clause)
        or _HINGLISH_QUESTION.search(clause)
    )


def _stands_alone(left: str) -> bool:
    if len(left.split()) < MIN_WORDS:
        return False
    return bool(
        _is_question(left) or _STARTS_ENGLISH.match(left.strip()) or _HINGLISH_REQUEST.search(left)
    )


def _starts_new_part(clause: str) -> bool:
    if len(clause.split()) < MIN_WORDS:
        return False
    return bool(
        _STARTS_ENGLISH.match(clause)
        or _HINGLISH_QUESTION.search(clause)
        or _HINGLISH_REQUEST.search(clause)
    )


def _is_vague(part: str) -> bool:
    return all(word in _VAGUE_WORDS for word in re.findall(r"\w+", part.lower()))


# --- Searching ----------------------------------------------------------------


class MultiQuestionRetriever:
    """A Retriever that also runs the extra searches for a question.

    The options exist so that the evaluation can compare methods.
    """

    def __init__(
        self, retriever: Retriever, *, hinglish: bool = True, max_passages: int = MAX_PASSAGES
    ):
        self._retriever = retriever
        self._hinglish = hinglish
        self._max_passages = max_passages

    def search(
        self, query: str, *, audience: Audience = Audience.PUBLIC, top_k: int | None = None
    ) -> list[RetrievedPassage]:
        """Return the normal results, followed by new passages from the extra searches.

        Every search uses the caller's audience, so extra searches can never reach more
        documents than the question itself. An error in any search is passed on.
        """
        passages = self._retriever.search(query, audience=audience, top_k=top_k)
        results = [
            self._retriever.search(text, audience=audience, top_k=PART_TOP_K)
            for text in extra_searches(query, hinglish=self._hinglish)
        ]
        if not results:
            return passages

        merged = {passage.chunk_id: passage for passage in passages}
        # Take the best passage of every search before any second one, so that the
        # limit cannot leave out a whole part.
        for rank in range(PART_TOP_K):
            for found in results:
                if rank < len(found) and len(merged) < self._max_passages:
                    merged.setdefault(found[rank].chunk_id, found[rank])
        return list(merged.values())
