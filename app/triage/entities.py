"""Clean up extracted entities with plain code.

A wrong order ID could lead to action on the wrong order, so IDs are not taken
from the model on trust. Each one must appear in the ticket.
"""

import re
from collections.abc import Iterable

from app.schemas import ExtractedEntities

# "SS-1042", "ss1042", "SS 1042", "#SS - 1042", and dashes that phones insert.
ORDER_ID = re.compile(
    r"(?<![A-Z0-9])SS\s?[-\u2010-\u2015\u2212]?\s?([0-9]{4})(?![A-Z0-9])", re.IGNORECASE
)


def clean_entities(entities: ExtractedEntities, ticket_text: str) -> ExtractedEntities:
    return ExtractedEntities(
        order_ids=_verified_order_ids(entities.order_ids, ticket_text),
        products=_unique(text.strip() for text in entities.products),
        amounts_inr=_unique(amount for amount in entities.amounts_inr if amount > 0),
        dates=_unique(text.strip() for text in entities.dates),
    )


def _verified_order_ids(candidates: list[str], ticket_text: str) -> list[str]:
    """Combine IDs found by pattern with those the model recognised from context."""
    found = [f"SS-{digits}" for digits in ORDER_ID.findall(ticket_text)]
    for candidate in map(str.strip, candidates):
        if match := ORDER_ID.search(candidate):
            candidate = f"SS-{match.group(1)}"
            if candidate in found:
                continue
            # The model may add the prefix to "order number 1042".
            written = match.group(1)
        else:
            written = candidate.lstrip("#").strip()
        if not re.search(r"[0-9]", written) or not _appears_in(written, ticket_text):
            continue  # not an ID, or invented by the model
        # Keep other formats as written, so the customer can be asked to check them.
        found.append(f"SS-{written}" if re.fullmatch(r"[0-9]{4}", written) else written)
    return _unique(found)


def _appears_in(value: str, text: str) -> bool:
    """Match whole values only, so '1042' is not found inside a phone number."""
    pattern = rf"(?<![A-Z0-9]){re.escape(value)}(?![A-Z0-9])"
    return bool(value) and re.search(pattern, text, re.IGNORECASE) is not None


def _unique[T](values: Iterable[T]) -> list[T]:
    """Remove blanks and repeats, keeping the original order."""
    return list(dict.fromkeys(value for value in values if value))
