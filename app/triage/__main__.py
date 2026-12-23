"""Classify one ticket from the command line.

    python -m app.triage T-001
    python -m app.triage --text "Where is my order SS-1058?"
"""

import argparse
import sys

from app.config import ConfigurationError
from app.llm import LLMError
from app.sample_data import load_sample_tickets
from app.schemas import Ticket
from app.triage import EmptyTicketError, create_classifier


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.triage", description="Classify one ticket.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("ticket_id", nargs="?", help="a sample ticket, such as T-001")
    source.add_argument("--text", help="your own ticket text")
    args = parser.parse_args(arguments)

    if args.text is not None:
        if not 1 <= len(args.text) <= 5_000:
            parser.error("--text must be 1 to 5,000 characters long")
        ticket = Ticket(ticket_id="CLI", customer_email="cli@example.com", body=args.text)
    else:
        tickets = {ticket.ticket_id: ticket for ticket in load_sample_tickets()}
        ticket = tickets.get(args.ticket_id.upper())
        if ticket is None:
            parser.error(f"unknown ticket {args.ticket_id}. Use T-001 to {max(tickets)}.")

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles may not default to UTF-8
    try:
        result = create_classifier().classify(ticket)
    except (ConfigurationError, EmptyTicketError, LLMError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(f"{ticket.subject}\n{ticket.body}\n".lstrip())
    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
