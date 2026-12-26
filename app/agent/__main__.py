"""Decide one sample ticket from the command line. This makes live OpenAI API calls.

    python -m app.agent T-001              only shows the decision, and writes nothing
    python -m app.agent T-001 --execute    also saves the result, and drafts the reply

Both need the database and the knowledge index. Saving means writing to the database: no money
is paid, and nobody is contacted. The option is for the person at the keyboard. The agent has
no tool that saves.
"""

import argparse
import sys

from app.agent.decisions import CheckedAction, DecisionRule, TicketDecision
from app.agent.replies import ReplyError
from app.agent.workflow import create_workflow
from app.config import ConfigurationError, get_settings
from app.database import Database, DatabaseError
from app.pipeline import (
    NotReadyError,
    TechnicalFailureError,
    check_ready,
    create_pipeline,
    format_outcome,
)
from app.rag.ingest import KnowledgeIndexError
from app.sample_data import load_sample_tickets
from app.schemas import Ticket

NOTHING_PERFORMED = "Nothing has been performed. Every action below was only checked."


def format_decision(ticket: Ticket, decision: TicketDecision) -> str:
    """Describe a decision for a person. Leaves out the customer's email address."""
    lines = [
        f"Ticket {ticket.ticket_id}: {ticket.subject}",
        ticket.body,
        "",
        f"DECISION: {decision.decision} (rule: {decision.decided_by})",
        NOTHING_PERFORMED,
        "",
        decision.reasoning,
    ]
    if decision.triage:
        triage = decision.triage
        lines += ["", f"Triage: {triage.primary_intent}, {triage.urgency} urgency, {triage.sentiment}"]
    if decision.missing:
        lines += ["", f"Ask the customer for: {', '.join(decision.missing)}"]
    permitted = decision.permitted_actions
    lines += _section(
        "Checked actions", [_describe(action, action in permitted) for action in decision.actions]
    )
    lines += _section(
        "Sources", [f"{p.title} > {p.section}  [{p.chunk_id}]" for p in decision.citations]
    )
    lines += _section(
        "Tool calls", [f"{call.tool} {call.arguments}: {call.outcome}" for call in decision.tool_calls]
    )
    return "\n".join(lines)


def _section(title: str, entries: list[str]) -> list[str]:
    return ["", f"{title}:", *(f"  - {entry}" for entry in entries)] if entries else []


def _describe(action: CheckedAction, permitted: bool) -> str:
    request, result = action.request, action.result
    items = ", ".join(item.sku for item in request.items)
    about = " ".join(filter(None, [request.order_id or "no order", items]))
    status = "permitted, not performed" if permitted else "not permitted"
    reasons = " ".join(reason.message for reason in result.reasons)
    return (
        f"{request.action_type} for {about}: {result.verdict}, ₹{result.amount_inr:,} "
        f"({status}). {reasons}"
    )


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.agent",
        description="Decide one sample ticket. Makes live OpenAI API calls, and saves nothing "
        "without --execute.",
    )
    parser.add_argument("ticket_id", help="a sample ticket, such as T-001")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="save the result in the database, once, and draft the reply. This cannot be undone",
    )
    args = parser.parse_args(arguments)
    tickets = {ticket.ticket_id: ticket for ticket in load_sample_tickets()}
    ticket = tickets.get(args.ticket_id.upper())
    if ticket is None:
        parser.error(f"unknown ticket {args.ticket_id}. Use T-001 to {max(tickets)}.")

    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")  # Windows consoles may not default to UTF-8
    if args.execute:
        return _execute(ticket)
    try:
        workflow = create_workflow()
    except (ConfigurationError, KnowledgeIndexError) as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 1
    decision = workflow.decide(ticket)
    print(_visible(format_decision(ticket, decision)))
    return 1 if decision.decided_by == DecisionRule.STEP_FAILED else 0


def _execute(ticket: Ticket) -> int:
    """Save the result. Every message says whether something was saved."""
    try:
        # Before anything that needs a key or costs money
        triggers = check_ready(Database(get_settings().database_path))
        print(f"Preflight passed: all protections are there, with {triggers} triggers.\n")
        outcome = create_pipeline().process(ticket)
    except (NotReadyError, ConfigurationError, KnowledgeIndexError) as error:
        print(f"NOTHING WAS SAVED. {error}", file=sys.stderr)
        return 1
    except TechnicalFailureError as error:
        print(f"TECHNICAL FAILURE. {error}", file=sys.stderr)
        return 1
    except (DatabaseError, ReplyError) as error:
        print(
            f"The database cannot be used: {error}\n"
            "Run the same command again to see whether a result is saved. Do not use --reset to "
            "solve this: it deletes every saved result.",
            file=sys.stderr,
        )
        return 1
    print(_visible(format_outcome(ticket, outcome)))
    return 0


def _visible(text: str) -> str:
    """Without control and invisible characters, which could change what a terminal shows."""
    keep = "\n\u200c\u200d"  # the last two join letters in Hindi, for example
    return "".join(char if char in keep or char.isprintable() else "\ufffd" for char in text)


if __name__ == "__main__":
    sys.exit(main())
