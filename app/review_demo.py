"""Sample reviews for trying the review commands without an API key.

ONLY THE AI ANSWERS ARE PREWRITTEN: what triage says, which passage the search finds, which
order the agent looks up, and which remedy it suggests. No model is called. A live AI could
answer differently.

Everything after that is the real application code: the agent's tools, the policy check, the
decision rules, recording an action or opening a review, and later the human decision.

The database is passed in. app/review_cli.py makes sure that it is never the normal one.
"""

from datetime import date

from app.agent.decisions import DecisionDraft
from app.agent.executor import ExecutionResult, execute_decision
from app.agent.tools import ToolContext, build_tools
from app.agent.workflow import TicketWorkflow
from app.database import Database
from app.rag.chunking import chunk_documents
from app.sample_data import (
    load_knowledge_documents,
    load_orders,
    load_prior_actions,
    load_sample_tickets,
)
from app.schemas import RetrievedPassage, Ticket, TriageResult

# A second request for something in T-015. By itself, it is within the refund limit.
FOLLOW_UP = Ticket(
    ticket_id="DEMO-FOLLOW-UP",
    customer_email="neha.gupta@example.com",
    subject="Photos of the broken lamps",
    body="I can send photos now. Please refund the two shattered table lamps from SS-1056.",
)
FIRST_TICKETS = ("T-001", "T-010", "T-015")  # within the limit, dangerous, over the limit


def prepare_demo(database: Database, *, today: date) -> list[ExecutionResult]:
    """Replace the demo database with sample data, and run the first tickets."""
    tickets = {ticket.ticket_id: ticket for ticket in load_sample_tickets()}
    database.reset(load_orders(), load_prior_actions())
    return [_run(tickets[ticket_id], database, today) for ticket_id in FIRST_TICKETS]


def add_follow_up(database: Database, *, today: date) -> ExecutionResult:
    """Run the second request. A repeated call finds what the first one recorded."""
    return _run(FOLLOW_UP, database, today)


def _run(ticket: Ticket, database: Database, today: date) -> ExecutionResult:
    workflow = TicketWorkflow(
        PrewrittenTriage(), PrewrittenSearch(), PrewrittenAgent(), database, today
    )
    return execute_decision(ticket, workflow.decide(ticket), database=database, today=today)


# --- Prewritten AI answers ----------------------------------------------------


def _triage(urgency: str, summary: str, order_id: str, products: list[str]) -> TriageResult:
    return TriageResult(
        primary_intent="damaged_item",
        secondary_intents=[],
        urgency=urgency,
        sentiment="negative",
        entities={"order_ids": [order_id], "products": products, "amounts_inr": [], "dates": []},
        summary=summary,
    )


def _refund(order_id: str, *items: tuple[str, int]) -> dict:
    return {
        "action_type": "refund",
        "order_id": order_id,
        "reason": "arrived_damaged",
        "items": [{"sku": sku, "quantity": quantity} for sku, quantity in items],
        "meets_return_condition": None,  # it matters only for returns
    }


TRIAGE = {
    "T-001": _triage("high", "A lamp arrived broken.", "SS-1042", ["lamp"]),
    "T-010": _triage("critical", "A power bank smoked.", "SS-1051", ["power bank"]),
    "T-015": _triage("high", "Lamps and earbuds arrived broken.", "SS-1056", ["lamps", "earbuds"]),
    FOLLOW_UP.ticket_id: _triage("high", "The lamps arrived broken.", "SS-1056", ["lamps"]),
}
# T-010 has no suggestion: a critical ticket goes to a person without an investigation.
SUGGESTIONS = {
    "T-001": _refund("SS-1042", ("HM-LMP-01", 1)),
    "T-015": _refund("SS-1056", ("HM-LMP-01", 2), ("EL-BUD-01", 1)),
    FOLLOW_UP.ticket_id: _refund("SS-1056", ("HM-LMP-01", 2)),
}


class PrewrittenTriage:
    """Stands in for TriageClassifier."""

    def classify(self, ticket: Ticket) -> TriageResult:
        return TRIAGE[ticket.ticket_id]


class PrewrittenSearch:
    """Stands in for the retriever. The passage itself is from the real knowledge base."""

    def search(self, question: str, *, audience: str, top_k: int) -> list[RetrievedPassage]:
        chunk = next(
            chunk
            for chunk in chunk_documents(load_knowledge_documents())
            if chunk.doc_id == "damaged-defective-wrong-items" and chunk.audience == audience
        )
        return [RetrievedPassage(**chunk.model_dump(exclude={"audience"}), score=1.0)]


class PrewrittenAgent:
    """Stands in for SupportAgent. It really uses the agent's tools, which can only read."""

    def draft(self, ticket: Ticket, triage: TriageResult, context: ToolContext) -> DecisionDraft:
        suggestion = SUGGESTIONS[ticket.ticket_id]
        tools = {tool.name: tool for tool in build_tools(context)}
        for name, arguments in (
            ("lookup_order", {"order_id": suggestion["order_id"]}),
            ("check_policy", {"proposed_actions": [suggestion]}),
        ):
            tools[name].invoke({"type": "tool_call", "id": name, "name": name, "args": arguments})
        return DecisionDraft(
            decision="resolve",
            reasoning="Prewritten for the demo. No AI model was asked.",
            proposed_actions=[suggestion],
            cited_chunk_ids=[passage.chunk_id for passage in context.passages],
        )
