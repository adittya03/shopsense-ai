"""The three read-only tools that the agent may use while it investigates a ticket.

    lookup_order       facts about an order named in the ticket
    search_knowledge   passages from the public help pages
    check_policy       what store policy says about proposed actions

The model chooses which tool to call and with what arguments. It cannot choose the
customer, the permitted orders, the date or the database: those are in a ToolContext,
which is created for one ticket and never shown to the model.

A mistake by the model, such as a wrong argument, gets a message it can learn from. A
failure of the system, such as an unreadable database, is raised and stops the agent,
because a model that sees "database unavailable" might guess instead.
"""

import json
import logging
import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Self

from langchain_core.tools import BaseTool
from pydantic import Field, ValidationError, field_validator

from app.agent.decisions import ActionProposal, CheckedAction, ToolCall, check_proposals
from app.agent.policy_rules import find_customer_order
from app.database import Database, DatabaseError
from app.rag.assistant import ANSWER_TOP_K
from app.rag.ingest import KnowledgeIndexError
from app.rag.multi_question import MultiQuestionRetriever
from app.rag.retriever import Retriever
from app.sample_data import SampleDataError, load_knowledge_documents
from app.schemas import (
    ActionRecord,
    Audience,
    Order,
    OrderItem,
    RetrievedPassage,
    StrictModel,
    Ticket,
    TriageResult,
    normalize_order_id,
)
from app.triage.entities import clean_entities

logger = logging.getLogger(__name__)

MAX_PROBLEMS = 5  # described to the model for one invalid call


# --- Reading the database -----------------------------------------------------


class ReadOnlyDatabase:
    """The two parts of Database that the tools need, on a connection that cannot write.

    SQLite itself refuses any change on a "mode=ro" connection, and that cannot be
    switched off. A missing file is an error, whereas a normal connection creates it.

    Database opens its own connections and has no read-only option, so the queries are
    repeated here. A test compares both classes for every order.
    """

    def __init__(self, path: Path):
        self.path = path

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        connection = None
        try:
            # as_uri() also escapes characters such as "?" and "%" in folder names.
            uri = f"{self.path.absolute().as_uri()}?mode=ro"
            connection = sqlite3.connect(uri, uri=True, timeout=10)
            connection.row_factory = sqlite3.Row
            yield connection
        except sqlite3.Error as error:
            raise DatabaseError(
                f"Cannot read the database at {self.path}: {error}. "
                "If it is not set up yet, run: python -m app.database --reset"
            ) from error
        finally:
            if connection is not None:
                connection.close()

    def get_order(self, order_id: str) -> Order | None:
        """Same as Database.get_order."""
        order_id = normalize_order_id(order_id)
        with self._open() as connection:
            row = connection.execute(
                "SELECT * FROM orders WHERE order_id = ?", (order_id,)
            ).fetchone()
            if row is None:
                return None
            items = connection.execute(
                """SELECT sku, name, category, quantity, unit_price_inr, returnable
                   FROM order_items WHERE order_id = ? ORDER BY rowid""",
                (order_id,),
            ).fetchall()
        return Order(**dict(row), items=[OrderItem(**dict(item)) for item in items])

    def list_actions(self, *, order_id: str) -> list[ActionRecord]:
        """Same as Database.list_actions, but always for one order."""
        with self._open() as connection:
            rows = connection.execute(
                "SELECT * FROM actions WHERE order_id = ? ORDER BY action_id",
                (normalize_order_id(order_id),),
            ).fetchall()
        return [ActionRecord(**dict(row)) for row in rows]


# --- Context ------------------------------------------------------------------


@dataclass(frozen=True)
class ToolContext:
    """What the tools may use for ONE ticket, and a record of what they did.

    Create it with for_ticket, and never share it between tickets.
    """

    # Fixed by our code. The model never sees or changes these.
    customer_email: str = field(repr=False)
    order_ids: tuple[str, ...]  # the only orders that may be looked up
    database: ReadOnlyDatabase
    retriever: Retriever | MultiQuestionRetriever
    today: date

    # Filled in while the tools run. The model may use several tools at the same moment,
    # so these are changed only through the methods below, which hold the lock.
    calls: list[ToolCall] = field(default_factory=list, repr=False)
    passages: list[RetrievedPassage] = field(default_factory=list, repr=False)
    orders_viewed: list[str] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @classmethod
    def for_ticket(
        cls,
        ticket: Ticket,
        triage: TriageResult,
        *,
        database: Database,
        retriever: Retriever | MultiQuestionRetriever,
        today: date,
    ) -> Self:
        """Prepare the context for a ticket.

        Order IDs are compared with the ticket's own text again. The tools therefore do
        not depend on an earlier step having removed IDs that a model invented.
        """
        text = f"{ticket.subject}\n{ticket.body}"
        written = clean_entities(triage.entities, text).order_ids
        return cls(
            customer_email=ticket.customer_email,
            order_ids=tuple(dict.fromkeys(normalize_order_id(order_id) for order_id in written)),
            database=ReadOnlyDatabase(database.path),
            retriever=retriever,
            today=today,
        )

    def record_call(self, tool: str, arguments: dict[str, Any], outcome: str) -> None:
        """Add a call to the ticket's log.

        The application's own log gets only the tool and outcome, because the arguments
        can contain the customer's words.
        """
        # A copy that can always be saved, even if the model sent broken characters.
        text = json.dumps(arguments, ensure_ascii=False).encode("utf-8", errors="replace")
        call = ToolCall(tool=tool, arguments=json.loads(text), outcome=outcome)
        with self._lock:
            self.calls.append(call)
        logger.info("Tool %s: %s", tool, outcome)

    def add_passages(self, passages: list[RetrievedPassage]) -> None:
        """Remember retrieved passages, without repeats. Only these may be cited.

        Raises KnowledgeIndexError if one is not from a public document. The retriever
        separates audiences already, so this only matters if something else is broken.
        """
        _require_public(passages)
        with self._lock:
            known = {passage.chunk_id for passage in self.passages}
            for passage in passages:
                if passage.chunk_id not in known:
                    known.add(passage.chunk_id)
                    self.passages.append(passage)

    def mark_viewed(self, order_id: str) -> None:
        with self._lock:
            if order_id not in self.orders_viewed:
                self.orders_viewed.append(order_id)


def _require_public(passages: list[RetrievedPassage]) -> None:
    try:
        documents = load_knowledge_documents()
    except SampleDataError as error:
        raise KnowledgeIndexError(f"The knowledge base cannot be read: {error}") from error
    public = {document.doc_id for document in documents if document.audience == Audience.PUBLIC}
    if any(passage.doc_id not in public for passage in passages):
        raise KnowledgeIndexError("The agent may only use passages from public documents.")


# --- What the model fills in --------------------------------------------------
#
# LLM output, so no field has a default (see app/schemas.py).


class LookupOrderInput(StrictModel):
    order_id: str = Field(description="An order ID written in the ticket, such as SS-1234.")

    @field_validator("order_id")
    @classmethod
    def check_not_blank(cls, value: str) -> str:
        return _not_blank(value)


class SearchKnowledgeInput(StrictModel):
    question: str = Field(description="One question about store policy or products.")

    @field_validator("question")
    @classmethod
    def check_not_blank(cls, value: str) -> str:
        return _not_blank(value)


class CheckPolicyInput(StrictModel):
    proposed_actions: list[ActionProposal] = Field(
        description="Every action you are considering for this ticket. Send them together, "
        "because they are checked against each other."
    )

    @field_validator("proposed_actions")
    @classmethod
    def check_not_empty(cls, value: list[ActionProposal]) -> list[ActionProposal]:
        if not value:
            raise ValueError("list at least one action")
        return value


def _not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value.strip()


# --- What each tool does ------------------------------------------------------
#
# Each returns a short outcome for the log, and the reply for the model.

Reply = dict[str, Any]

# Only these fields are shown to the model. A field added to Order later stays hidden
# until it is listed here. The customer's name and email are left out on purpose.
ORDER_FIELDS = {
    "order_id", "status", "payment_method", "order_date", "expected_delivery",
    "shipped_date", "delivered_date", "tracking_number", "items",
}  # fmt: skip
# An earlier action's reason is left out: it is free text that may repeat an old ticket.
ACTION_FIELDS = {"action_type", "sku", "amount_inr", "status", "created_at"}


def _lookup_order(context: ToolContext, request: LookupOrderInput) -> tuple[str, Reply]:
    order_id = normalize_order_id(request.order_id)
    if order_id not in context.order_ids:  # checked before the database is touched
        return "not_in_ticket", {
            "status": "not_in_ticket",
            "message": "This order ID is not in the ticket. Use only IDs the customer wrote.",
        }
    order = find_customer_order(context.database, order_id, context.customer_email)
    if order is None:
        # The same for an unknown order and another customer's, so that nothing is revealed.
        return "not_matched", {
            "status": "not_matched",
            "message": "No order matches this ID and the customer's email address.",
        }
    earlier = context.database.list_actions(order_id=order.order_id)
    context.mark_viewed(order.order_id)
    return "found", {
        "status": "found",
        "order": order.model_dump(mode="json", include=ORDER_FIELDS),
        "earlier_actions": [a.model_dump(mode="json", include=ACTION_FIELDS) for a in earlier],
    }


def _search_knowledge(context: ToolContext, request: SearchKnowledgeInput) -> tuple[str, Reply]:
    passages = context.retriever.search(
        request.question, audience=Audience.PUBLIC, top_k=ANSWER_TOP_K
    )
    context.add_passages(passages)
    if not passages:
        return "nothing_found", {
            "status": "nothing_found",
            "message": "The help pages have nothing relevant. Do not guess the policy.",
        }
    shown = {"chunk_id", "title", "section", "text"}
    return f"found {len(passages)}", {
        "status": "found",
        "passages": [passage.model_dump(include=shown) for passage in passages],
    }


def _check_policy(context: ToolContext, request: CheckPolicyInput) -> tuple[str, Reply]:
    # The function that also checks the final draft, so the agent is told the same thing.
    checked = check_proposals(
        request.proposed_actions,
        ticket_order_ids=list(context.order_ids),
        customer_email=context.customer_email,
        database=context.database,
        today=context.today,
    )
    outcome = ", ".join(_verdict_of(action) for action in checked)
    return outcome, {
        "status": "checked",
        # The policy messages call the other actions in the list "earlier" ones.
        "message": "Nothing has been performed. Each action was checked as if the allowed "
        "ones before it in the list had been carried out.",
        "actions": [_describe(action) for action in checked],
    }


def _verdict_of(action: CheckedAction) -> str:
    return "conflict" if action.conflicts else action.result.verdict.value


def _describe(action: CheckedAction) -> Reply:
    request, result = action.request, action.result
    reply = {
        "action_type": request.action_type.value,
        "order_id": request.order_id,
        "items": [item.sku for item in request.items],
        "verdict": result.verdict.value,
        "reasons": [reason.model_dump(mode="json") for reason in result.reasons],
        "missing": result.missing,
        "amount_inr": result.amount_inr,
    }
    if action.ignored_order_id:
        reply["note"] = "The order ID was ignored because it is not in the ticket."
    if action.conflicts:
        reply["note"] = "This cannot be combined with an earlier action in the list."
    return reply


# --- Tools for LangChain ------------------------------------------------------


class _AgentTool(BaseTool):
    """A LangChain tool that validates and logs every call itself.

    LangChain would reject invalid arguments before the tool runs, and those attempts
    would then be missing from the log. It is therefore given a plain JSON schema, which
    it shows to the model but does not enforce.
    """

    context: ToolContext = Field(exclude=True, repr=False)
    input_model: type[StrictModel]
    action: Callable[[ToolContext, Any], tuple[str, Reply]]

    def _run(self, /, **arguments: Any) -> str:
        # "/" lets the model send an argument named "self" without breaking the call.
        try:
            request = self.input_model.model_validate(arguments)
        except ValidationError as error:
            self.context.record_call(self.name, arguments, "invalid_input")
            return _to_json({"status": "invalid_input", "problems": _explain(error)})
        try:
            outcome, reply = self.action(self.context, request)
        except Exception as error:
            self.context.record_call(self.name, arguments, f"failed: {type(error).__name__}")
            raise
        self.context.record_call(self.name, arguments, outcome)
        return _to_json(reply)


def build_tools(context: ToolContext) -> list[BaseTool]:
    """Create the tools for one ticket."""

    def tool(name: str, description: str, input_model: type[StrictModel], action) -> BaseTool:
        return _AgentTool(
            name=name,
            description=description,
            args_schema=input_model.model_json_schema(),
            context=context,
            input_model=input_model,
            action=action,
        )

    return [
        tool(
            "lookup_order",
            "Get the status, dates, items and earlier actions of an order named in the ticket.",
            LookupOrderInput,
            _lookup_order,
        ),
        tool(
            "search_knowledge",
            "Search the public help pages for store policies and product information.",
            SearchKnowledgeInput,
            _search_knowledge,
        ),
        tool(
            "check_policy",
            "Check whether store policy permits actions. This only checks: nothing is refunded, "
            "replaced, collected or cancelled.",
            CheckPolicyInput,
            _check_policy,
        ),
    ]


def _to_json(reply: Reply) -> str:
    return json.dumps(reply, ensure_ascii=False)


def _explain(error: ValidationError) -> list[dict[str, str]]:
    """Describe what is wrong in a short form that the model can act on."""
    return [
        {"field": ".".join(str(part) for part in detail["loc"]), "problem": detail["msg"]}
        for detail in error.errors()[:MAX_PROBLEMS]
    ]
