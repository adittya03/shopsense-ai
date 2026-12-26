"""The support agent: a limited loop in which the model investigates one ticket.

The agent returns a DecisionDraft, which is only a suggestion. It cannot carry out an
action or decide a ticket. That happens in code, from a fresh check of every proposal
(see decisions.py).

Any failure or limit raises an error. A partly finished investigation is never returned
as if it were complete.
"""

import json
import logging
import threading
import time
from collections.abc import Callable
from typing import Any, Self

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ToolCallRequest,
)
from langchain.agents.structured_output import ProviderStrategy, StructuredOutputError
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent.decisions import DecisionDraft
from app.agent.prompts import build_system_prompt, build_ticket_message
from app.agent.tools import ToolContext, build_tools
from app.config import Settings, get_settings
from app.llm import (
    LLMError,
    LLMOutputError,
    LLMUnavailableError,
    create_chat_model,
    generate_structured,
)
from app.rag.ingest import KnowledgeIndexError
from app.sample_data import SampleDataError, load_knowledge_documents
from app.schemas import Audience, Ticket, TriageResult

logger = logging.getLogger(__name__)

# Limits for one ticket. These are starting values, to be reviewed after live runs.
MAX_MODEL_CALLS = 6  # the OpenAI client may retry each one after a network failure
MAX_TOOL_CALLS = 10

# After this time, no new model call or tool starts. This is NOT a deadline: a request that
# is already running is not interrupted. It ends when OpenAI replies, or when the client
# gives up (see OPENAI_TIMEOUT_SECONDS and OPENAI_MAX_RETRIES).
TIME_BUDGET_SECONDS = 90


class AgentLimitError(LLMError):
    """The agent used all its calls or time before it finished."""


# --- Guard --------------------------------------------------------------------


class _Guard(AgentMiddleware):
    """Limits one investigation and stops it at the first unusable reply.

    LangChain passes every model call and every tool call through these two methods.
    Create a new guard for each ticket.
    """

    def __init__(self, context: ToolContext):
        super().__init__()
        self._context = context
        self._started = time.monotonic()
        self._calls_made: set[str] = set()
        self._lock = threading.Lock()  # tools requested together run at the same time
        self.model_calls = 0
        self.tool_calls = 0

    def wrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
    ) -> ModelResponse:
        if self.model_calls >= MAX_MODEL_CALLS:
            raise AgentLimitError(f"The agent did not finish within {MAX_MODEL_CALLS} model calls.")
        self._check_time()
        self.model_calls += 1

        response = _call_model(request, handler)
        requested = _check_reply(response)
        if requested:
            # Counted here, before LangChain runs any of them. One reply that asks for many
            # tools therefore cannot pass the limit.
            self.tool_calls += requested
            if self.tool_calls > MAX_TOOL_CALLS:
                raise AgentLimitError(f"The agent asked for more than {MAX_TOOL_CALLS} tool calls.")
            self._check_time()
        return response

    def wrap_tool_call(
        self, request: ToolCallRequest, handler: Callable[[ToolCallRequest], Any]
    ) -> Any:
        call = request.tool_call
        if request.tool is None:
            return self._refuse(call, "unknown_tool", "This tool does not exist.")
        key = json.dumps([call["name"], call["args"]], sort_keys=True)
        with self._lock:
            repeated = key in self._calls_made
            self._calls_made.add(key)
        if repeated:
            return self._refuse(
                call, "repeated", "You already made this exact call. Use its earlier result."
            )
        return handler(request)

    def _refuse(self, call: dict[str, Any], status: str, message: str) -> ToolMessage:
        """Tell the model why the call did not run. The tool itself is never reached."""
        self._context.record_call(call["name"], call["args"], status)
        reply = json.dumps({"status": status, "message": message})
        return ToolMessage(reply, tool_call_id=call["id"], name=call["name"])

    def _check_time(self) -> None:
        if time.monotonic() - self._started >= TIME_BUDGET_SECONDS:
            raise AgentLimitError(
                f"The agent did not finish within its time budget of {TIME_BUDGET_SECONDS} seconds."
            )


# --- Model calls --------------------------------------------------------------


class _AgentCall:
    """Lets generate_structured run a model call that LangChain has prepared.

    generate_structured already turns every OpenAI and LangChain error into one of ours.
    It asks a model for a runnable and invokes it, so this offers those two methods.
    """

    def __init__(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]):
        self._request = request
        self._handler = handler

    def with_structured_output(self, schema: type, **options: Any) -> Self:
        return self  # the request already contains the schema and the tools

    def invoke(self, messages: list[Any]) -> ModelResponse:
        return self._handler(self._request)


def _call_model(
    request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Call the model. Every failure is an LLMError, and the original error is its cause."""
    try:
        return generate_structured(_AgentCall(request, handler), ModelResponse, request.messages)
    except LLMError:
        raise
    except StructuredOutputError as error:
        # LangChain's own error for an agent's answer, which llm.py does not know. The
        # message is ours, because LangChain's repeats what the model wrote.
        raise LLMOutputError("The agent's answer was unusable or did not match the schema.") from error
    except Exception as error:
        # Only LangChain and OpenAI code runs here, so the reply itself was unreadable.
        logger.warning("The model's reply could not be read (%s)", type(error).__name__)
        raise LLMUnavailableError("OpenAI's reply could not be read.") from error


def _check_reply(response: ModelResponse) -> int:
    """Return how many tools the reply asks for. Raises LLMOutputError if it is not sound.

    LangChain accepts a reply that contains a valid answer even if the same reply was cut
    off, was partly refused or has a broken tool call. Such a reply is not trusted here.
    """
    messages = [message for message in response.result if isinstance(message, AIMessage)]
    for message in messages:
        if message.response_metadata.get("status") != "completed":
            raise LLMOutputError("The model's reply was incomplete.")
        if any(block["type"] == "refusal" for block in message.content_blocks):
            raise LLMOutputError("The model declined to process this request.")
        if message.invalid_tool_calls:
            raise LLMOutputError("The model asked for a tool in a broken format.")
    return sum(len(message.tool_calls) for message in messages)


# --- Agent --------------------------------------------------------------------


class SupportAgent:
    """Investigates tickets. One instance can be shared, because it keeps no ticket data."""

    def __init__(self, model: BaseChatModel, guide: str):
        self._model = model
        self._guide = guide

    def draft(self, ticket: Ticket, triage: TriageResult, context: ToolContext) -> DecisionDraft:
        """Investigate one ticket and suggest a decision.

        The draft is untrusted. Pass its proposals to check_proposals, and the result to
        settle_decision, before using any part of it.

        Raises an LLMError if the model fails or reaches a limit. A DatabaseError,
        KnowledgeIndexError or LLMError from a tool is passed on. context.calls shows what
        the agent did, also after an error.
        """
        if ticket.customer_email != context.customer_email:
            raise ValueError("The context belongs to another customer's ticket.")

        guard = _Guard(context)
        agent = create_agent(
            self._model,
            tools=build_tools(context),
            system_prompt=build_system_prompt(context.today, self._guide),
            middleware=[guard],
            response_format=ProviderStrategy(DecisionDraft, strict=True),
        )
        message = HumanMessage(build_ticket_message(ticket, triage, context))
        state = agent.invoke({"messages": [message]})

        draft = state.get("structured_response")
        if not isinstance(draft, DecisionDraft):
            raise LLMOutputError("The agent stopped without an answer.")
        logger.info(
            "Agent finished with %d model calls and %d tool calls", guard.model_calls, guard.tool_calls
        )
        return draft


def create_support_agent(settings: Settings | None = None, **model_options) -> SupportAgent:
    """Create the agent from the app's settings.

    Raises ConfigurationError without an API key, or KnowledgeIndexError if the internal
    guide cannot be read.
    """
    settings = settings or get_settings()
    return SupportAgent(create_chat_model("agent", settings, **model_options), _load_guide())


def _load_guide() -> str:
    """The internal documents in full. There is one short guide, and searching it could
    miss a rule about when a person is needed."""
    try:
        documents = load_knowledge_documents()
    except SampleDataError as error:
        raise KnowledgeIndexError(f"The knowledge base cannot be read: {error}") from error
    guide = [document.text for document in documents if document.audience == Audience.INTERNAL]
    if not guide:
        raise KnowledgeIndexError("The knowledge base has no internal guide for the agent.")
    return "\n\n".join(guide)
