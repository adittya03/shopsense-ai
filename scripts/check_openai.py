"""Check that the configured models work on YOUR OpenAI account.

    python -m scripts.check_openai

Documentation shows which models exist; only a real call shows which ones your
account can use. Each chat model must pass a structured-output call and a tool
call, using the same reasoning effort as the application. A full run makes a few
very small requests and costs well under one US cent on the default models.
"""

import json
import sys
from collections.abc import Callable

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

from app.config import Component, ConfigurationError, Settings, get_settings

COMPONENTS: tuple[Component, ...] = ("triage", "answer", "agent")

ORDER_TOOL = {
    "type": "function",
    "name": "lookup_order",
    "description": "Look up an order by its ID.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "additionalProperties": False,
    },
}


class Probe(BaseModel):
    order_id: str


class CheckFailed(Exception):
    """The call succeeded, but the model did not do what the app needs."""


def _reasoning(effort: str | None) -> dict:
    return {"reasoning": {"effort": effort}} if effort else {}


def check_structured_output(client: OpenAI, model: str, effort: str | None) -> None:
    response = client.responses.parse(
        model=model,
        input="Extract the order ID: 'Where is my order SS-1042?'",
        text_format=Probe,
        **_reasoning(effort),
    )
    if response.output_parsed is None or response.output_parsed.order_id != "SS-1042":
        raise CheckFailed(f"unexpected structured output: {response.output_text!r}")


def check_tool_call(client: OpenAI, model: str, effort: str | None) -> None:
    response = client.responses.create(
        model=model,
        input="Use the tool to look up order SS-1042.",
        tools=[ORDER_TOOL],
        **_reasoning(effort),
    )
    calls = [item for item in response.output if item.type == "function_call"]
    if not calls or json.loads(calls[0].arguments) != {"order_id": "SS-1042"}:
        raise CheckFailed("the model did not call the tool with the order ID")


def check_embedding(client: OpenAI, model: str) -> None:
    result = client.embeddings.create(model=model, input="return policy")
    if not result.data or not result.data[0].embedding:
        raise CheckFailed("no embedding was returned")


def run_checks(client: OpenAI, settings: Settings) -> bool:
    """Run every check, print one line for each, and return True if all pass."""
    checks: list[tuple[str, Callable[[], None]]] = []

    # Components that share a model and effort need only one check.
    pairs = dict.fromkeys(
        (settings.model_for(c), settings.reasoning_effort_for(c)) for c in COMPONENTS
    )
    for model, effort in pairs:
        label = f"{model} (reasoning: {effort or 'not sent'})"
        checks.append(
            (f"{label} structured output",
             lambda m=model, e=effort: check_structured_output(client, m, e))
        )
        checks.append(
            (f"{label} tool calling", lambda m=model, e=effort: check_tool_call(client, m, e))
        )
    embedding_model = settings.openai_embedding_model
    checks.append((f"{embedding_model} embeddings", lambda: check_embedding(client, embedding_model)))

    all_passed = True
    for label, check in checks:
        try:
            check()
            print(f"PASS  {label}")
        except (OpenAIError, CheckFailed, ValidationError, json.JSONDecodeError) as error:
            all_passed = False
            print(f"FAIL  {label}\n      {type(error).__name__}: {error}")
    return all_passed


def main() -> int:
    settings = get_settings()
    try:
        api_key = settings.require_api_key()
    except ConfigurationError as error:
        print(f"Configuration error: {error}")
        return 2
    client = OpenAI(
        api_key=api_key,
        timeout=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
    )
    return 0 if run_checks(client, settings) else 1


if __name__ == "__main__":
    sys.exit(main())
