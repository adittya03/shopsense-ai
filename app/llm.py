"""One place for creating chat models and handling their failures.

Every component calls OpenAI through this module, so the rest of the app deals
with three kinds of error instead of the many raised by OpenAI and LangChain.
"""

import logging

from langchain_core.exceptions import (
    ContextOverflowError,
    ModelAPIError,
    ModelConnectionError,
    ModelError,
    ModelRateLimitError,
    ModelRefusalError,
    ModelTimeoutError,
    OutputParserException,
)
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from pydantic import BaseModel, ValidationError

from app.config import Component, Settings

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Base class. The message is safe to log and never contains the API key."""


class LLMConfigurationError(LLMError):
    """The key, model, permissions, credit or request is wrong. Retrying will not help."""


class LLMUnavailableError(LLMError):
    """OpenAI timed out, was unreachable or was overloaded. Trying later may work."""


class LLMOutputError(LLMError):
    """The model refused, or its output was incomplete or did not match the schema."""


def create_chat_model(component: Component, settings: Settings, **options) -> BaseChatModel:
    """Create the model configured for a component.

    The Responses API is always used, because tool calling with reasoning needs
    it. Temporary failures are retried by the OpenAI client.
    """
    effort = settings.reasoning_effort_for(component)
    if effort is not None:
        options["reasoning"] = {"effort": effort}
    return ChatOpenAI(
        model=settings.model_for(component),
        api_key=settings.require_api_key(),
        timeout=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
        use_responses_api=True,
        store=False,  # do not keep customer messages in OpenAI's response history
        **options,
    )


def generate_structured[T: BaseModel](
    model: BaseChatModel, schema: type[T], messages: list[BaseMessage]
) -> T:
    """Call the model and return a validated instance of the schema.

    Raises LLMConfigurationError, LLMUnavailableError or LLMOutputError.
    """
    structured_model = model.with_structured_output(schema, method="json_schema", strict=True)
    try:
        result = structured_model.invoke(messages)
    except Exception as error:
        translated = _translate(error)
        if translated is None:
            raise  # a bug in our code, not a model failure
        logger.warning("%s call failed: %s (%s)", schema.__name__, translated, type(error).__name__)
        raise translated from error
    if not isinstance(result, schema):
        raise LLMOutputError("The model returned no usable output.")
    return result


def _translate(error: Exception) -> LLMError | None:
    """Map a library error to one of ours. Return None if it is not a model failure."""
    if isinstance(error, ModelRefusalError):
        return LLMOutputError("The model declined to process this request.")
    if isinstance(error, (ValidationError, OutputParserException)):
        return LLMOutputError("The model's output was incomplete or did not match the schema.")
    if isinstance(error, ContextOverflowError):
        return LLMConfigurationError("The request is too long for this model.")
    if isinstance(error, ModelRateLimitError):
        if getattr(error, "code", None) == "insufficient_quota":
            return LLMConfigurationError("The OpenAI account has no credit left.")
        return LLMUnavailableError("OpenAI's rate limit was reached.")
    if isinstance(error, ModelTimeoutError):
        return LLMUnavailableError("OpenAI did not respond in time.")
    if isinstance(error, (ModelConnectionError, ModelAPIError)):
        return LLMUnavailableError("OpenAI could not be reached or had a server error.")
    if type(error) is ValueError:
        # LangChain raises this when a response arrives but is marked as failed.
        return LLMUnavailableError("OpenAI reported that the request failed.")
    if isinstance(error, (ModelError, OpenAIError)):
        return LLMConfigurationError(
            "OpenAI rejected the request. Check the API key, model name and reasoning effort, "
            "or run: python -m scripts.check_openai"
        )
    return None
