"""Create embeddings with OpenAI, using the same error types as app/llm.py."""

import logging
from collections.abc import Callable

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAIError,
    RateLimitError,
)

from app.config import Settings
from app.llm import LLMConfigurationError, LLMError, LLMOutputError, LLMUnavailableError

logger = logging.getLogger(__name__)


class SafeEmbeddings(Embeddings):
    """Wraps an embeddings client so that every failure is an LLMError.

    The mapping in app/llm.py is for chat calls. Embedding calls raise OpenAI's
    own errors, and there a rate limit would be mistaken for a bad setting.
    """

    def __init__(self, client: Embeddings):
        self._client = client

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._call(lambda: self._client.embed_documents(texts))
        # A missing vector would attach text to the wrong embedding.
        if len(vectors) != len(texts) or not vectors[0] or len({len(v) for v in vectors}) != 1:
            raise LLMOutputError("OpenAI returned incomplete embeddings.")
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError("Cannot embed empty text.")
        return self.embed_documents([text])[0]

    @staticmethod
    def _call[T](request: Callable[[], T]) -> T:
        try:
            return request()
        except (OpenAIError, ValueError) as error:
            translated = _translate(error)
            logger.warning("Embedding call failed: %s (%s)", translated, type(error).__name__)
            raise translated from error


def create_embeddings(settings: Settings) -> SafeEmbeddings:
    """Create the configured embeddings client. Raises ConfigurationError without a key."""
    return SafeEmbeddings(
        OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.require_api_key(),
            timeout=settings.openai_timeout_seconds,
            max_retries=settings.openai_max_retries,
            # The length check downloads a tokenizer file. Chunks are far below
            # the model's limit, so it is not needed.
            check_embedding_ctx_length=False,
        )
    )


def _translate(error: Exception) -> LLMError:
    """Map an error to one of ours. Messages never include the API key."""
    if isinstance(error, RateLimitError):
        if error.code == "insufficient_quota":
            return LLMConfigurationError("The OpenAI account has no credit left.")
        return LLMUnavailableError("OpenAI's rate limit was reached.")
    if isinstance(error, APITimeoutError):
        return LLMUnavailableError("OpenAI did not respond in time.")
    if isinstance(error, (APIConnectionError, InternalServerError)):
        return LLMUnavailableError("OpenAI could not be reached or had a server error.")
    if isinstance(error, OpenAIError):
        return LLMConfigurationError(
            "OpenAI rejected the embedding request. Check the API key and "
            "OPENAI_EMBEDDING_MODEL, or run: python -m scripts.check_openai"
        )
    return LLMOutputError("OpenAI returned no usable embeddings.")
