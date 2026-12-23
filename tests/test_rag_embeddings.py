import logging

import pytest

from app.config import ConfigurationError, Settings
from app.llm import LLMConfigurationError, LLMOutputError, LLMUnavailableError
from app.rag.embeddings import create_embeddings
from tests.fake_openai import error_reply


def vectors_reply(*vectors):
    data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]
    return 200, {"object": "list", "model": "fake", "data": data,
                 "usage": {"prompt_tokens": 1, "total_tokens": 1}}


def embed(texts=("a", "b"), **settings):
    return create_embeddings(Settings(**settings)).embed_documents(list(texts))


def test_vectors_are_returned_in_order_from_one_request(fake_openai):
    fake_openai.reply = vectors_reply([1.0, 0.0], [0.0, 1.0])
    assert embed(openai_embedding_model="model-e") == [[1.0, 0.0], [0.0, 1.0]]
    assert len(fake_openai.requests) == 1
    assert fake_openai.requests[0]["model"] == "model-e"
    assert fake_openai.requests[0]["input"] == ["a", "b"]


def test_query_embedding(fake_openai):
    fake_openai.reply = vectors_reply([1.0, 0.0])
    assert create_embeddings(Settings()).embed_query("late order") == [1.0, 0.0]


def test_empty_input_makes_no_request(fake_openai):
    embeddings = create_embeddings(Settings())
    assert embeddings.embed_documents([]) == []
    with pytest.raises(ValueError, match="empty text"):
        embeddings.embed_query("  ")
    assert fake_openai.requests == []


@pytest.mark.parametrize(
    "reply, expected",
    [
        (error_reply(401, "Incorrect API key provided: test-key"), LLMConfigurationError),
        (error_reply(404, code="model_not_found"), LLMConfigurationError),
        (error_reply(400), LLMConfigurationError),
        (error_reply(429, code="insufficient_quota"), LLMConfigurationError),
        (error_reply(429, code="rate_limit_exceeded"), LLMUnavailableError),
        (error_reply(500), LLMUnavailableError),
        (vectors_reply(), LLMOutputError),
        (vectors_reply([1.0, 0.0]), LLMOutputError),  # one vector for two texts
        (vectors_reply([1.0, 0.0], [1.0]), LLMOutputError),  # different lengths
        (vectors_reply([], []), LLMOutputError),
    ],
)
def test_failures_are_mapped_and_never_show_the_key(fake_openai, caplog, reply, expected):
    fake_openai.reply = reply
    with caplog.at_level(logging.DEBUG, logger="app"), pytest.raises(expected) as caught:
        embed()
    assert type(caught.value) is expected
    assert "test-key" not in str(caught.value) + caplog.text


def test_timeout_and_connection_failure(fake_openai, monkeypatch):
    fake_openai.delay = 1
    with pytest.raises(LLMUnavailableError, match="did not respond in time"):
        embed(openai_timeout_seconds=0.2)
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/v1")
    with pytest.raises(LLMUnavailableError, match="could not be reached"):
        embed()


def test_temporary_failure_is_retried(fake_openai):
    replies = [error_reply(500), vectors_reply([1.0], [2.0])]
    fake_openai.reply = lambda _: replies.pop(0)
    assert embed(openai_max_retries=1) == [[1.0], [2.0]]


def test_missing_key_is_reported_before_any_request(fake_openai, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ConfigurationError):
        create_embeddings(Settings())
    assert fake_openai.requests == []
