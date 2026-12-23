import pytest
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from app.config import ConfigurationError, Settings
from app.llm import (
    LLMConfigurationError,
    LLMOutputError,
    LLMUnavailableError,
    create_chat_model,
    generate_structured,
)
from tests.fake_openai import error_reply, failed_reply, refusal_reply, text_reply


class Colour(BaseModel):
    name: str


def ask(**settings):
    model = create_chat_model("triage", Settings(**settings))
    return generate_structured(model, Colour, [HumanMessage("Which colour?")])


def test_returns_a_validated_object(fake_openai):
    fake_openai.reply = text_reply({"name": "blue"})
    assert ask() == Colour(name="blue")


def test_request_uses_the_configured_settings(fake_openai):
    fake_openai.reply = text_reply({"name": "blue"})
    ask(triage_model="model-x", triage_reasoning_effort="low")
    request = fake_openai.requests[0]
    assert request["model"] == "model-x"
    assert request["reasoning"] == {"effort": "low"}
    assert request["store"] is False
    assert request["text"]["format"]["type"] == "json_schema"
    assert request["text"]["format"]["strict"] is True


def test_reasoning_can_be_left_out(fake_openai):
    fake_openai.reply = text_reply({"name": "blue"})
    ask(triage_reasoning_effort="omit")
    assert "reasoning" not in fake_openai.requests[0]


@pytest.mark.parametrize(
    "reply, expected",
    [
        (error_reply(401, "Incorrect API key provided: test-key"), LLMConfigurationError),
        (error_reply(403), LLMConfigurationError),
        (error_reply(404, code="model_not_found"), LLMConfigurationError),
        (error_reply(400, "Unsupported value: reasoning.effort"), LLMConfigurationError),
        (error_reply(400, "too long", "context_length_exceeded"), LLMConfigurationError),
        (error_reply(429, code="insufficient_quota"), LLMConfigurationError),
        (error_reply(429, code="rate_limit_exceeded"), LLMUnavailableError),
        (error_reply(500), LLMUnavailableError),
        (error_reply(503), LLMUnavailableError),
        (failed_reply(), LLMUnavailableError),
        (refusal_reply(), LLMOutputError),
        (text_reply("not json"), LLMOutputError),
        (text_reply(""), LLMOutputError),
        (text_reply({"wrong": "field"}), LLMOutputError),
        (text_reply('{"name": "bl', status="incomplete"), LLMOutputError),
    ],
)
def test_failures_become_one_of_three_errors(fake_openai, reply, expected):
    fake_openai.reply = reply
    with pytest.raises(expected) as caught:
        ask()
    assert type(caught.value) is expected
    assert "test-key" not in str(caught.value)


def test_timeout(fake_openai):
    fake_openai.delay = 1
    with pytest.raises(LLMUnavailableError, match="did not respond in time"):
        ask(openai_timeout_seconds=0.2)


def test_connection_failure(fake_openai, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:1/v1")
    with pytest.raises(LLMUnavailableError):
        ask()


def test_temporary_failure_is_retried(fake_openai):
    replies = [error_reply(500), text_reply({"name": "blue"})]
    fake_openai.reply = lambda _: replies.pop(0)
    assert ask(openai_max_retries=1).name == "blue"
    assert len(fake_openai.requests) == 2


def test_configuration_errors_are_not_retried(fake_openai):
    fake_openai.reply = error_reply(401)
    with pytest.raises(LLMConfigurationError):
        ask(openai_max_retries=2)
    assert len(fake_openai.requests) == 1


def test_missing_key_is_reported_before_any_request(fake_openai, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ConfigurationError):
        create_chat_model("triage", Settings())
    assert fake_openai.requests == []


def test_programming_errors_are_not_hidden(fake_openai):
    def broken(*args):
        raise ZeroDivisionError

    class BrokenModel:
        def with_structured_output(self, *args, **kwargs):
            return type("Runnable", (), {"invoke": broken})()

    with pytest.raises(ZeroDivisionError):
        generate_structured(BrokenModel(), Colour, [])
