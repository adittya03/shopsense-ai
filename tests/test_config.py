from datetime import date

import pytest
from pydantic import ValidationError

from app.config import PROJECT_ROOT, ConfigurationError, Settings


def test_every_component_uses_the_shared_model_by_default(monkeypatch):
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "model-a")
    settings = Settings()
    assert {settings.model_for(c) for c in ("triage", "answer", "agent")} == {"model-a"}


def test_one_component_can_use_a_different_model(monkeypatch):
    monkeypatch.setenv("OPENAI_CHAT_MODEL", "model-a")
    monkeypatch.setenv("AGENT_MODEL", "model-b")
    settings = Settings()
    assert settings.model_for("agent") == "model-b"
    assert settings.model_for("triage") == "model-a"


def test_blank_override_falls_back_to_the_shared_model(monkeypatch):
    monkeypatch.setenv("AGENT_MODEL", "")
    settings = Settings()
    assert settings.model_for("agent") == settings.openai_chat_model


def test_reasoning_effort_can_be_omitted(monkeypatch):
    monkeypatch.setenv("AGENT_REASONING_EFFORT", "omit")
    assert Settings().reasoning_effort_for("agent") is None


def test_invalid_reasoning_effort_is_rejected(monkeypatch):
    monkeypatch.setenv("AGENT_REASONING_EFFORT", "extreme")
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_api_key_gives_a_clear_error(monkeypatch, value):
    if value is not None:
        monkeypatch.setenv("OPENAI_API_KEY", value)
    with pytest.raises(ConfigurationError, match="OPENAI_API_KEY is not set"):
        Settings().require_api_key()


def test_api_key_is_hidden_when_settings_are_printed(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-secret-value")
    settings = Settings()
    assert "test-secret-value" not in f"{settings!r} {settings} {settings.model_dump_json()}"
    assert settings.require_api_key() == "test-secret-value"


def test_demo_date_is_fixed_unless_set_to_live(monkeypatch):
    assert Settings().today == date(2026, 12, 23)
    monkeypatch.setenv("DEMO_DATE", "live")
    assert Settings().today == date.today()


def test_relative_storage_paths_start_at_the_project_root():
    assert Settings().database_path == PROJECT_ROOT / "storage" / "shopsense.db"


def test_env_example_matches_settings():
    lines = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8").splitlines()
    pairs = dict(line.split("=", 1) for line in lines if line and not line.startswith("#"))
    assert set(pairs) == {name.upper() for name in Settings.model_fields}
    assert pairs["OPENAI_API_KEY"] == ""

    # The documented values must be the same as the defaults in code.
    from_example = Settings(_env_file=PROJECT_ROOT / ".env.example")
    assert from_example == Settings()
