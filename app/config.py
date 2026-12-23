"""Application settings, read from environment variables or a local .env file."""

from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

Component = Literal["triage", "answer", "agent"]
ReasoningEffort = Literal["none", "low", "medium", "high", "xhigh", "max", "omit"]


class ConfigurationError(RuntimeError):
    """A required setting is missing or unusable."""


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # "TRIAGE_MODEL=" means "not set"
        extra="ignore",
    )

    # Optional here so that data setup and offline tests run without a key.
    # Code that calls OpenAI uses require_api_key().
    openai_api_key: SecretStr | None = None

    openai_chat_model: str = "gpt-6-luna"
    triage_model: str | None = None
    answer_model: str | None = None
    agent_model: str | None = None

    triage_reasoning_effort: ReasoningEffort = "none"
    answer_reasoning_effort: ReasoningEffort = "none"
    agent_reasoning_effort: ReasoningEffort = "low"

    openai_embedding_model: str = "text-embedding-3-small"
    openai_timeout_seconds: float = Field(default=60, gt=0)
    openai_max_retries: int = Field(default=2, ge=0, le=10)

    demo_date: date | Literal["live"] = date(2026, 12, 23)

    database_path: Path = Path("storage/shopsense.db")
    chroma_path: Path = Path("storage/chroma")

    @field_validator("database_path", "chroma_path")
    @classmethod
    def resolve_from_project_root(cls, value: Path) -> Path:
        """Make paths independent of the folder the command is run from."""
        return value if value.is_absolute() else PROJECT_ROOT / value

    @property
    def today(self) -> date:
        """The date that all business rules must use."""
        return date.today() if self.demo_date == "live" else self.demo_date

    def model_for(self, component: Component) -> str:
        """Return the component's own model, or the shared default."""
        return getattr(self, f"{component}_model") or self.openai_chat_model

    def reasoning_effort_for(self, component: Component) -> str | None:
        """Return the reasoning effort, or None if it must not be sent."""
        effort = getattr(self, f"{component}_reasoning_effort")
        return None if effort == "omit" else effort

    def require_api_key(self) -> str:
        key = self.openai_api_key.get_secret_value().strip() if self.openai_api_key else ""
        if not key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        return key


@lru_cache
def get_settings() -> Settings:
    return Settings()
