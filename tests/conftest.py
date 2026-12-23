import pytest

from app.config import Settings, get_settings
from app.database import Database
from app.sample_data import load_orders, load_prior_actions
from tests.fake_openai import FakeOpenAI


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch):
    """Keep tests independent of the developer's .env file and shell."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def database(tmp_path):
    """A freshly seeded database in a temporary folder."""
    db = Database(tmp_path / "test.db")
    db.reset(load_orders(), load_prior_actions())
    return db


@pytest.fixture
def fake_openai(monkeypatch):
    """Send all OpenAI traffic to a local fake. No real request can be made."""
    server = FakeOpenAI()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("OPENAI_BASE_URL", server.url)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_MAX_RETRIES", "0")
    yield server
    server.close()
