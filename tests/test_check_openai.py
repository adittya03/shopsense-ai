"""Run the account check against a local fake of the OpenAI API."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from openai import OpenAI

from app.config import Settings
from scripts import check_openai


class FakeOpenAI(BaseHTTPRequestHandler):
    requests: list[tuple[str, dict]] = []
    missing_model: str | None = None

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append((self.path, body))
        if body["model"] == self.missing_model:
            return self._send(404, {"error": {"message": "model not found", "code": "model_not_found"}})
        if self.path.endswith("/embeddings"):
            return self._send(200, {
                "object": "list", "model": body["model"],
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            })
        arguments = '{"order_id": "SS-1042"}'
        if body.get("tools"):
            output = {"type": "function_call", "id": "fc_1", "call_id": "c1", "status": "completed",
                      "name": "lookup_order", "arguments": arguments}
        else:
            output = {"type": "message", "id": "m1", "role": "assistant", "status": "completed",
                      "content": [{"type": "output_text", "text": arguments, "annotations": []}]}
        self._send(200, {
            "id": "r1", "object": "response", "created_at": 0, "status": "completed",
            "model": body["model"], "output": [output], "tools": [], "tool_choice": "auto",
            "parallel_tool_calls": True,
        })

    def _send(self, status, payload):
        data = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    FakeOpenAI.requests = []
    FakeOpenAI.missing_model = None
    server = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield OpenAI(api_key="test", base_url=f"http://127.0.0.1:{server.server_port}/v1", max_retries=0)
    server.shutdown()
    server.server_close()


def test_all_checks_pass_and_use_the_configured_settings(client, capsys):
    assert check_openai.run_checks(client, Settings())
    assert capsys.readouterr().out.count("PASS") == 5  # two effort levels x two checks, + embeddings

    chat = [body for path, body in FakeOpenAI.requests if path.endswith("/responses")]
    assert {body["model"] for body in chat} == {"gpt-6-luna"}
    assert {body["reasoning"]["effort"] for body in chat} == {"none", "low"}


def test_omitted_reasoning_effort_is_not_sent(client):
    settings = Settings(
        triage_reasoning_effort="omit", answer_reasoning_effort="omit", agent_reasoning_effort="omit"
    )
    assert check_openai.run_checks(client, settings)
    assert all("reasoning" not in body for _, body in FakeOpenAI.requests)


def test_unavailable_model_is_reported_without_stopping_other_checks(client, capsys):
    FakeOpenAI.missing_model = "not-a-model"
    assert not check_openai.run_checks(client, Settings(agent_model="not-a-model"))
    output = capsys.readouterr().out
    assert "FAIL  not-a-model" in output
    assert "PASS  text-embedding-3-small" in output


def test_missing_key_exits_without_a_traceback(capsys):
    assert check_openai.main() == 2
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().out
