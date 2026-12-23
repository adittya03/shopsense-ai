"""A local stand-in for OpenAI's Responses API.

Tests set what it should reply. The real OpenAI and LangChain code still runs,
so request formats and error handling are tested without a key or any cost.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def text_reply(content, *, status="completed", block=None):
    """A successful response containing text, or JSON if given a dict."""
    text = content if isinstance(content, str) else json.dumps(content)
    block = block or {"type": "output_text", "text": text, "annotations": []}
    body = {
        "id": "resp_1", "object": "response", "created_at": 0, "status": status,
        "model": "fake-model", "tools": [], "tool_choice": "auto", "parallel_tool_calls": True,
        "output": [{"type": "message", "id": "msg_1", "role": "assistant",
                    "status": status, "content": [block]}],
        "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120,
                  "input_tokens_details": {"cached_tokens": 0},
                  "output_tokens_details": {"reasoning_tokens": 0}},
    }
    if status == "incomplete":
        body["incomplete_details"] = {"reason": "max_output_tokens"}
    return 200, body


def refusal_reply():
    return text_reply("", block={"type": "refusal", "refusal": "I can't help with that."})


def failed_reply():
    """HTTP 200, but the response itself is marked as failed."""
    status, body = text_reply("", status="failed")
    return status, {**body, "output": [], "error": {"code": "server_error", "message": "failed"}}


def error_reply(status, message="error", code=None):
    return status, {"error": {"message": message, "type": "error", "code": code, "param": None}}


class FakeOpenAI:
    """Replies with `reply`, or with the result of `reply(request_body)`."""

    def __init__(self):
        self.reply = text_reply("{}")
        self.delay = 0.0
        self.requests: list[dict] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                time.sleep(fake.delay)
                status, payload = fake.reply(body) if callable(fake.reply) else fake.reply
                data = json.dumps(payload).encode()
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except ConnectionError:
                    pass  # the client gave up, as in the timeout test

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._server.server_port}/v1"
        threading.Thread(target=self._server.serve_forever, args=(0.01,), daemon=True).start()

    def close(self):
        self._server.shutdown()
        self._server.server_close()
