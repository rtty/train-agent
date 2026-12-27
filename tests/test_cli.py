import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from openai_model import OpenAIModel
from train_agent.cli import main


def test_scenarios_by_number(capsys):
    main(["1", "S03"])
    out = capsys.readouterr().out
    assert "S01" in out and "S03" in out and '"destination_id": "P07"' in out
    assert "S01 · ход 1/1" in out
    assert out.index("S03 · ход 1/2") < out.index("S03 · ход 2/2")
    assert out.count("expected:") == out.count("actual:") == 3
    assert "actual:   question: slot destination, options P07 и P08" in out
    assert "actual:   search: P01 -> P07" in out


def test_openai_requires_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        main(["из Москвы в Казань"])


@pytest.fixture
def server():
    """Check the URL, credentials, and request body against a local HTTP server."""
    seen = []

    class Handler(BaseHTTPRequestHandler):
        status = 200

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, self.headers["Authorization"], body))
            message = {"role": "assistant", "content": "ответ"}
            data = json.dumps(
                {
                    "id": "1",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "m",
                    "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                }
            )
            self.send_response(self.status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(data.encode())

        def log_message(self, format, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}/v1", seen, Handler
    http.shutdown()


def test_openai_model_sends_key_to_url(server, monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    url, seen, _ = server
    assert OpenAIModel("secret", "m", url).complete("текст") == "ответ"
    path, auth, body = seen[0]
    assert (path, auth) == ("/v1/chat/completions", "Bearer secret")
    assert body["messages"] == [{"role": "user", "content": "текст"}]


def test_no_hidden_retries(server, monkeypatch, capsys):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    url, seen, handler = server
    handler.status = 500
    main(["Купи Орлову билет", "--api-key", "k", "--model", "m", "--url", url])
    captured = capsys.readouterr()
    assert len(seen) == 2 and "ошибка модели" in captured.err
    assert all("Орлов" not in body["messages"][0]["content"] for _, _, body in seen)
