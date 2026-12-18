from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from local_llm_studio.config import load_settings
from local_llm_studio.llm_servers import (
    get_llm_servers_status,
    parse_llamacpp_models,
    parse_ollama_ps,
    unload_llm_server,
)


def test_parsers():
    llama = parse_llamacpp_models(
        {
            "data": [
                {"id": "qwen-32b", "status": {"value": "loaded"}},
                {"id": "embed-small", "status": {"value": "sleeping"}},
            ]
        }
    )
    assert llama["loaded"] == ["qwen-32b"]
    assert llama["sleeping"] == ["embed-small"]
    assert llama["any_loaded"] is True
    assert llama["can_unload"] is True
    assert llama["summary"] == "1 loaded"

    ollama = parse_ollama_ps(
        {
            "models": [
                {"name": "nomic-embed-text:latest", "size_vram": 1073741824},
            ]
        }
    )
    assert ollama["loaded"] == ["nomic-embed-text:latest"]
    assert ollama["models"][0]["vram_gb"] == 1.0
    assert ollama["summary"] == "1 loaded"


def test_mock_llamacpp_and_ollama_status_and_unload():
    state = {
        "llama_loaded": True,
        "ollama_loaded": True,
        "llama_unloaded_models": [],
        "ollama_unloaded_models": [],
    }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def _send_json(self, obj):
            body = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/models":
                st = "loaded" if state["llama_loaded"] else "unloaded"
                self._send_json({"data": [{"id": "test-llm", "status": {"value": st}}]})
            elif self.path == "/api/ps":
                models = (
                    [{"name": "test-ollama:latest", "size_vram": 536870912}]
                    if state["ollama_loaded"]
                    else []
                )
                self._send_json({"models": models})
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length else "{}"
            payload = json.loads(raw)
            if self.path == "/models/unload":
                state["llama_unloaded_models"].append(payload.get("model"))
                state["llama_loaded"] = False
                self._send_json({"ok": True})
            elif self.path == "/api/generate":
                assert payload.get("keep_alive") == 0
                state["ollama_unloaded_models"].append(payload.get("model"))
                state["ollama_loaded"] = False
                self._send_json({"done": True})
            else:
                self.send_response(404)
                self.end_headers()

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{port}"
        cfg = load_settings(
            {
                "LLS_LLAMACPP_ROUTER_URLS": base_url,
                "LLS_OLLAMA_URL": base_url,
            }
        )
        statuses = get_llm_servers_status(cfg)
        assert len(statuses) == 2
        by_id = {s["id"]: s for s in statuses}
        assert by_id["llamacpp"]["reachable"] is True
        assert by_id["llamacpp"]["summary"] == "1 loaded"
        assert by_id["ollama"]["reachable"] is True
        assert by_id["ollama"]["summary"] == "1 loaded"

        res_l = unload_llm_server("llamacpp", cfg=cfg)
        assert res_l["ok"] is True
        assert state["llama_unloaded_models"] == ["test-llm"]

        res_o = unload_llm_server("ollama", cfg=cfg)
        assert res_o["ok"] is True
        assert state["ollama_unloaded_models"] == ["test-ollama:latest"]

        statuses_after = {s["id"]: s for s in get_llm_servers_status(cfg)}
        assert statuses_after["llamacpp"]["summary"] == "idle"
        assert statuses_after["ollama"]["summary"] == "idle"
    finally:
        srv.shutdown()
        srv.server_close()


def test_unconfigured_returns_empty_list():
    cfg = load_settings({})
    assert get_llm_servers_status(cfg) == []
