from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import Settings, settings


@dataclass(frozen=True)
class ConfiguredServer:
    id: str
    kind: str  # "llamacpp" | "ollama"
    label: str
    url: str


def configured_llm_servers(cfg: Settings | None = None) -> list[ConfiguredServer]:
    active_cfg = cfg or settings
    servers: list[ConfiguredServer] = []
    urls = active_cfg.llamacpp_router_urls
    for idx, url in enumerate(urls):
        parsed = urllib.parse.urlparse(url)
        hostport = parsed.netloc or url
        label = "llama.cpp" if len(urls) == 1 else f"llama.cpp ({hostport})"
        sid = "llamacpp" if len(urls) == 1 else f"llamacpp-{idx}"
        servers.append(ConfiguredServer(id=sid, kind="llamacpp", label=label, url=url))

    if active_cfg.ollama_url:
        servers.append(
            ConfiguredServer(
                id="ollama",
                kind="ollama",
                label="Ollama",
                url=active_cfg.ollama_url,
            )
        )
    return servers


def _http_json(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    timeout: float = 2.5,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else {}


def parse_llamacpp_models(payload: dict[str, Any]) -> dict[str, Any]:
    models: list[dict[str, str]] = []
    for item in payload.get("data", []):
        status_field = item.get("status")
        if isinstance(status_field, dict):
            state = str(status_field.get("value", "unknown"))
        elif isinstance(status_field, str):
            state = status_field
        else:
            state = "unknown"
        models.append({"id": str(item.get("id", "")), "status": state})
    loaded = [m["id"] for m in models if m["status"] == "loaded"]
    sleeping = [m["id"] for m in models if m["status"] == "sleeping"]
    if loaded:
        summary = f"{len(loaded)} loaded"
    elif sleeping:
        summary = f"{len(sleeping)} sleeping"
    else:
        summary = "idle"
    return {
        "models": models,
        "loaded": loaded,
        "sleeping": sleeping,
        "any_loaded": len(loaded) > 0,
        "can_unload": len(loaded) > 0 or len(sleeping) > 0,
        "summary": summary,
    }


def parse_ollama_ps(payload: dict[str, Any]) -> dict[str, Any]:
    models: list[dict[str, Any]] = []
    loaded: list[str] = []
    for item in payload.get("models", []):
        name = str(item.get("name") or item.get("model") or "")
        if not name:
            continue
        size_vram = int(item.get("size_vram") or 0)
        models.append(
            {
                "id": name,
                "status": "loaded",
                "vram_gb": round(size_vram / (1024**3), 2),
            }
        )
        loaded.append(name)
    summary = f"{len(loaded)} loaded" if loaded else "idle"
    return {
        "models": models,
        "loaded": loaded,
        "sleeping": [],
        "any_loaded": len(loaded) > 0,
        "can_unload": len(loaded) > 0,
        "summary": summary,
    }


def get_llm_servers_status(cfg: Settings | None = None) -> list[dict[str, Any]]:
    """Query status of every configured external LLM server. Never mutates anything."""
    results: list[dict[str, Any]] = []
    for srv in configured_llm_servers(cfg):
        base: dict[str, Any] = {
            "id": srv.id,
            "kind": srv.kind,
            "label": srv.label,
            "reachable": False,
            "models": [],
            "loaded": [],
            "sleeping": [],
            "any_loaded": False,
            "can_unload": False,
            "summary": "offline",
            "error": None,
        }
        try:
            if srv.kind == "llamacpp":
                payload = _http_json(f"{srv.url}/models", method="GET", timeout=2.0)
                base.update(parse_llamacpp_models(payload))
                base["reachable"] = True
            elif srv.kind == "ollama":
                payload = _http_json(f"{srv.url}/api/ps", method="GET", timeout=2.0)
                base.update(parse_ollama_ps(payload))
                base["reachable"] = True
        except Exception as exc:
            base["error"] = str(exc)
        results.append(base)
    return results


def unload_llm_server(
    server_id: str,
    model_id: str | None = None,
    cfg: Settings | None = None,
) -> dict[str, Any]:
    """Explicitly unload models on a configured llama.cpp router or Ollama instance.

    Must ONLY be invoked by an explicit user action (button click / API call).
    """
    servers = {s.id: s for s in configured_llm_servers(cfg)}
    srv = servers.get(server_id)
    if srv is None:
        return {"ok": False, "error": f"Unknown or unconfigured LLM server: {server_id}"}

    unloaded: list[str] = []
    errors: list[str] = []

    if srv.kind == "llamacpp":
        try:
            parsed = parse_llamacpp_models(_http_json(f"{srv.url}/models", timeout=3.0))
        except Exception as exc:
            return {"ok": False, "error": f"{srv.label} unreachable: {exc}"}

        targets = [model_id] if model_id else list(parsed["loaded"] or parsed["sleeping"])
        if not targets:
            return {"ok": True, "server_id": srv.id, "unloaded": [], "message": "No models to unload."}

        for mid in targets:
            try:
                _http_json(f"{srv.url}/models/unload", method="POST", body={"model": mid}, timeout=15.0)
                unloaded.append(mid)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                errors.append(f"{mid}: HTTP {exc.code} {detail}")
            except Exception as exc:
                errors.append(f"{mid}: {exc}")

    elif srv.kind == "ollama":
        try:
            parsed = parse_ollama_ps(_http_json(f"{srv.url}/api/ps", timeout=3.0))
        except Exception as exc:
            return {"ok": False, "error": f"{srv.label} unreachable: {exc}"}

        targets = [model_id] if model_id else list(parsed["loaded"])
        if not targets:
            return {"ok": True, "server_id": srv.id, "unloaded": [], "message": "No models to unload."}

        for mid in targets:
            try:
                _http_json(
                    f"{srv.url}/api/generate",
                    method="POST",
                    body={"model": mid, "keep_alive": 0},
                    timeout=30.0,
                )
                unloaded.append(mid)
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                errors.append(f"{mid}: HTTP {exc.code} {detail}")
            except Exception as exc:
                errors.append(f"{mid}: {exc}")

    return {
        "ok": len(errors) == 0,
        "server_id": srv.id,
        "label": srv.label,
        "unloaded": unloaded,
        "errors": errors,
        "llm_servers": get_llm_servers_status(cfg),
    }
