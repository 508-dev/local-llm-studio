from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from local_llm_studio.config import load_settings
from local_llm_studio.server import create_app


def test_auth_disabled_by_default(tmp_path: Path):
    cfg = load_settings({"LLS_DATA_DIR": str(tmp_path / "data")})
    app = create_app(cfg)
    with TestClient(app) as client:
        res = client.get("/api/status")
        assert res.status_code == 200
        assert res.json()["auth_enabled"] is False


def test_auth_token_bearer_and_cookie_login(tmp_path: Path):
    cfg = load_settings({"LLS_DATA_DIR": str(tmp_path / "data"), "LLS_AUTH_TOKEN": "s3cr3t-token"})
    app = create_app(cfg)
    with TestClient(app, follow_redirects=False) as client:
        # API rejects unauthenticated requests with 401
        r_api = client.get("/api/status")
        assert r_api.status_code == 401

        # HTML redirects to /login
        r_home = client.get("/")
        assert r_home.status_code == 303
        assert r_home.headers["location"] == "/login"

        # Login page is accessible
        r_login_page = client.get("/login")
        assert r_login_page.status_code == 200
        assert "Local LLM Studio" in r_login_page.text

        # Wrong token fails
        r_bad = client.post("/auth/login", data={"token": "wrong"})
        assert r_bad.status_code == 401

        # Bearer token succeeds
        r_bearer = client.get("/api/status", headers={"Authorization": "Bearer s3cr3t-token"})
        assert r_bearer.status_code == 200
        assert r_bearer.json()["auth_enabled"] is True

        # Cookie login succeeds and grants API access
        r_ok = client.post("/auth/login", data={"token": "s3cr3t-token"})
        assert r_ok.status_code == 303
        assert "lls_session" in r_ok.cookies

        r_cookie = client.get("/api/status")
        assert r_cookie.status_code == 200

        # Logout clears cookie
        r_out = client.post("/auth/logout")
        assert r_out.status_code == 200
        assert client.get("/api/status").status_code == 401
