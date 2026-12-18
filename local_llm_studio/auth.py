from __future__ import annotations

import hashlib
import hmac

from fastapi import Request

SESSION_COOKIE_NAME = "lls_session"


def _cookie_value(token: str) -> str:
    return hmac.new(token.encode("utf-8"), b"local-llm-studio-session-v1", hashlib.sha256).hexdigest()


def verify_token(candidate: str | None, expected_token: str) -> bool:
    if not candidate:
        return False
    return hmac.compare_digest(candidate, expected_token)


def is_request_authenticated(request: Request, expected_token: str | None) -> bool:
    if not expected_token:
        return True
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        bearer = auth_header[7:].strip()
        if verify_token(bearer, expected_token):
            return True
    cookie = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie and hmac.compare_digest(cookie, _cookie_value(expected_token)):
        return True
    return False


def make_session_cookie_value(expected_token: str) -> str:
    return _cookie_value(expected_token)


def render_login_html(error: str = "") -> str:
    err_html = f'<p class="err" role="alert">{error}</p>' if error else ""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>Sign in — Local LLM Studio</title>
  <style>
    :root {{ color-scheme: light dark; font-family: system-ui, -apple-system, sans-serif; }}
    body {{ margin: 0; min-height: 100dvh; display: grid; place-items: center; padding: 1rem; }}
    .card {{ width: min(92vw, 360px); border: 1px solid color-mix(in srgb, currentColor 20%, transparent); border-radius: 12px; padding: 1.5rem; display: flex; flex-direction: column; gap: 0.9rem; }}
    h1 {{ margin: 0; font-size: 1.2rem; }}
    p {{ margin: 0; font-size: 0.9rem; opacity: 0.8; }}
    input {{ width: 100%; box-sizing: border-box; font: inherit; padding: 0.6rem 0.7rem; border-radius: 8px; border: 1px solid color-mix(in srgb, currentColor 25%, transparent); }}
    button {{ font: inherit; font-weight: 600; padding: 0.65rem 1rem; border-radius: 8px; border: 0; background: #2563eb; color: #fff; cursor: pointer; }}
    .err {{ color: #dc2626; opacity: 1; font-weight: 500; }}
  </style>
</head>
<body>
  <form class="card" method="post" action="/auth/login">
    <h1>Local LLM Studio</h1>
    <p>Enter the access token configured via <code>LLS_AUTH_TOKEN</code>.</p>
    {err_html}
    <input type="password" name="token" placeholder="Access token" required autofocus>
    <button type="submit">Sign in</button>
  </form>
</body>
</html>
"""
