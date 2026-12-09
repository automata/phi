"""Interactive OAuth login flows for Phi providers."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import secrets
import threading
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from . import llm

OPENAI_CODEX_AUTHORIZE_URL = "https://auth.openai.com/oauth/authorize"
OPENAI_CODEX_REDIRECT_URI = "http://localhost:1455/auth/callback"
OPENAI_CODEX_SCOPE = "openid profile email offline_access"
OPENAI_CODEX_CALLBACK_PORT = 1455

ProgressCallback = Callable[[str], None]


class OAuthError(RuntimeError):
    """Raised when an interactive OAuth flow cannot complete."""


@dataclass(frozen=True, slots=True)
class AuthorizationFlow:
    """PKCE state needed to complete an OAuth authorization."""

    verifier: str
    state: str
    url: str


@dataclass(frozen=True, slots=True)
class OAuthCredential:
    """Refreshable OpenAI Codex OAuth credentials."""

    access: str
    refresh: str
    expires: int
    account_id: str

    def as_auth(self) -> dict[str, Any]:
        """Return Phi's persisted credential representation."""
        return {
            "access": self.access,
            "refresh": self.refresh,
            "expires": self.expires,
            "accountId": self.account_id,
        }


class _LocalOAuthServer:
    def __init__(
        self,
        server: ThreadingHTTPServer,
        thread: threading.Thread,
        future: asyncio.Future[str | None],
    ) -> None:
        self.server = server
        self.thread = thread
        self.future = future

    async def wait(self, timeout: float) -> str | None:
        """Wait for a browser callback."""
        return await asyncio.wait_for(self.future, timeout=timeout)

    def close(self) -> None:
        """Stop the callback server."""
        if not self.future.done():
            self.future.set_result(None)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=1)


def create_openai_codex_authorization_flow(*, originator: str = "phi") -> AuthorizationFlow:
    """Create a PKCE-protected OpenAI Codex authorization URL."""
    verifier = secrets.token_urlsafe(64)
    challenge = _base64url(hashlib.sha256(verifier.encode("ascii")).digest())
    state = secrets.token_hex(16)
    params = {
        "response_type": "code",
        "client_id": llm.OPENAI_CODEX_CLIENT_ID,
        "redirect_uri": OPENAI_CODEX_REDIRECT_URI,
        "scope": OPENAI_CODEX_SCOPE,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": state,
        "id_token_add_organizations": "true",
        "codex_cli_simplified_flow": "true",
        "originator": originator,
    }
    return AuthorizationFlow(
        verifier=verifier,
        state=state,
        url=f"{OPENAI_CODEX_AUTHORIZE_URL}?{urlencode(params)}",
    )


async def login_provider(provider: str) -> OAuthCredential:
    """Authenticate a supported OAuth provider and return its credentials."""
    normalized = provider.lower().replace("_", "-")
    if normalized in {"codex", "chatgpt", "openai-codex"}:
        return await login_openai_codex()
    raise OAuthError(f"OAuth login is not supported for provider: {provider}")


async def login_openai_codex(
    *,
    open_browser: bool = True,
    progress: ProgressCallback | None = None,
) -> OAuthCredential:
    """Authenticate to OpenAI Codex through the browser and local callback."""
    flow = create_openai_codex_authorization_flow()
    server = _start_local_oauth_server(flow.state)
    _report(progress, "Opening OpenAI login in your browser...")
    print(flow.url)
    if open_browser:
        webbrowser.open(flow.url)

    try:
        code: str | None = None
        if server is not None:
            _report(progress, "Waiting for the OpenAI callback...")
            try:
                code = await server.wait(timeout=600)
            except TimeoutError:
                _report(progress, "Browser login timed out.")

        if not code:
            raw = await asyncio.to_thread(
                input,
                "Paste the authorization code or redirect URL (or press Ctrl-C): ",
            )
            code, callback_state = _parse_authorization_input(raw)
            if callback_state is not None and callback_state != flow.state:
                raise OAuthError("OAuth state mismatch")
        if not code:
            raise OAuthError("Missing authorization code")

        _report(progress, "Exchanging authorization code...")
        return await _exchange_openai_codex_code(code, flow.verifier)
    finally:
        if server is not None:
            server.close()


async def _exchange_openai_codex_code(code: str, verifier: str) -> OAuthCredential:
    data = {
        "grant_type": "authorization_code",
        "client_id": llm.OPENAI_CODEX_CLIENT_ID,
        "code": code,
        "code_verifier": verifier,
        "redirect_uri": OPENAI_CODEX_REDIRECT_URI,
    }
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            llm.OPENAI_CODEX_TOKEN_URL,
            data=data,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
        )
    if response.status_code >= 400:
        raise OAuthError(f"OpenAI Codex authorization failed ({response.status_code})")
    try:
        raw = response.json()
    except ValueError as exc:
        raise OAuthError("OpenAI Codex returned an invalid token response") from exc
    if not isinstance(raw, dict):
        raise OAuthError("OpenAI Codex token response must be a JSON object")

    access = _required_string(raw, "access_token")
    refresh = _required_string(raw, "refresh_token")
    expires_in = raw.get("expires_in")
    if not isinstance(expires_in, (int, float)) or isinstance(expires_in, bool):
        raise OAuthError("OpenAI Codex token response has no valid expiry")
    account_id = _account_id(access)
    if account_id is None:
        raise OAuthError("OpenAI Codex access token has no ChatGPT account id")
    return OAuthCredential(
        access=access,
        refresh=refresh,
        expires=int(time.time() * 1000 + expires_in * 1000),
        account_id=account_id,
    )


def persist_credential(credential: OAuthCredential) -> None:
    """Save an OAuth credential in Phi's local provider store."""
    llm.save_openai_codex_credentials(credential.as_auth())


def _start_local_oauth_server(state: str) -> _LocalOAuthServer | None:
    loop = asyncio.get_running_loop()
    future: asyncio.Future[str | None] = loop.create_future()

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            parsed = urlparse(self.path)
            params = parse_qs(parsed.query)
            callback_state = _first(params, "state")
            code = _first(params, "code")
            if parsed.path != "/auth/callback":
                self._finish(404, "Callback route not found.")
            elif callback_state != state:
                self._finish(400, "OAuth state mismatch.")
            elif not code:
                self._finish(400, "Missing authorization code.")
            else:
                self._finish(200, "Authentication completed. You can close this window.")
                if not future.done():
                    loop.call_soon_threadsafe(future.set_result, code)

        def log_message(self, _format: str, *_args: Any) -> None:
            return

        def _finish(self, status: int, message: str) -> None:
            body = (
                "<!doctype html><meta charset='utf-8'><title>Phi OAuth</title>"
                f"<p>{message}</p>"
            ).encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    try:
        server = ThreadingHTTPServer(("127.0.0.1", OPENAI_CODEX_CALLBACK_PORT), CallbackHandler)
    except OSError:
        return None
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return _LocalOAuthServer(server, thread, future)


def _parse_authorization_input(value: str) -> tuple[str | None, str | None]:
    stripped = value.strip()
    if not stripped:
        return None, None
    parsed = urlparse(stripped)
    if parsed.scheme and parsed.netloc:
        params = parse_qs(parsed.query)
        return _first(params, "code"), _first(params, "state")
    if "#" in stripped:
        code, state = stripped.split("#", 1)
        return code or None, state or None
    if "code=" in stripped:
        params = parse_qs(stripped)
        return _first(params, "code"), _first(params, "state")
    return stripped, None


def _account_id(access: str) -> str | None:
    try:
        parts = access.split(".")
        if len(parts) != 3:
            return None
        payload = json.loads(_base64url_decode(parts[1]).decode("utf-8"))
    except Exception:
        return None
    auth = payload.get(llm.OPENAI_CODEX_JWT_CLAIM_PATH) if isinstance(payload, dict) else None
    account_id = auth.get("chatgpt_account_id") if isinstance(auth, dict) else None
    return account_id if isinstance(account_id, str) and account_id else None


def _required_string(data: dict[str, Any], field: str) -> str:
    value = data.get(field)
    if not isinstance(value, str) or not value:
        raise OAuthError(f"OpenAI Codex token response missing {field}")
    return value


def _first(params: dict[str, list[str]], key: str) -> str | None:
    values = params.get(key)
    return values[0] if values else None


def _base64url(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _base64url_decode(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))


def _report(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


__all__ = [
    "AuthorizationFlow",
    "OAuthCredential",
    "OAuthError",
    "create_openai_codex_authorization_flow",
    "login_provider",
    "login_openai_codex",
    "persist_credential",
]
