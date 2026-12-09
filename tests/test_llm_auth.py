import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

import phi.llm as llm


def test_loads_phi_codex_auth_format() -> None:
    credentials = {
        "access": "access-token",
        "refresh": "refresh-token",
        "expires": 123,
        "accountId": "account-id",
    }

    assert llm._openai_codex_credentials_from_auth({"openai-codex": credentials}) == credentials


def test_saves_and_loads_openrouter_api_key(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "auth.json"
    monkeypatch.setenv("PHI_AUTH_FILE", str(path))

    llm.save_openrouter_api_key(" sk-or-test ")

    assert llm._load_openrouter_api_key() == "sk-or-test"
    assert json.loads(path.read_text())["openrouter"] == {
        "type": "api_key",
        "key": "sk-or-test",
    }


def test_saves_phi_codex_auth_format(tmp_path: Path) -> None:
    path = tmp_path / "auth.json"
    auth: dict[str, Any] = {"openrouter": {"type": "api_key", "key": "key"}}
    credentials = {
        "access": "new-access",
        "refresh": "new-refresh",
        "accountId": "account-id",
    }

    llm._save_openai_codex_auth_file(path, auth, credentials)

    saved = json.loads(path.read_text())
    assert saved["openai-codex"] == {"type": "oauth", **credentials}
    assert saved["openrouter"] == auth["openrouter"]


def test_invalid_refresh_token_has_reauthentication_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    error = urllib.error.HTTPError(
        llm.OPENAI_CODEX_TOKEN_URL,
        401,
        "Unauthorized",
        hdrs=None,
        fp=io.BytesIO(b'{"error":{"code":"invalid_refresh_token"}}'),
    )

    def fail(_request: Any, **_kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)

    with pytest.raises(RuntimeError, match="/login openai-codex"):
        llm._refresh_openai_codex_credentials("stale-refresh-token")
