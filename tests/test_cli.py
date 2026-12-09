import pytest

import phi.cli as cli
from phi.oauth import OAuthCredential


def test_login_command_authenticates_and_persists(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[str] = []
    credential = OAuthCredential(
        access="access",
        refresh="refresh",
        expires=1,
        account_id="account",
    )

    async def fake_login(provider: str) -> OAuthCredential:
        calls.append(provider)
        return credential

    persisted: list[OAuthCredential] = []
    monkeypatch.setattr(cli, "login_provider", fake_login)
    monkeypatch.setattr(cli, "persist_credential", persisted.append)

    assert cli._handle_command("/login codex") is True

    assert calls == ["codex"]
    assert persisted == [credential]
    assert "Authenticated with codex." in capsys.readouterr().out


def test_login_command_stores_openrouter_api_key(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    saved: list[str] = []
    monkeypatch.setattr(cli.getpass, "getpass", lambda _prompt: "sk-or-test")
    monkeypatch.setattr(cli, "save_openrouter_api_key", saved.append)

    assert cli._handle_command("/login openrouter") is True

    assert saved == ["sk-or-test"]
    assert "Authenticated with openrouter." in capsys.readouterr().out
