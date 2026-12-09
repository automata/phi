import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Generator
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Literal

from openai import OpenAI

from .config import PhiConfig, load_config
from .tools import execute_tool, tools

APP_NAME = "phi"
try:
    APP_VERSION = version(APP_NAME)
except PackageNotFoundError:
    APP_VERSION = "dev"

ProviderName = Literal["openrouter", "openai-codex"]


def _optional_env(*names: str) -> str | None:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return None


def _required_env(*names: str) -> str:
    value = _optional_env(*names)
    if value:
        return value
    raise RuntimeError(f"missing required environment variable: {' or '.join(names)}")


# These compatibility globals are populated by ``configure``. They stay
# inert at import time so importing Phi does not read dotenv files or require
# credentials. The CLI calls ``load_config`` and then ``configure`` explicitly.
MODEL = ""
SYSTEM_PROMPT = ""
DEFAULT_PROVIDER = "openrouter"


def configure(config: PhiConfig) -> None:
    """Apply explicitly loaded non-secret settings to the legacy provider path."""
    global MODEL, SYSTEM_PROMPT, DEFAULT_PROVIDER
    global _openrouter_client, _openai_codex_credentials

    MODEL = config.model
    SYSTEM_PROMPT = config.system_prompt
    DEFAULT_PROVIDER = config.provider
    # Do not retain a client or token from a previous application configuration.
    _openrouter_client = None
    _openai_codex_credentials = None


OPENROUTER_DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"

# OAuth access tokens are sent to chatgpt.com/backend-api/codex/responses,
# along with the ChatGPT account id extracted from the JWT.
OPENAI_CODEX_DEFAULT_BASE_URL = "https://chatgpt.com/backend-api"
OPENAI_CODEX_TOKEN_URL = "https://auth.openai.com/oauth/token"
OPENAI_CODEX_CLIENT_ID = "app_EMoamEEZ73f0CkXaXp7hrann"
OPENAI_CODEX_JWT_CLAIM_PATH = "https://api.openai.com/auth"
OPENAI_CODEX_AUTH_PROVIDER_ID = "openai-codex"
OPENAI_CODEX_TOKEN_REFRESH_SKEW_MS = 60_000

OPENAI_CODEX_PRICES_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-5.3-codex-spark": (1.75, 14.0),
    "gpt-5.4": (2.5, 15.0),
    "gpt-5.4-mini": (0.75, 4.5),
    "gpt-5.5": (5.0, 30.0),
}

_openrouter_client: OpenAI | None = None
_openai_codex_credentials: dict[str, Any] | None = None

INPUT_COST_PER_1M_TOKENS = 0.0
OUTPUT_COST_PER_1M_TOKENS = 0.0
PRICING_MODEL_ID: str | None = None

StreamChunk = tuple[str, str]
Usage = dict[str, int | float]
TOOL_RESULT_MAX_CHARS = 8000


def _normalize_provider(provider: str | None) -> ProviderName:
    value = (provider or "openrouter").lower().replace("_", "-")
    if value in {"openrouter", "open-router"}:
        return "openrouter"
    if value in {"openai-codex", "codex", "chatgpt", "chatgpt-pro", "openai-chatgpt"}:
        return "openai-codex"
    raise RuntimeError(f"unsupported LLM provider: {provider}")


def _provider_for_model(model: str) -> ProviderName:
    if model.startswith("openai-codex/") or model.startswith("codex/"):
        return "openai-codex"
    return _normalize_provider(DEFAULT_PROVIDER)


def _provider_model_id(model: str, provider: ProviderName | None = None) -> str:
    provider = provider or _provider_for_model(model)
    if provider == "openai-codex":
        for prefix in ("openai-codex/", "codex/"):
            if model.startswith(prefix):
                return model[len(prefix) :]
    return model


def _pricing_key(model: str) -> str:
    provider = _provider_for_model(model)
    return f"{provider}:{_provider_model_id(model, provider)}"


def _get_openrouter_client() -> OpenAI:
    global _openrouter_client

    if _openrouter_client is None:
        api_key = _optional_env("OPENROUTER_API_KEY") or _load_openrouter_api_key()
        if not api_key:
            raise RuntimeError(
                "missing OpenRouter credentials: set OPENROUTER_API_KEY or run "
                "`/login openrouter`"
            )
        _openrouter_client = OpenAI(
            base_url=_optional_env("OPENROUTER_BASE_URL") or OPENROUTER_DEFAULT_BASE_URL,
            api_key=api_key,
        )
    return _openrouter_client


def _b64url_decode(data: str) -> bytes:
    return base64.urlsafe_b64decode(data + "=" * (-len(data) % 4))


def _looks_like_jwt(token: str) -> bool:
    parts = token.split(".")
    return len(parts) == 3 and all(parts)


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    parts = token.split(".")
    if not _looks_like_jwt(token):
        raise RuntimeError("OpenAI Codex token is not a JWT access token")
    try:
        return json.loads(_b64url_decode(parts[1]).decode("utf-8"))
    except Exception as exc:
        raise RuntimeError("failed to decode OpenAI Codex access token") from exc


def _openai_codex_account_id(token: str) -> str:
    payload = _decode_jwt_payload(token)
    account_id = (payload.get(OPENAI_CODEX_JWT_CLAIM_PATH) or {}).get("chatgpt_account_id")
    if not account_id:
        raise RuntimeError("failed to extract ChatGPT account id from OpenAI Codex token")
    return str(account_id)


def _jwt_expires_at_ms(token: str) -> int | None:
    try:
        exp = _decode_jwt_payload(token).get("exp")
    except RuntimeError:
        return None
    if isinstance(exp, (int, float)):
        return int(exp * 1000)
    return None


def _openai_codex_auth_file_candidates() -> list[Path]:
    explicit = _optional_env("OPENAI_CODEX_AUTH_FILE", "PHI_AUTH_FILE")
    if explicit:
        return [Path(explicit).expanduser()]

    candidates = [Path.cwd() / ".phi" / "auth.json"]
    # Prefer project-local Phi auth when run from this repo, then Phi's global
    # store. Credentials created by /login must take precedence over an older
    # credential copied from another OAuth client.
    try:
        here = Path(__file__).resolve()
        candidates.append(here.parents[1] / ".phi" / "auth.json")
        candidates.append(here.parents[2] / ".phi" / "auth.json")
    except IndexError:
        pass
    candidates.append(Path.home() / ".phi" / "auth.json")

    deduped: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        expanded = path.expanduser()
        if expanded in seen:
            continue
        seen.add(expanded)
        deduped.append(expanded)
    return deduped


def _openai_codex_credentials_from_auth(auth: dict[str, Any]) -> dict[str, Any] | None:
    entry = (
        auth.get(OPENAI_CODEX_AUTH_PROVIDER_ID) if OPENAI_CODEX_AUTH_PROVIDER_ID in auth else auth
    )
    if isinstance(entry, dict) and entry.get("access"):
        return entry

    return None


def _load_openai_codex_auth_env() -> dict[str, Any] | None:
    raw = _optional_env("SUUPER_AUTH_JSON", "OPENAI_CODEX_AUTH_JSON")
    if not raw:
        return None
    try:
        auth = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError("invalid SUUPER_AUTH_JSON/OPENAI_CODEX_AUTH_JSON") from exc
    if not isinstance(auth, dict):
        raise RuntimeError("SUUPER_AUTH_JSON/OPENAI_CODEX_AUTH_JSON must be a JSON object")
    return _openai_codex_credentials_from_auth(auth)


def _load_openai_codex_auth_file() -> tuple[Path, dict[str, Any], dict[str, Any]] | None:
    for path in _openai_codex_auth_file_candidates():
        if not path.exists():
            continue
        try:
            auth = json.loads(path.read_text())
        except Exception:
            continue
        entry = _openai_codex_credentials_from_auth(auth)
        if entry is not None:
            return path, auth, entry
    return None


def _save_openai_codex_auth_file(
    path: Path, auth: dict[str, Any], credentials: dict[str, Any]
) -> None:
    auth[OPENAI_CODEX_AUTH_PROVIDER_ID] = {"type": "oauth", **credentials}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(auth, indent=2) + "\n")
    try:
        path.chmod(0o600)
    except OSError:
        pass


def _load_openrouter_api_key() -> str | None:
    """Load an OpenRouter API key from Phi's local credential files."""
    for path in _openai_codex_auth_file_candidates():
        if not path.exists():
            continue
        try:
            auth = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(auth, dict):
            continue
        entry = auth.get("openrouter")
        if isinstance(entry, dict) and isinstance(entry.get("key"), str) and entry["key"]:
            return entry["key"]
        if isinstance(entry, str) and entry:
            return entry
    return None


def save_openrouter_api_key(api_key: str) -> None:
    """Persist an OpenRouter API key in Phi's local provider store."""
    value = api_key.strip()
    if not value:
        raise RuntimeError("OpenRouter API key must not be empty")

    explicit = _optional_env("OPENAI_CODEX_AUTH_FILE", "PHI_AUTH_FILE")
    path = Path(explicit).expanduser() if explicit else Path.home() / ".phi" / "auth.json"
    auth: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unable to read Phi auth file: {path}") from exc
        if not isinstance(loaded, dict):
            raise RuntimeError(f"Phi auth file must contain a JSON object: {path}")
        auth = loaded
    auth["openrouter"] = {"type": "api_key", "key": value}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(auth, indent=2) + "\n")
    try:
        path.chmod(0o600)
    except OSError:
        pass

    global _openrouter_client
    _openrouter_client = None


def save_openai_codex_credentials(credentials: dict[str, Any]) -> None:
    """Persist credentials produced by an interactive OpenAI Codex login."""
    explicit = _optional_env("OPENAI_CODEX_AUTH_FILE", "PHI_AUTH_FILE")
    path = Path(explicit).expanduser() if explicit else Path.home() / ".phi" / "auth.json"
    auth: dict[str, Any] = {}
    if path.exists():
        try:
            loaded = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"unable to read OpenAI Codex auth file: {path}") from exc
        if not isinstance(loaded, dict):
            raise RuntimeError(f"OpenAI Codex auth file must contain a JSON object: {path}")
        auth = loaded
    _save_openai_codex_auth_file(path, auth, credentials)

    global _openai_codex_credentials
    _openai_codex_credentials = credentials


def _refresh_openai_codex_credentials(refresh_token: str) -> dict[str, Any]:
    body = urllib.parse.urlencode(
        {
            "grant_type": "refresh_token",
            "refresh_token": refresh_token,
            "client_id": OPENAI_CODEX_CLIENT_ID,
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        OPENAI_CODEX_TOKEN_URL,
        data=body,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "User-Agent": "suuper-agent",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        try:
            error_code = json.loads(detail).get("error", {}).get("code")
        except (json.JSONDecodeError, AttributeError):
            error_code = None
        if error_code == "invalid_refresh_token":
            raise RuntimeError(
                "OpenAI Codex refresh token is invalid or revoked; run "
                "`/login openai-codex` in Phi and retry"
            ) from exc
        raise RuntimeError(f"OpenAI Codex token refresh failed ({exc.code}): {detail}") from exc

    access = data.get("access_token")
    refresh = data.get("refresh_token") or refresh_token
    expires_in = data.get("expires_in")
    if not access or not isinstance(expires_in, (int, float)):
        raise RuntimeError(f"OpenAI Codex token refresh response missing fields: {data}")

    return {
        "access": access,
        "refresh": refresh,
        "expires": int(time.time() * 1000 + expires_in * 1000),
        "accountId": _openai_codex_account_id(access),
    }


def _openai_codex_credentials_expired(credentials: dict[str, Any]) -> bool:
    expires = credentials.get("expires")
    if not isinstance(expires, (int, float)):
        expires = _jwt_expires_at_ms(str(credentials.get("access") or ""))
    if not isinstance(expires, (int, float)):
        return False
    return int(expires) <= int(time.time() * 1000) + OPENAI_CODEX_TOKEN_REFRESH_SKEW_MS


def _get_openai_codex_credentials() -> dict[str, Any]:
    global _openai_codex_credentials

    if _openai_codex_credentials and not _openai_codex_credentials_expired(
        _openai_codex_credentials
    ):
        return _openai_codex_credentials

    access = _optional_env(
        "OPENAI_CODEX_ACCESS_TOKEN", "OPENAI_CODEX_OAUTH_TOKEN", "OPENAI_CODEX_API_KEY"
    )
    refresh = _optional_env("OPENAI_CODEX_REFRESH_TOKEN")
    if access:
        credentials = {
            "access": access,
            "refresh": refresh,
            "expires": _jwt_expires_at_ms(access),
            "accountId": _openai_codex_account_id(access),
        }
        if refresh and _openai_codex_credentials_expired(credentials):
            credentials = _refresh_openai_codex_credentials(refresh)
        _openai_codex_credentials = credentials
        return credentials

    env_credentials = _load_openai_codex_auth_env()
    if env_credentials:
        credentials = env_credentials
        if _openai_codex_credentials_expired(credentials):
            refresh_token = credentials.get("refresh")
            if not refresh_token:
                raise RuntimeError("OpenAI Codex auth token is expired and has no refresh token")
            credentials = _refresh_openai_codex_credentials(str(refresh_token))
        if not credentials.get("accountId"):
            credentials["accountId"] = _openai_codex_account_id(str(credentials["access"]))
        _openai_codex_credentials = credentials
        return credentials

    loaded = _load_openai_codex_auth_file()
    if loaded:
        path, auth, credentials = loaded
        if _openai_codex_credentials_expired(credentials):
            refresh_token = credentials.get("refresh")
            if not refresh_token:
                raise RuntimeError(
                    "OpenAI Codex auth.json token is expired and has no refresh token"
                )
            credentials = _refresh_openai_codex_credentials(str(refresh_token))
            _save_openai_codex_auth_file(path, auth, credentials)
        if not credentials.get("accountId"):
            credentials["accountId"] = _openai_codex_account_id(str(credentials["access"]))
        _openai_codex_credentials = credentials
        return credentials

    # Fallback lets existing sandbox env pass-through work without changing
    # sandbox.py: set MODEL=openai-codex/<model> and put the OAuth access JWT in
    # OPENROUTER_API_KEY. Prefer OPENAI_CODEX_* env vars or auth.json locally.
    fallback_access = _optional_env("OPENROUTER_API_KEY")
    if fallback_access and _looks_like_jwt(fallback_access):
        credentials = {
            "access": fallback_access,
            "expires": _jwt_expires_at_ms(fallback_access),
            "accountId": _openai_codex_account_id(fallback_access),
        }
        _openai_codex_credentials = credentials
        return credentials

    detail = (
        " OPENROUTER_API_KEY is set, but it is not a ChatGPT OAuth JWT; "
        "switch MODEL/LLM_PROVIDER to OpenRouter or configure OpenAI Codex auth."
        if fallback_access
        else ""
    )
    raise RuntimeError(
        "missing OpenAI Codex credentials: set OPENAI_CODEX_ACCESS_TOKEN "
        "or OPENAI_CODEX_AUTH_FILE/PHI_AUTH_FILE, or place auth.json at "
        ".phi/auth.json or ~/.phi/auth.json."
        f"{detail}"
    )


def _openai_codex_url() -> str:
    raw = _optional_env("OPENAI_CODEX_BASE_URL") or OPENAI_CODEX_DEFAULT_BASE_URL
    normalized = raw.rstrip("/")
    if normalized.endswith("/codex/responses"):
        return normalized
    if normalized.endswith("/codex"):
        return f"{normalized}/responses"
    return f"{normalized}/codex/responses"


def get_openrouter_prices_per_1m(model_id: str) -> tuple[float, float]:
    request = urllib.request.Request(
        OPENROUTER_MODELS_URL,
        headers={"Accept": "application/json"},
    )

    with urllib.request.urlopen(request, timeout=10) as response:
        data = json.loads(response.read().decode("utf-8"))

    for model in data.get("data", []):
        if model.get("id") != model_id:
            continue

        pricing = model.get("pricing") or {}
        input_per_1m = float(pricing.get("prompt") or 0) * 1_000_000
        output_per_1m = float(pricing.get("completion") or 0) * 1_000_000
        return input_per_1m, output_per_1m

    raise ValueError(f"OpenRouter model not found: {model_id}")


def update_openrouter_prices(model_id: str) -> tuple[float, float]:
    global INPUT_COST_PER_1M_TOKENS, OUTPUT_COST_PER_1M_TOKENS, PRICING_MODEL_ID

    input_per_1m, output_per_1m = get_openrouter_prices_per_1m(model_id)
    INPUT_COST_PER_1M_TOKENS = input_per_1m
    OUTPUT_COST_PER_1M_TOKENS = output_per_1m
    PRICING_MODEL_ID = f"openrouter:{model_id}"
    return input_per_1m, output_per_1m


def ensure_openrouter_prices(model_id: str) -> tuple[float, float]:
    if PRICING_MODEL_ID != f"openrouter:{model_id}":
        return update_openrouter_prices(model_id)
    return INPUT_COST_PER_1M_TOKENS, OUTPUT_COST_PER_1M_TOKENS


def update_provider_prices(model: str) -> tuple[float, float]:
    global INPUT_COST_PER_1M_TOKENS, OUTPUT_COST_PER_1M_TOKENS, PRICING_MODEL_ID

    provider = _provider_for_model(model)
    model_id = _provider_model_id(model, provider)
    if provider == "openrouter":
        return update_openrouter_prices(model_id)

    input_per_1m, output_per_1m = OPENAI_CODEX_PRICES_PER_1M.get(model_id, (0.0, 0.0))
    INPUT_COST_PER_1M_TOKENS = input_per_1m
    OUTPUT_COST_PER_1M_TOKENS = output_per_1m
    PRICING_MODEL_ID = f"{provider}:{model_id}"
    return input_per_1m, output_per_1m


def ensure_provider_prices(model: str) -> tuple[float, float]:
    if PRICING_MODEL_ID != _pricing_key(model):
        return update_provider_prices(model)
    return INPUT_COST_PER_1M_TOKENS, OUTPUT_COST_PER_1M_TOKENS


def _empty_usage() -> Usage:
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
    }


def _add_usage(total: Usage, usage: Usage) -> None:
    total["prompt_tokens"] += int(usage.get("prompt_tokens", 0))
    total["completion_tokens"] += int(usage.get("completion_tokens", 0))
    total["total_tokens"] += int(usage.get("total_tokens", 0))
    total["cost_usd"] += float(usage.get("cost_usd", 0.0))


def _usage_from_response(usage: Any) -> Usage:
    if usage is None:
        return _empty_usage()

    data = usage.model_dump() if hasattr(usage, "model_dump") else dict(usage)
    prompt_tokens = int(data.get("prompt_tokens") or 0)
    completion_tokens = int(data.get("completion_tokens") or 0)
    total_tokens = int(data.get("total_tokens") or prompt_tokens + completion_tokens)

    # Some OpenRouter/OpenAI-compatible providers may include cost directly. If not,
    # compute it from the OpenRouter pricing endpoint values cached in globals.
    provider_cost = data.get("cost") or data.get("cost_usd")
    cost_usd = (
        float(provider_cost)
        if provider_cost is not None
        else (
            prompt_tokens * INPUT_COST_PER_1M_TOKENS + completion_tokens * OUTPUT_COST_PER_1M_TOKENS
        )
        / 1_000_000
    )

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
    }


def _usage_from_codex_response(response: dict[str, Any] | None) -> Usage:
    usage = (response or {}).get("usage") or {}
    input_tokens = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    output_tokens = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or input_tokens + output_tokens)
    cost_usd = (
        input_tokens * INPUT_COST_PER_1M_TOKENS + output_tokens * OUTPUT_COST_PER_1M_TOKENS
    ) / 1_000_000
    return {
        "prompt_tokens": input_tokens,
        "completion_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cost_usd": cost_usd,
    }


def _format_usage(label: str, usage: Usage) -> str:
    return (
        f"{label}: "
        f"in={int(usage['prompt_tokens'])}, "
        f"out={int(usage['completion_tokens'])}, "
        f"total={int(usage['total_tokens'])}, "
        f"cost=${float(usage['cost_usd']):.6f}\n"
    )


def _text_chunks(text: str, size: int = 1000) -> Generator[str, None, None]:
    for i in range(0, len(text), size):
        yield text[i : i + size]


def _stream_tool_result(
    result: str | Generator[str, None, None],
) -> Generator[StreamChunk, None, str]:
    if isinstance(result, str):
        for chunk in _text_chunks(result):
            yield ("tool_result", chunk)
        return result

    parts: list[str] = []
    remaining = TOOL_RESULT_MAX_CHARS
    for text in result:
        for chunk in _text_chunks(text):
            yield ("tool_result", chunk)
        if remaining > 0:
            parts.append(text[:remaining])
            remaining -= len(text)
    return "".join(parts)


def _stream_openrouter_assistant_message(
    model_id: str, tools: list, messages: list
) -> Generator[StreamChunk, None, dict[str, Any]]:
    response = _get_openrouter_client().chat.completions.create(
        model=model_id,
        messages=messages,
        tools=tools,
        stream=True,
        stream_options={"include_usage": True},
    )

    content_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    usage = _empty_usage()

    for chunk in response:
        if chunk.usage:
            usage = _usage_from_response(chunk.usage)

        if not chunk.choices:
            continue

        choice = chunk.choices[0]
        delta = choice.delta

        if delta.content:
            content_parts.append(delta.content)
            yield ("assistant", delta.content)

        for tool_call_delta in delta.tool_calls or []:
            index = tool_call_delta.index
            tool_call = tool_calls_by_index.setdefault(
                index,
                {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
            )

            if tool_call_delta.id:
                tool_call["id"] = tool_call_delta.id
            if tool_call_delta.type:
                tool_call["type"] = tool_call_delta.type
            if tool_call_delta.function:
                if tool_call_delta.function.name:
                    tool_call["function"]["name"] += tool_call_delta.function.name
                if tool_call_delta.function.arguments:
                    tool_call["function"]["arguments"] += tool_call_delta.function.arguments

    content = "".join(content_parts)
    tool_calls = [tool_calls_by_index[i] for i in sorted(tool_calls_by_index)]

    message: dict[str, Any] = {"role": "assistant"}
    if content or not tool_calls:
        message["content"] = content
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"message": message, "usage": usage}


def _message_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return ""


def _codex_system_prompt(messages: list) -> str:
    for message in messages:
        if message.get("role") in {"system", "developer"}:
            text = _message_text(message)
            if text:
                return text
    return SYSTEM_PROMPT or "You are a helpful assistant."


def _split_codex_tool_call_id(tool_call_id: str) -> tuple[str, str | None]:
    if "|" not in tool_call_id:
        return tool_call_id, None
    call_id, item_id = tool_call_id.split("|", 1)
    return call_id, item_id or None


def _codex_input(messages: list) -> list[dict[str, Any]]:
    inputs: list[dict[str, Any]] = []
    message_index = 0

    for message in messages:
        role = message.get("role")
        if role in {"system", "developer"}:
            continue

        if role == "user":
            inputs.append(
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": _message_text(message)}],
                }
            )
        elif role == "assistant":
            content = _message_text(message)
            if content:
                inputs.append(
                    {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": content, "annotations": []}],
                        "status": "completed",
                        "id": f"msg_suuper_{message_index}",
                    }
                )
            for tool_call in message.get("tool_calls") or []:
                call_id, item_id = _split_codex_tool_call_id(str(tool_call.get("id") or ""))
                function = tool_call.get("function") or {}
                item: dict[str, Any] = {
                    "type": "function_call",
                    "call_id": call_id,
                    "name": function.get("name") or "",
                    "arguments": function.get("arguments") or "{}",
                }
                if item_id:
                    item["id"] = item_id
                inputs.append(item)
        elif role == "tool":
            call_id, _item_id = _split_codex_tool_call_id(str(message.get("tool_call_id") or ""))
            inputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": _message_text(message),
                }
            )
        message_index += 1

    return inputs


def _codex_tools(openai_chat_tools: list) -> list[dict[str, Any]]:
    converted: list[dict[str, Any]] = []
    for tool in openai_chat_tools:
        if tool.get("type") != "function":
            continue
        function = tool.get("function") or {}
        converted.append(
            {
                "type": "function",
                "name": function.get("name"),
                "description": function.get("description", ""),
                "parameters": function.get("parameters") or {},
                "strict": None,
            }
        )
    return converted


def _codex_request_body(model_id: str, openai_chat_tools: list, messages: list) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model_id,
        "store": False,
        "stream": True,
        "instructions": _codex_system_prompt(messages),
        "input": _codex_input(messages),
        "text": {"verbosity": _optional_env("OPENAI_CODEX_TEXT_VERBOSITY") or "low"},
        "include": ["reasoning.encrypted_content"],
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }

    converted_tools = _codex_tools(openai_chat_tools)
    if converted_tools:
        body["tools"] = converted_tools

    reasoning_effort = _optional_env("OPENAI_CODEX_REASONING_EFFORT", "OPENAI_REASONING_EFFORT")
    if reasoning_effort:
        effort = {"minimal": "low"}.get(reasoning_effort, reasoning_effort)
        if effort.lower() not in {"off", "none"}:
            body["reasoning"] = {"effort": effort, "summary": "auto"}

    return body


def _iter_sse_json(response: Any) -> Generator[dict[str, Any], None, None]:
    event_lines: list[str] = []

    def emit(lines: list[str]) -> dict[str, Any] | None:
        data_lines = []
        for line in lines:
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
        data = "\n".join(data_lines).strip()
        if not data or data == "[DONE]":
            return None
        return json.loads(data)

    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line == "":
            event = emit(event_lines)
            event_lines = []
            if event is not None:
                yield event
            continue
        event_lines.append(line)

    event = emit(event_lines)
    if event is not None:
        yield event


def _codex_tool_key(
    event: dict[str, Any],
    item: dict[str, Any] | None,
    output_index_to_key: dict[int, str],
    current_key: str | None,
) -> str:
    for value in ((item or {}).get("id"), (item or {}).get("call_id"), event.get("item_id")):
        if value:
            return str(value)
    output_index = event.get("output_index")
    if isinstance(output_index, int) and output_index in output_index_to_key:
        return output_index_to_key[output_index]
    if current_key:
        return current_key
    if isinstance(output_index, int):
        return f"output_index:{output_index}"
    return "tool:0"


def _stream_openai_codex_assistant_message(
    model_id: str, openai_chat_tools: list, messages: list
) -> Generator[StreamChunk, None, dict[str, Any]]:
    credentials = _get_openai_codex_credentials()
    token = str(credentials["access"])
    account_id = str(credentials.get("accountId") or _openai_codex_account_id(token))
    body = _codex_request_body(model_id, openai_chat_tools, messages)
    request = urllib.request.Request(
        _openai_codex_url(),
        data=json.dumps(body).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {token}",
            "chatgpt-account-id": account_id,
            "originator": "suuper",
            "OpenAI-Beta": "responses=experimental",
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
            "User-Agent": "suuper-agent",
        },
        method="POST",
    )

    content_parts: list[str] = []
    tool_calls_by_key: dict[str, dict[str, Any]] = {}
    output_index_to_key: dict[int, str] = {}
    tool_key_order: list[str] = []
    current_tool_key: str | None = None
    usage = _empty_usage()

    try:
        response_context = urllib.request.urlopen(
            request, timeout=float(_optional_env("OPENAI_CODEX_TIMEOUT") or 600)
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenAI Codex request failed ({exc.code}): {detail}") from exc

    with response_context as response:
        for event in _iter_sse_json(response):
            event_type = event.get("type")

            if event_type == "error":
                raise RuntimeError(f"OpenAI Codex error: {event.get('message') or event}")
            if event_type == "response.failed":
                error = (
                    ((event.get("response") or {}).get("error") or {})
                    if isinstance(event.get("response"), dict)
                    else {}
                )
                raise RuntimeError(f"OpenAI Codex response failed: {error.get('message') or event}")

            if event_type == "response.output_text.delta":
                delta = str(event.get("delta") or "")
                if delta:
                    content_parts.append(delta)
                    yield ("assistant", delta)
                continue

            if event_type in {
                "response.reasoning_summary_text.delta",
                "response.reasoning_text.delta",
            }:
                delta = str(event.get("delta") or "")
                if delta:
                    yield ("thinking", delta)
                continue

            if event_type == "response.output_item.added":
                item = event.get("item") if isinstance(event.get("item"), dict) else {}
                if item.get("type") == "function_call":
                    key = _codex_tool_key(event, item, output_index_to_key, current_tool_key)
                    output_index = event.get("output_index")
                    if isinstance(output_index, int):
                        output_index_to_key[output_index] = key
                    current_tool_key = key
                    call_id = str(item.get("call_id") or key)
                    item_id = str(item.get("id") or "")
                    combined_id = f"{call_id}|{item_id}" if item_id else call_id
                    tool_calls_by_key[key] = {
                        "id": combined_id,
                        "type": "function",
                        "function": {
                            "name": str(item.get("name") or ""),
                            "arguments": str(item.get("arguments") or ""),
                        },
                    }
                    tool_key_order.append(key)
                continue

            if event_type == "response.function_call_arguments.delta":
                key = _codex_tool_key(event, None, output_index_to_key, current_tool_key)
                tool_call = tool_calls_by_key.setdefault(
                    key,
                    {"id": key, "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if key not in tool_key_order:
                    tool_key_order.append(key)
                tool_call["function"]["arguments"] += str(event.get("delta") or "")
                continue

            if event_type == "response.function_call_arguments.done":
                key = _codex_tool_key(event, None, output_index_to_key, current_tool_key)
                tool_call = tool_calls_by_key.setdefault(
                    key,
                    {"id": key, "type": "function", "function": {"name": "", "arguments": ""}},
                )
                if key not in tool_key_order:
                    tool_key_order.append(key)
                if isinstance(event.get("arguments"), str):
                    tool_call["function"]["arguments"] = event["arguments"]
                continue

            if event_type == "response.output_item.done":
                item = event.get("item") if isinstance(event.get("item"), dict) else {}
                if item.get("type") == "function_call":
                    key = _codex_tool_key(event, item, output_index_to_key, current_tool_key)
                    call_id = str(item.get("call_id") or key)
                    item_id = str(item.get("id") or "")
                    combined_id = f"{call_id}|{item_id}" if item_id else call_id
                    tool_call = tool_calls_by_key.setdefault(
                        key,
                        {
                            "id": combined_id,
                            "type": "function",
                            "function": {"name": "", "arguments": ""},
                        },
                    )
                    tool_call["id"] = combined_id
                    if item.get("name"):
                        tool_call["function"]["name"] = str(item["name"])
                    if isinstance(item.get("arguments"), str):
                        tool_call["function"]["arguments"] = item["arguments"]
                    if key not in tool_key_order:
                        tool_key_order.append(key)
                    current_tool_key = None
                continue

            if event_type in {"response.completed", "response.done", "response.incomplete"}:
                response_data = (
                    event.get("response") if isinstance(event.get("response"), dict) else None
                )
                usage = _usage_from_codex_response(response_data)
                break

    content = "".join(content_parts)
    tool_calls = [tool_calls_by_key[key] for key in tool_key_order if key in tool_calls_by_key]

    message: dict[str, Any] = {"role": "assistant"}
    if content or not tool_calls:
        message["content"] = content
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {"message": message, "usage": usage}


def _stream_assistant_message(
    model: str, tools: list, messages: list
) -> Generator[StreamChunk, None, dict[str, Any]]:
    provider = _provider_for_model(model)
    model_id = _provider_model_id(model, provider)
    if provider == "openrouter":
        return (yield from _stream_openrouter_assistant_message(model_id, tools, messages))
    return (yield from _stream_openai_codex_assistant_message(model_id, tools, messages))


def prompt(
    new_msg: str,
    model: str,
    tools: list,
    messages: list,
    max_turns: int = 20,
    usage_totals: Usage | None = None,
) -> Generator[StreamChunk, None, list]:
    ensure_provider_prices(model)

    messages.append({"role": "user", "content": new_msg})

    prompt_usage = _empty_usage()

    for _ in range(max_turns):
        # Context compaction hook: before each model call, estimate token usage and
        # summarize/prune older messages if the conversation is nearing the context
        # limit. Keep the latest assistant tool calls and matching tool results intact.
        #
        # Retry hook: wrap this streamed call with provider-specific retry/backoff. If
        # the provider returns a context-length error, compact the context and retry
        # the same turn without adding another user message.
        assistant_stream = _stream_assistant_message(model, tools, messages)
        while True:
            try:
                yield next(assistant_stream)
            except StopIteration as stop:
                turn = stop.value
                message = turn["message"]
                turn_usage = turn["usage"]
                break

        _add_usage(prompt_usage, turn_usage)
        if usage_totals is not None:
            _add_usage(usage_totals, turn_usage)
        yield ("usage", _format_usage("turn usage", turn_usage))

        messages.append(message)
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            yield ("usage_summary", _format_usage("prompt usage", prompt_usage))
            if usage_totals is not None:
                yield ("usage_summary", _format_usage("session usage", usage_totals))
            return messages

        for tool_call in tool_calls:
            name = tool_call["function"]["name"]
            raw_args = tool_call["function"].get("arguments") or "{}"
            args = json.loads(raw_args)

            yield ("tool_call", f"{name}({args})\n")
            result_stream = _stream_tool_result(execute_tool(name, args))
            while True:
                try:
                    yield next(result_stream)
                except StopIteration as stop:
                    result = stop.value
                    break
            yield ("tool_result", "\n")

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call["id"],
                    "content": result,
                }
            )

        # Continue the agent loop. The next request sends the assistant tool calls
        # plus their tool results back to the model, letting it either call more
        # tools or produce the final answer to the original user request.

    yield ("status", f"stopped: reached max_turns={max_turns}\n")
    yield ("usage_summary", _format_usage("prompt usage", prompt_usage))
    if usage_totals is not None:
        yield ("usage_summary", _format_usage("session usage", usage_totals))
    return messages


def run_prompt(
    new_msg: str, model: str, tools: list, messages: list, usage_totals: Usage | None = None
) -> list:
    ASSISTANT = "\033[38;5;121m"
    TOOL_CALL = "\033[38;5;16;48;5;214m"
    TOOL_RESULT = "\033[38;5;252;48;5;236m"
    STATUS = "\033[38;5;244m"
    USAGE = "\033[38;5;16;48;5;75m"
    RESET = "\033[0m"

    stream = prompt(new_msg, model, tools, messages, usage_totals=usage_totals)
    in_assistant = False

    while True:
        try:
            kind, text = next(stream)
        except StopIteration as stop:
            if in_assistant:
                print("\n", end="")
            return stop.value

        if kind == "assistant":
            if not in_assistant:
                print(f"\n{ASSISTANT}assistant>{RESET} ", end="", flush=True)
                in_assistant = True
            print(f"{ASSISTANT}{text}{RESET}", end="", flush=True)
            continue

        if in_assistant:
            print("\n", end="")
            in_assistant = False

        if kind == "tool_call":
            print(f"{TOOL_CALL} tool> {text.rstrip()} {RESET}", flush=True)
        elif kind == "tool_result":
            print(f"{TOOL_RESULT}{text}{RESET}", end="", flush=True)
        elif kind == "status":
            print(f"{STATUS}{text}{RESET}", end="", flush=True)
        elif kind in {"usage", "usage_summary"}:
            print(f"{USAGE} {text.rstrip()} {RESET}", flush=True)
        else:
            print(text, end="", flush=True)


if __name__ == "__main__":
    configure(load_config())
    YELLOW = "\033[93m"
    RESET = "\033[0m"
    print(f"{YELLOW}{APP_NAME}{RESET} v{APP_VERSION}. type 'exit' to quit.\n")

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    usage_totals = _empty_usage()

    provider = _provider_for_model(MODEL)
    model_id = _provider_model_id(MODEL, provider)
    input_price, output_price = update_provider_prices(MODEL)
    print(f"provider: {provider}, model: {model_id}")
    print(f"pricing: input=${input_price:.6f}/1M, output=${output_price:.6f}/1M\n")

    while True:
        try:
            user_text = input(f"{YELLOW}φ{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nbye")
            break
        if not user_text:
            continue
        if user_text.lower() in {"exit", "quit"}:
            print("bye")
            break
        messages = run_prompt(user_text, MODEL, tools, messages, usage_totals)
