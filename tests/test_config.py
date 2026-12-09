from pathlib import Path

import pytest

import phi.llm as llm
from phi.config import ConfigurationError, PhiConfig, load_config


def test_config_can_be_built_without_process_environment() -> None:
    config = PhiConfig.from_environment(
        {
            "MODEL": "provider/model",
            "SYSTEM_PROMPT": "Be helpful.",
            "LLM_PROVIDER": "openrouter",
        }
    )

    assert config.model == "provider/model"
    assert config.system_prompt == "Be helpful."
    assert config.provider == "openrouter"


def test_load_config_reads_dotenv_only_when_called(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dotenv = tmp_path / ".env"
    dotenv.write_text("MODEL=local/model\nSYSTEM_PROMPT=Local prompt\n", encoding="utf-8")
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("SUUPER_MODEL", raising=False)
    monkeypatch.delenv("SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv("SUUPER_SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("SUUPER_LLM_PROVIDER", raising=False)

    config = load_config(dotenv_path=dotenv)

    assert config == PhiConfig(model="local/model", system_prompt="Local prompt")


def test_import_does_not_load_dotenv_or_validate_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("SUUPER_MODEL", raising=False)
    monkeypatch.delenv("SYSTEM_PROMPT", raising=False)
    monkeypatch.delenv("SUUPER_SYSTEM_PROMPT", raising=False)

    assert llm.MODEL == ""
    assert llm.SYSTEM_PROMPT == ""


def test_config_reports_missing_required_values() -> None:
    with pytest.raises(ConfigurationError, match="MODEL"):
        PhiConfig.from_environment({})
