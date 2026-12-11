"""Static contract checks for the optional Promptfoo integration."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_promptfoo_exec_provider_resolves_from_repository_root() -> None:
    config_path = REPO_ROOT / "integrations/promptfoo/rag-zero.yaml"
    config = config_path.read_text(encoding="utf-8")

    assert "basePath: ../.." in config
    assert '"exec:python integrations/promptfoo/ask.py"' in config

    configured_base = (config_path.parent / "../..").resolve()
    script = configured_base / "integrations/promptfoo/ask.py"
    assert configured_base == REPO_ROOT
    assert script.is_file()
