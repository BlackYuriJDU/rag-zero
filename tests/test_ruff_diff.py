"""Emite o diff de formatação do Ruff como anotação do GitHub Actions."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

FILES = [
    "src/rag_zero/cli.py",
    "src/rag_zero/answer.py",
    "src/rag_zero/retrieval.py",
    "src/rag_zero/db.py",
    "src/rag_zero/cli_integrations.py",
    "src/rag_zero/mcp_tools.py",
    "src/rag_zero/mcp_server.py",
    "src/rag_zero/evals/portable.py",
    "tests/test_serialization.py",
    "tests/test_mcp_tools.py",
    "tests/test_portable_eval.py",
    "tests/test_cli_json.py",
]


def test_emit_ruff_format_diff(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    for relative in FILES:
        source = root / relative
        if source.exists():
            target = tmp_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    ruff = shutil.which("ruff")
    command = [ruff] if ruff else ["python", "-m", "ruff"]
    result = subprocess.run(
        [
            *command,
            "format",
            "--diff",
            "--line-length",
            "100",
            "--target-version",
            "py311",
            ".",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    diff = (result.stdout + result.stderr).strip()
    if diff:
        escaped = diff.replace("%", "%25").replace("\r", "").replace("\n", "%0A")
        print(f"::error title=ruff-format-diff::{escaped[:60000]}")
    else:
        print("::notice::ruff format clean")
