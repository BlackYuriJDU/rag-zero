"""Provider ``exec`` do promptfoo: lê o prompt no stdin e devolve o JSON do RAG Zero.

Configuração típica em ``rag-zero.yaml``::

    providers:
      - id: exec
        config:
          command: "python integrations/promptfoo/ask.py"

Se a CLI não estiver no PATH, defina ``RAG_ZERO_CMD`` (ex.: ``uv run rag-zero``).
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    prompt = sys.stdin.read().strip()
    if not prompt:
        print(
            json.dumps(
                {
                    "schema_version": "1",
                    "refused": True,
                    "reason": "empty_prompt",
                    "citations": [],
                    "text": "",
                }
            )
        )
        return

    command = shlex.split(os.environ.get("RAG_ZERO_CMD", "rag-zero"))
    proc = subprocess.run(
        [*command, "ask", prompt, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print(
            json.dumps(
                {
                    "schema_version": "1",
                    "refused": True,
                    "reason": "cli_error",
                    "citations": [],
                    "text": proc.stderr.strip(),
                },
                ensure_ascii=False,
            )
        )
        return
    print(proc.stdout.strip())


if __name__ == "__main__":
    main()
