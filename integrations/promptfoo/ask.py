"""Custom-script provider for promptfoo: accepts the rendered prompt in argv[1].

Configuration in ``rag-zero.yaml``::

    providers:
      - "exec:python integrations/promptfoo/ask.py"

The script emits the RAG Zero JSON response on stdout. Execution failures exit
non-zero and write diagnostics to stderr, so a broken CLI cannot become a
successful product refusal.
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

    if len(sys.argv) < 2:
        print("promptfoo did not pass a prompt in argv[1]", file=sys.stderr)
        raise SystemExit(2)

    prompt = sys.argv[1].strip()
    if not prompt:
        print("promptfoo passed an empty prompt", file=sys.stderr)
        raise SystemExit(2)

    command = shlex.split(os.environ.get("RAG_ZERO_CMD", "rag-zero"))
    proc = subprocess.run(
        [*command, "ask", prompt, "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or f"rag-zero exited with status {proc.returncode}"
        print(detail, file=sys.stderr)
        raise SystemExit(proc.returncode or 1)

    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        print(f"rag-zero returned invalid JSON: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    if not isinstance(payload, dict):
        print("rag-zero JSON response must be an object", file=sys.stderr)
        raise SystemExit(1)

    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
