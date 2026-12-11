"""Converte o JSONL neutro do RAG Zero para formatos de harnesses de avaliação.

Pré-requisito::

    uv run rag-zero evals export --out evals/golden_set.jsonl

Uso::

    python integrations/eval_harnesses/convert.py \
      --format openai-evals \
      --input evals/golden_set.jsonl \
      --output /tmp/rag_zero_openai.jsonl

    python integrations/eval_harnesses/convert.py \
      --format lm-eval \
      --input evals/golden_set.jsonl \
      --output integrations/eval_harnesses/rag_zero_lm_eval.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path


def _require_answerable(item: dict) -> None:
    if item.get("type") == "sem_resposta":
        raise ValueError(
            "sem_resposta items need a refusal-aware scorer and cannot be exported "
            "to answer-only evaluation formats"
        )


def openai_evals(item: dict) -> dict:
    _require_answerable(item)
    ideal = item.get("answer") or (item.get("relevant_ids") or [""])[0]
    return {
        "input": [{"role": "user", "content": item["query"]}],
        "ideal": ideal,
    }


def lm_eval(item: dict) -> dict:
    _require_answerable(item)
    return {
        "query": item["query"],
        "answer": item.get("answer") or "",
        "relevant_ids": item.get("relevant_ids", []),
    }


FORMATS: dict[str, Callable[[dict], dict]] = {
    "openai-evals": openai_evals,
    "lm-eval": lm_eval,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--format", choices=sorted(FORMATS), required=True)
    parser.add_argument("--input", default="evals/golden_set.jsonl")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    converter = FORMATS[args.format]
    source = Path(args.input)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)

    skipped_unanswerable = 0
    with source.open(encoding="utf-8") as src, target.open("w", encoding="utf-8") as dst:
        for line in src:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("type") == "sem_resposta":
                skipped_unanswerable += 1
                continue
            dst.write(json.dumps(converter(item), ensure_ascii=False) + "\n")

    print(
        f"{args.format}: {target} "
        f"({skipped_unanswerable} sem_resposta items omitted: target format is answer-only)"
    )


if __name__ == "__main__":
    main()
