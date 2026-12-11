"""Task do Inspect AI (UK AISI) para avaliar o RAG Zero ponta a ponta.

Instalação:
    pip install inspect-ai pyyaml

Execução (na raiz do repo, com o corpus ingerido):
    inspect eval integrations/inspect/rag_zero_task.py@rag_zero \
      --model mockllm/model

O solver chama a CLI em subprocesso; o modelo do Inspect não é usado. O scorer
mede citação (perguntas answerable) e recusa (perguntas sem resposta), que são as
duas obrigações do produto.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
from pathlib import Path

import yaml
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import Score, Target, accuracy, scorer, stderr
from inspect_ai.solver import Generate, TaskState, solver


@solver
def rag_zero_solver():
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        command = shlex.split(os.environ.get("RAG_ZERO_CMD", "rag-zero"))
        mode = os.environ.get("RAG_ZERO_MODE", "bm25")
        proc = subprocess.run(
            [*command, "ask", state.input_text, "--json", "--mode", mode],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        if proc.returncode != 0:
            payload = {
                "execution_error": True,
                "error_type": "cli_error",
                "message": proc.stderr.strip()
                or f"rag-zero exited with status {proc.returncode}",
            }
        else:
            try:
                payload = json.loads(proc.stdout)
                if not isinstance(payload, dict):
                    raise ValueError("JSON response must be an object")
            except (json.JSONDecodeError, ValueError) as exc:
                payload = {
                    "execution_error": True,
                    "error_type": "invalid_json",
                    "message": str(exc),
                }
        state.metadata["rag_zero"] = payload
        state.output.completion = str(payload.get("text", ""))
        return state

    return solve


@scorer(metrics=[accuracy(), stderr()])
def rag_zero_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        payload = state.metadata.get("rag_zero", {})
        if payload.get("execution_error"):
            return Score(
                value=0.0,
                answer=state.output.completion,
                explanation=(
                    f"execution_error={payload.get('error_type')}; "
                    f"message={payload.get('message')}"
                ),
            )

        if state.metadata.get("tipo") == "sem_resposta":
            refused = bool(payload.get("refused"))
            return Score(
                value=1.0 if refused else 0.0,
                answer=state.output.completion,
                explanation=f"refused={refused}; reason={payload.get('reason')}",
            )

        expected = set(state.metadata.get("relevant_ids", []))
        citations = payload.get("citations", [])
        cited = {
            citation.get("numero_controle_pncp")
            for citation in citations
            if isinstance(citation, dict)
        }
        hit = bool(expected & cited)
        return Score(
            value=1.0 if hit else 0.0,
            answer=state.output.completion,
            explanation=f"esperado={sorted(expected)}; citado={sorted(cited)}",
        )

    return score


def _samples(golden: str) -> list[Sample]:
    data = yaml.safe_load(Path(golden).read_text(encoding="utf-8")) or []
    samples: list[Sample] = []
    for item in data:
        fontes = item.get("fontes_esperadas") or []
        samples.append(
            Sample(
                input=item["pergunta"],
                target=item.get("resposta_esperada") or "",
                metadata={
                    "id": item.get("id"),
                    "tipo": item.get("tipo"),
                    "subtipo": item.get("subtipo"),
                    "relevant_ids": [
                        fonte.get("numero_controle_pncp") for fonte in fontes
                    ],
                },
            )
        )
    return samples


@task
def rag_zero(golden: str = "evals/golden_set.yaml") -> Task:
    return Task(
        dataset=MemoryDataset(samples=_samples(golden)),
        solver=[rag_zero_solver()],
        scorer=rag_zero_scorer(),
    )
