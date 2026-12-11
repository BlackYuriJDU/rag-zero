# Inspect AI

A task mede **ponta a ponta** o RAG Zero: citação correta em perguntas answerable
e recusa correta em perguntas sem resposta. O solver chama a CLI em subprocesso,
então o modelo do Inspect (`--model mockllm/model`) não influencia o resultado.

## Rodar

```bash
pip install inspect-ai pyyaml
uv sync --inexact   # --inexact mantém o inspect-ai instalado
uv run rag-zero ingest --uf PE --dias 90 --modalidade 6

# O console script rag-zero precisa estar no PATH do subprocesso.
uv run inspect eval integrations/inspect/rag_zero_task.py@rag_zero \
  --model mockllm/model
```

O solver usa o modo BM25 por padrão, que não precisa de embeddings. Para avaliar
os modos `dense` ou `hybrid`, instale o extra, gere os embeddings e escolha o modo
com `RAG_ZERO_MODE`:

```bash
uv sync --inexact --extra dense   # --inexact mantém o inspect-ai instalado
uv run rag-zero index
RAG_ZERO_MODE=hybrid uv run inspect eval integrations/inspect/rag_zero_task.py@rag_zero \
  --model mockllm/model
```

Se a CLI não estiver no PATH:

```bash
RAG_ZERO_CMD="uv run rag-zero" \
  uv run inspect eval integrations/inspect/rag_zero_task.py@rag_zero \
  --model mockllm/model
```

## O que ele mede

- `tipo=sem_resposta`: acerto se `refused=true`.
- `tipo=retrieval`/`estrutural`: acerto se alguma citação estiver em
  `fontes_esperadas`.

Para métricas de ranking (recall/MRR) use `rag-zero evals run-external`; o Inspect
é a camada de regressão ponta a ponta, não o substituto do runner determinístico.

## Limite

`subprocess.run` bloqueia o loop assíncrono. Para um eval grande, troque por
`asyncio.create_subprocess_exec` ou por uma chamada HTTP a uma API do RAG Zero.
