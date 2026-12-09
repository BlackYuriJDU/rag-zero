# Integrações do RAG Zero

Este diretório é **opcional**: nada aqui é importado pelo core nem pelo CI
principal. Cada adaptador depende de uma biblioteca externa e serve para levar o
RAG Zero a outro harness — ou para avaliar outro retriever com o golden set do
RAG Zero.

```
integrations/
├── frameworks/          # RAG Zero como retriever de LlamaIndex/Haystack/LangChain
├── inspect/             # task do Inspect AI (UK AISI)
├── promptfoo/           # regressão de respostas/citações no promptfoo
└── eval_harnesses/      # exportação para OpenAI Evals / lm-evaluation-harness
```

## Regra de ouro

O **core** continua sem dependências de framework. Os adaptadores são finos:
chamam `rag_zero.retrieval.search` ou `rag_zero.answer.answer_question` e
traduzem o resultado para o formato do harness. Se um adaptador quebrar por
mudança de versão de terceiro, o produto não quebra.

## Comandos úteis

```bash
# JSON estável para qualquer agente
uv run rag-zero ask "Quais contratações de merenda em Recife?" --json

# Servidor MCP (stdio)
uv sync --extra mcp
uv run rag-zero mcp

# Golden set em formato neutro
uv run rag-zero evals export --out evals/golden_set.jsonl

# Avaliar um retriever externo no mesmo golden set
uv run rag-zero evals run-external \
  --retriever integrations.frameworks.external_example:retriever \
  --golden evals/golden_set.yaml --k 10
```

Ver `docs/INTEGRACOES.md` para o guia completo.
