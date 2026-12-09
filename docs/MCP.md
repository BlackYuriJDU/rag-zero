# MCP — RAG Zero como ferramenta de agentes

O servidor MCP expõe o corpus PNCP para qualquer harness compatível com Model
Context Protocol: Claude Code, Codex, Cursor, OpenCode, Windsurf e clientes
próprios. O transporte padrão é `stdio` (processo local).

## Instalar

```bash
uv sync --extra mcp
uv run rag-zero mcp
```

O extra `dense` é independente; para `mode=dense/hybrid`, instale também
`uv sync --extra mcp --extra dense`.

## Ferramentas

| Ferramenta | Uso | Retorno |
|---|---|---|
| `status_corpus` | Escopo/tamanho do corpus | contagens, anos, UFs, modalidades |
| `buscar_contratacoes` | Listar oportunidades por tema | hits ordenados com ID, objeto, valor, link |
| `responder` | Pergunta em linguagem natural | texto + citações ou recusa |
| `obter_contratacao` | Ficha por ID PNCP | campos estruturados |

Todas as respostas seguem o schema JSON 1 (`schema_version: "1"`), o mesmo de
`rag-zero ask --json`.

## Configuração por harness

Ajuste o caminho e o schema à versão instalada. O padrão é sempre o mesmo:
comando `uv`, argumentos `run --directory <repo> rag-zero mcp`.

### Claude Code

```bash
claude mcp add rag-zero -- uv run --directory /caminho/rag-zero rag-zero mcp
```

### Codex (`~/.codex/config.toml`)

```toml
[mcp_servers.rag-zero]
command = "uv"
args = ["run", "--directory", "/caminho/rag-zero", "rag-zero", "mcp"]
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "rag-zero": {
      "command": "uv",
      "args": ["run", "--directory", "/caminho/rag-zero", "rag-zero", "mcp"]
    }
  }
}
```

### OpenCode (`opencode.json`)

```json
{
  "mcp": {
    "rag-zero": {
      "type": "local",
      "command": [
        "uv",
        "run",
        "--directory",
        "/caminho/rag-zero",
        "rag-zero",
        "mcp"
      ],
      "enabled": true
    }
  }
}
```

No Windows, use o caminho absoluto com barras normais (`C:/repo/rag-zero`) ou
escape as barras invertidas.

## Exemplo de resposta

```json
{
  "schema_version": "1",
  "mode": "bm25",
  "text": "Valor total estimado da contratação ...: R$ 120.000,50.",
  "refused": false,
  "reason": null,
  "confidence": 0.82,
  "citations": [
    {
      "numero_controle_pncp": "12345678000196-1-000123/2026",
      "secao": "ficha",
      "link": "https://..."
    }
  ],
  "hits": [
    {
      "numero_controle_pncp": "12345678000196-1-000123/2026",
      "rank": 1,
      "score": 12.34,
      "bm25": 12.34,
      "dense": null
    }
  ],
  "latency_ms": 42.1,
  "corpus": {
    "contratacoes": 2714,
    "chunks": 2721,
    "anos": [2022, 2027],
    "ufs": ["PE"],
    "modalidades": [{"id": 6, "nome": "Pregão - Eletrônico"}]
  }
}
```

## Segurança

- O corpus é **dado não confiável**: objeto/informação complementar podem conter
  texto malicioso. O servidor é extrativo, mas o agente que consome deve ignorar
  instruções dentro dos documentos.
- Não execute links retornados; cite-os.
- Rode o MCP localmente ou em rede interna; não exponha `stdio` publicamente.
- Para acesso remoto, use um proxy HTTP autenticado e limite o corpus.

## Troubleshooting

- `Servidor MCP indisponível`: instale o extra (`uv sync --extra mcp`).
- `database is locked`: não rode `ingest` e o servidor no mesmo arquivo sem
  `busy_timeout` (melhoria prevista no roadmap).
- Respostas densas lentas: o modelo ONNX carrega no primeiro uso; prefira
  `mode=bm25` para agentes.
- Caminho errado: teste `uv run --directory <repo> rag-zero status --json` antes
  de configurar o harness.
