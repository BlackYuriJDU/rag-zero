"""Servidor MCP (stdio) do RAG Zero.

Expõe as mesmas capacidades da CLI para qualquer harness compatível com Model
Context Protocol: Claude Code, Codex, Cursor, OpenCode, Windsurf etc.

Instalação do extra::

    uv sync --extra mcp
    uv run rag-zero mcp
"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from rag_zero import mcp_tools

mcp = FastMCP("rag-zero")


@mcp.tool()
def status_corpus() -> dict:
    """Informa tamanho, janela temporal, UFs e modalidades do corpus indexado."""
    return mcp_tools.status_corpus()


@mcp.tool()
def buscar_contratacoes(query: str, k: int = 10, mode: str = "bm25") -> dict:
    """Busca contratações públicas no corpus PNCP.

    Use para listar oportunidades por tema. Retorna IDs, objetos, valores,
    município/UF e links. Não inventa IDs: se a lista vier vazia, diga isso.
    """
    return mcp_tools.buscar(query, k=k, mode=mode)


@mcp.tool()
def responder(pergunta: str, k: int = 8, mode: str = "bm25") -> dict:
    """Responde uma pergunta com citações verificáveis ou recusa explícita.

    Se ``refused`` for true, relate o motivo (``reason``) e não apresente uma
    resposta como se fosse fundamentada.
    """
    return mcp_tools.responder(pergunta, k=k, mode=mode)


@mcp.tool()
def obter_contratacao(numero_controle_pncp: str) -> dict | None:
    """Retorna a ficha estruturada de uma contratação pelo ID PNCP."""
    return mcp_tools.obter_contratacao(numero_controle_pncp)


def main() -> None:
    mcp.run(transport="stdio")
