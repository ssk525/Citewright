"""The same retrieval as MCP tools, so any MCP client can search the papers.

MCP (Model Context Protocol) is a standard way to offer tools to AI applications. Once this server
is registered in an MCP client, the model in that client can call the three tools below.
The function names, type hints and docstrings become the tool names, inputs and descriptions
the client's model sees, so the docstrings are written for that model to read.

Run with `python -m citewright.mcp_server`.
"""

from mcp.server import MCPServer

from . import sql_tool
from .graph import ask
from .guardrails import check_question
from .retrieve import retrieve

server = MCPServer("citewright")


@server.tool()
def search_papers(query: str, limit: int = 5) -> list[dict]:
    """Find passages in the indexed papers by meaning and by exact terms."""
    # Kept between 1 and 20, so one call cannot request the whole index.
    return [p.as_dict() for p in retrieve(check_question(query), top_k=max(1, min(limit, 20)))]


@server.tool()
def query_papers_table(sql: str) -> list[dict]:
    """Run one SELECT over papers(name, arxiv_id, title, arxiv_year, task, backbone)."""
    # The same parser check and read-only connection as inside the workflow.
    return sql_tool.run(sql)


@server.tool()
def answer_question(question: str) -> dict:
    """Answer a question with citations. Claims the sources do not support are removed."""
    state = ask(question)
    return {
        "answer": state["answer"],
        # Map each [n] marker in the answer to a readable description of the passage.
        "sources": {
            i: f"{p.title}, {p.section} ({p.source})"
            for i, p in enumerate(state["passages"], start=1)
        },
    }


if __name__ == "__main__":
    server.run()  # talks to the client over standard input and output
