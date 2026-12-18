"""CiteWright: question answering over papers, with every citation checked.

Modules, in the order a question passes through them:
    config      settings, read from the environment or .env
    guardrails  input checks, and a map of every other guardrail
    parsing     PDF or text -> sections -> parent and child chunks
    models      dense embedder, BM25 encoder and reranker
    store       the Qdrant collection and hybrid search
    ingest      adds, updates and removes papers in the index
    retrieve    hybrid search -> rerank -> parent passages
    sql_tool    questions about the paper list, answered with checked, read-only SQL
    llm         the language model client, with replies in a fixed format
    verify      checks each claim against the passages it cites
    web         optional web search, used only when the local sources are not enough
    graph       the workflow that connects all of the above
    api, mcp_server, ui    three ways to use it: HTTP, MCP tools and a web page
"""
