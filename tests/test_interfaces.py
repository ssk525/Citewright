"""The HTTP and MCP layers, with the workflow replaced by a fixed result."""

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient
from mcp import Client
from streamlit.testing.v1 import AppTest

from citewright import api, graph, mcp_server
from citewright.retrieve import NotIndexed, Passage
from citewright.verify import CheckedClaim

# A finished workflow result: one supported claim citing passage 2, one removed claim.
STATE = {
    "answer": "ESRGAN uses RRDB. [2]",
    "passages": [
        Passage("1", "SRGAN", "Method", 2, "unused", 0.2),
        Passage("2", "ESRGAN", "Method", 3, "ESRGAN uses RRDB.", 0.9),
    ],
    "checked": [
        CheckedClaim(text="ESRGAN uses RRDB.", citations=[2], supported=True, reason="stated"),
        CheckedClaim(text="It won a prize.", citations=[1], supported=False, reason="absent"),
    ],
    "timings": {"plan": 0.1},
}


@pytest.fixture(autouse=True)
def fixed_result(monkeypatch):
    monkeypatch.setattr(api, "ask", lambda q: STATE)
    monkeypatch.setattr(mcp_server, "ask", lambda q: STATE)


def test_ask_returns_only_the_sources_that_support_the_answer():
    body = TestClient(api.app).post("/ask", json={"question": "What block?"}).json()
    assert body["answer"] == STATE["answer"]
    assert [(s["number"], s["source"]) for s in body["sources"]] == [(2, "2")]
    assert [c["supported"] for c in body["claims"]] == [True, False]
    assert body["blocked_sources"] == []


def test_bad_input_and_empty_index():
    client = TestClient(api.app)
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.get("/health").status_code == 503


def test_a_missing_index_or_model_is_503_not_500(monkeypatch):
    client = TestClient(api.app)
    assert client.post("/search", json={"question": "What block?"}).status_code == 503

    def no_model(question):
        raise httpx.ConnectError("connection refused at 10.0.0.5")

    monkeypatch.setattr(api, "ask", no_model)
    response = client.post("/ask", json={"question": "What block?"})
    assert response.status_code == 503
    assert "10.0.0.5" not in response.text


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (NotIndexed("Nothing is indexed yet."), "Nothing is indexed yet."),
        (httpx.ConnectError("refused"), "The language model did not answer"),
    ],
)
def test_web_page_explains_what_is_missing(monkeypatch, error, message):
    class BrokenGraph:
        def stream(self, state, stream_mode, config=None):
            raise error
            yield

    monkeypatch.setattr(graph, "get_graph", BrokenGraph)
    page = AppTest.from_file("../src/citewright/ui.py").run()
    page.text_input[0].input("What block?")
    page.button[0].click().run()
    assert not page.exception
    assert message in page.error[0].value


def test_mcp_tools():
    async def run():
        async with Client(mcp_server.server) as client:
            names = {t.name for t in (await client.list_tools()).tools}
            rows = await client.call_tool(
                "query_papers_table", {"sql": "SELECT name FROM papers WHERE task = 'video'"}
            )
            bad = await client.call_tool("query_papers_table", {"sql": "DROP TABLE papers"})
            return names, rows, bad

    # A real MCP client talks to the server in memory.
    names, rows, bad = asyncio.run(run())
    assert names == {"search_papers", "query_papers_table", "answer_question"}
    assert "VRT" in str(rows.content)
    assert bad.is_error


def test_web_page_shows_the_answer_and_what_was_removed(monkeypatch):
    class FakeGraph:
        def stream(self, state, stream_mode, config=None):
            task = {"source": "text", "query": "What block?", "sufficient": False}
            yield {"plan": {"tasks": [task]}}
            yield {"verify": STATE}

    monkeypatch.setattr(graph, "get_graph", FakeGraph)
    # Run the real page script headless, type a question and press Ask.
    page = AppTest.from_file("../src/citewright/ui.py").run()
    page.text_input[0].input("What block?")
    page.button[0].click().run()
    assert not page.exception
    assert STATE["answer"] in [m.value for m in page.markdown]
    # Web search is off in the tests, so the page says how to turn it on, in the sidebar and
    # again under the answer, because one part of the question was not answered.
    assert "Web search is not available" in page.sidebar.info[0].value
    assert "1 part(s) of the question were not found" in page.warning[0].value
    assert [e.label for e in page.expander] == [
        "Removed 1 unsupported claim(s)",
        "[2] ESRGAN, Method",
    ]
