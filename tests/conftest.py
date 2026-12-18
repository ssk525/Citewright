"""Shared test setup: a fake LLM, and settings that point at temporary files.

No test needs a GPU, a downloaded model, Ollama or the network.
"""

import os

# Never send traces from the tests, even if a developer's .env switches LangSmith on.
# Set before citewright is imported, because config.py copies .env into the environment.
os.environ["LANGSMITH_TRACING"] = "false"

import pytest  # noqa: E402

from citewright import config, sql_tool, store  # noqa: E402


class FakeLLM:
    """Replies are looked up by the type that was asked for; a list is used in order."""

    def __init__(self, replies: dict) -> None:
        self.replies = replies  # reply class name -> a fixed reply, a list, or a function
        self.asked: list[tuple[str, str]] = []  # every call, so a test can check what was sent

    def ask(self, system, user, reply):
        self.asked.append((reply.__name__, user))
        value = self.replies[reply.__name__]
        if callable(value):  # a function decides the reply from the prompt
            return value(user)
        return value.pop(0) if isinstance(value, list) else value


@pytest.fixture
def fake_llm():
    return FakeLLM


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    """Isolated settings: a temporary index, and no keys taken from the developer's machine."""
    # A two-row papers table, enough for the SQL tests.
    papers = tmp_path / "papers.csv"
    papers.write_text(
        "name,arxiv_id,title,arxiv_year,task,backbone\n"
        "SRCNN,1501.00092,Deep CNN SR,2014,image,CNN\n"
        "VRT,2201.12288,Video Restoration Transformer,2022,video,Transformer\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CITEWRIGHT_PAPERS_CSV", str(papers))
    monkeypatch.setenv("CITEWRIGHT_QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("CITEWRIGHT_QDRANT_URL", "")
    monkeypatch.setenv("CITEWRIGHT_TAVILY_API_KEY", "")
    monkeypatch.setenv("CITEWRIGHT_WEB_KEYLESS", "false")
    # Clear the shared objects, so each test starts from fresh settings and an empty index.
    caches = (config.get_settings, sql_tool._connection, store.get_client)
    for cache in caches:
        cache.cache_clear()
    yield config.get_settings()
    if store.get_client.cache_info().currsize:
        store.get_client().close()
    for cache in caches:
        cache.cache_clear()
