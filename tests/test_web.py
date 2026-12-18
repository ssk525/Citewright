"""Optional web search: off by default, keyed or keyless, and never fatal.

The Tavily service is replaced by a fake, so these tests make no network calls.
"""

import httpx
import pytest

from citewright import web
from citewright.graph import Draft, Grade, Plan, SubQuestion, build
from citewright.retrieve import Passage
from citewright.verify import Claim, Verdict

# A reply in the shape Tavily's documentation describes.
REPLY = {
    "results": [
        {
            "url": "https://example.org/esrgan",
            "title": "ESRGAN explained",
            "content": "ESRGAN replaces batch normalization with residual scaling.",
            "score": 0.9,
        }
    ]
}


class FakeTavily:
    """Stands in for httpx.post: records each request and returns a fixed reply."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.requests: list[dict] = []

    def __call__(self, url, headers, json, timeout):
        self.requests.append({"url": url, "headers": headers, "json": json})
        return httpx.Response(self.status, json=REPLY, request=httpx.Request("POST", url))


@pytest.fixture
def tavily(monkeypatch):
    fake = FakeTavily()
    monkeypatch.setattr(web.httpx, "post", fake)
    return fake


def test_off_unless_a_key_or_keyless_mode_is_set(settings, monkeypatch):
    assert not web.enabled()
    monkeypatch.setattr(settings, "web_keyless", True)
    assert web.enabled()


def test_key_is_sent_when_there_is_one(settings, monkeypatch, tavily):
    monkeypatch.setattr(settings, "tavily_api_key", "tvly-test")
    (passage,) = web.search("ESRGAN batch norm")
    assert tavily.requests[0]["headers"] == {"Authorization": "Bearer tvly-test"}
    assert (passage.source, passage.section) == ("https://example.org/esrgan", "web")


def test_keyless_mode_sends_no_key(settings, monkeypatch, tavily):
    monkeypatch.setattr(settings, "web_keyless", True)
    web.search("ESRGAN batch norm")
    assert tavily.requests[0]["headers"] == {"X-Tavily-Access-Mode": "keyless"}


@pytest.mark.parametrize("status", [401, 429, 500])
def test_a_failed_search_returns_nothing_instead_of_crashing(settings, monkeypatch, status):
    monkeypatch.setattr(web.httpx, "post", FakeTavily(status))
    monkeypatch.setattr(settings, "web_keyless", True)
    assert web.search("anything") == []


def test_workflow_uses_the_web_only_after_the_papers_fail(settings, monkeypatch, tavily, fake_llm):
    monkeypatch.setattr(settings, "web_keyless", True)
    weak = Passage("1", "Other", "Intro", 1, "Nothing useful here.", 0.1)
    llm = fake_llm(
        {
            "Plan": Plan(sub_questions=[SubQuestion(question="q", source="text")]),
            # The papers never answer, so the one rewrite is used and then the web is tried.
            "Grade": Grade(sufficient=False, better_query="another"),
            "Draft": Draft(claims=[Claim(text="ESRGAN uses residual scaling.", citations=[1])]),
            "Verdict": Verdict(reason="stated", supported=True),
        }
    )
    state = build(llm, lambda q: [weak]).invoke({"question": "q"})
    assert len(tavily.requests) == 1  # one search, for the one failed sub-question
    assert state["passages"][0].source == "https://example.org/esrgan"
    assert state["answer"] == "ESRGAN uses residual scaling. [1]"
