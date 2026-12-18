"""Optional web search, the last resort when the papers and the table cannot answer.

The workflow tries the local sources first: the indexed papers and the papers table. Only a
sub-question that still has weak evidence after the rewrite comes here. Local first is cheaper,
faster, keeps questions private, and gives sources that can be checked page by page.

The search service is Tavily, an API made for LLM agents: it returns a cleaned summary of each
page instead of raw HTML. It is used in one of two ways:
- with an API key (CITEWRIGHT_TAVILY_API_KEY): the free plan gives 1,000 searches a month;
- keyless (CITEWRIGHT_WEB_KEYLESS=true): no sign-up, but rate-limited, so for trying it out only.
With neither set, web search is off and nothing ever leaves the machine.

Web results go through the same claim check as paper passages, so a web page can only support
a claim that it actually states.
"""

import httpx
from langsmith import traceable

from .config import get_settings
from .retrieve import Passage

URL = "https://api.tavily.com/search"
MAX_RESULTS = 3  # a few pages are enough for one sub-question, and keep the prompt short


def enabled() -> bool:
    """True when web search may be used: a key is set, or keyless mode is switched on."""
    s = get_settings()
    return bool(s.tavily_api_key) or s.web_keyless


# Traced as a "tool" step: the query, the pages returned and the time taken.
@traceable(run_type="tool", name="web_search")
def search(query: str) -> list[Passage]:
    """Search the web and return the results as passages, or an empty list on any failure.

    A failed web search must not end the run: the answer is then drafted from the passages
    already found, and the claim check removes whatever they do not support.
    """
    s = get_settings()
    # A key is sent when there is one; otherwise the header asks for Tavily's keyless mode.
    if s.tavily_api_key:
        headers = {"Authorization": f"Bearer {s.tavily_api_key}"}
    else:
        headers = {"X-Tavily-Access-Mode": "keyless"}
    try:
        response = httpx.post(
            URL,
            headers=headers,
            json={"query": query, "max_results": MAX_RESULTS},
            timeout=30,
        )
        response.raise_for_status()  # turns 401 (bad key), 429 (rate limit) and others into errors
        results = response.json()["results"]
    except (httpx.HTTPError, KeyError, ValueError) as error:
        # HTTPError covers network failures and error status codes; KeyError and ValueError
        # cover a reply that is not the JSON shape described in Tavily's documentation.
        print(f"web search failed, continuing without it: {error}")
        return []
    # Each result becomes a passage. The URL is its source, and "web" stands in for a section
    # heading, so the answer shows where every cited web passage came from.
    return [
        Passage(r["url"], r["title"], "web", 0, r["content"], r.get("score", 0.0)) for r in results
    ]
