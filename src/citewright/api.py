"""HTTP service: `uvicorn citewright.api:app`.

Endpoints:
- POST /ask      the full workflow: a checked, cited answer
- POST /search   retrieval only: the top passages for a query, with no LLM
- GET  /health   whether the index exists, and how many chunks it holds

Interactive documentation is generated at /docs once the server is running.
"""

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import store, web
from .config import get_settings
from .graph import ask
from .guardrails import MAX_QUESTION_CHARS, MIN_QUESTION_CHARS, InvalidQuestion
from .retrieve import NotIndexed, retrieve
from .verify import CheckedClaim

app = FastAPI(title="CiteWright")


# 503 "service unavailable": the request was fine, but something the service needs is missing.
@app.exception_handler(NotIndexed)
def not_indexed(request: Request, error: NotIndexed) -> JSONResponse:
    return JSONResponse({"detail": str(error)}, status_code=503)


@app.exception_handler(httpx.HTTPError)
def model_unavailable(request: Request, error: httpx.HTTPError) -> JSONResponse:
    # The details go to the server log only: they can hold internal addresses.
    print(f"language model request failed: {error}")
    return JSONResponse({"detail": "The language model is not available."}, status_code=503)


# --- Request and response formats. FastAPI validates them and lists them in /docs. ---


class Question(BaseModel):
    # Length limits reject empty and absurdly long input with a 422 error before any work.
    question: str = Field(min_length=MIN_QUESTION_CHARS, max_length=MAX_QUESTION_CHARS)


class Source(BaseModel):
    """A passage cited by the answer. `number` matches the [n] markers in the answer text."""

    number: int
    source: str
    title: str
    section: str
    page: int
    text: str


class Answer(BaseModel):
    answer: str
    sources: list[Source]  # only the passages that a supported claim cites
    claims: list[CheckedClaim]  # every drafted claim, including the removed ones and why
    timings: dict[str, float]  # seconds per step
    blocked_sources: list[str]  # sources of passages dropped as possible prompt injection


# Plain `def` endpoints: FastAPI runs them in threads, so slow model calls do not block others.
@app.post("/ask")
def ask_endpoint(body: Question) -> Answer:
    try:
        state = ask(body.question)
    except InvalidQuestion as error:
        # For example "   a   ": long enough before spaces are removed, too short after.
        raise HTTPException(422, str(error)) from error
    # The passage numbers cited by the claims that passed verification.
    cited = {n for c in state["checked"] if c.supported for n in c.citations}
    sources = [
        # Copy the passage fields, leaving out the internal search score.
        Source(number=i, **{k: v for k, v in p.as_dict().items() if k != "score"})
        for i, p in enumerate(state["passages"], start=1)
        if i in cited
    ]
    return Answer(
        answer=state["answer"],
        sources=sources,
        claims=state["checked"],
        timings=state["timings"],
        blocked_sources=[p.source for p in state.get("blocked", [])],
    )


@app.post("/search")
def search_endpoint(body: Question) -> list[dict]:
    return [p.as_dict() for p in retrieve(body.question)]


@app.get("/health")
def health() -> dict:
    client, name = store.get_client(), get_settings().collection
    if not client.collection_exists(name):
        # 503 "service unavailable": the server runs, but there is nothing to search yet.
        raise HTTPException(503, "nothing is indexed")
    # web_search tells a client whether unanswered parts can fall back to the web.
    return {"status": "ok", "chunks": client.count(name).count, "web_search": web.enabled()}
