"""Settings for the whole project, and a small helper for sharing expensive objects.

Every value in `Settings` has a sensible default, so the project runs with no configuration.
Any value can be changed without touching the code, by setting an environment variable or a line
in a `.env` file, for example `CITEWRIGHT_LLM_MODEL=qwen3:8b`.
"""

import threading
from collections.abc import Callable
from functools import lru_cache, wraps
from pathlib import Path
from typing import TypeVar

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# LangSmith reads its own settings (LANGSMITH_TRACING, LANGSMITH_API_KEY, LANGSMITH_PROJECT) from
# the process environment, not through Settings below. Copy any of them written in .env into the
# environment; variables that are already set keep their values.
load_dotenv(".env", override=False)

# A placeholder for "whatever type the wrapped function returns", used in the type hints below.
T = TypeVar("T")


def shared(function: Callable[..., T]) -> Callable[..., T]:
    """Cache one result per set of arguments, built once even when threads ask together.

    Used for anything slow to create that the whole process should reuse: the settings, the
    models, the database client and the compiled workflow.

    `lru_cache` alone lets two threads both run the function the first time, which would load a
    model twice or open the same database folder twice.
    """
    # The cache stores the result; the lock makes sure only one thread can fill it at a time.
    cached = lru_cache(maxsize=None)(function)
    lock = threading.RLock()

    @wraps(function)  # keep the original function's name and docstring
    def call(*args):
        with lock:
            return cached(*args)

    # Expose the cache controls, so tests can reset a cached object between runs.
    call.cache_clear = cached.cache_clear
    call.cache_info = cached.cache_info
    return call


class Settings(BaseSettings):
    """Every field can be set as CITEWRIGHT_<NAME> in the environment or in .env."""

    # Read CITEWRIGHT_* variables and the .env file; ignore any other variables found there.
    model_config = SettingsConfigDict(env_prefix="CITEWRIGHT_", env_file=".env", extra="ignore")

    # --- Language model (plans, grades, drafts and checks the answer) ---
    # "ollama" uses Ollama's own API; "openai" works with any OpenAI-compatible server.
    llm_provider: str = "ollama"
    llm_model: str = "qwen3.5:4b"
    llm_base_url: str = "http://localhost:11434"
    llm_api_key: str = ""  # only needed for hosted APIs
    llm_context_tokens: int = 16384  # how much text the model may read in one call

    # --- Retrieval models (find and order the passages) ---
    dense_model: str = "Qwen/Qwen3-Embedding-0.6B"  # turns text into a meaning vector
    sparse_model: str = "Qdrant/bm25"  # keyword weights, for exact terms such as "RRDB"
    rerank_model: str = "BAAI/bge-reranker-v2-m3"  # empty turns reranking off
    device: str = ""  # empty means CUDA when available, else CPU

    # --- Vector store ---
    # With no URL, Qdrant runs inside this process and saves its files to qdrant_path.
    qdrant_url: str = ""
    qdrant_path: str = ".qdrant"
    collection: str = "papers"

    # --- Chunking, in characters ---
    parent_chars: int = 2000  # the passage the LLM reads
    child_chars: int = 500  # the smaller piece that is searched

    # --- Retrieval depth ---
    # Candidates from each retriever, then candidates sent to the reranker, then passages kept.
    prefetch: int = 50
    rerank_candidates: int = 30
    top_k: int = 5

    # --- Workflow ---
    max_rewrites: int = 1  # how many times weak evidence may trigger a new search
    # Optional web search, used only when the papers and the table are not enough.
    # Off unless a Tavily key is set or keyless mode is switched on (see web.py).
    tavily_api_key: str = ""
    web_keyless: bool = False  # Tavily without a key: free but rate-limited, for trying it out

    # --- Data locations ---
    corpus_dir: Path = Path("data/corpus")  # the papers to index
    papers_csv: Path = Path("data/papers.csv")  # name, title, year, task and backbone per paper


@shared
def get_settings() -> Settings:
    """Read the settings once and return the same object on every later call."""
    return Settings()
