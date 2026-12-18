"""One small LLM client: plain text in, validated Pydantic object out.

Every step of the workflow (plan, grade, draft, verify) asks the model for a reply in a fixed
shape, described by a Pydantic class. The JSON schema of that class is sent with the request, so
the model is constrained to produce exactly those fields, and the reply is then validated.
This replaces fragile "please answer in JSON" prompts and hand-written parsing.
"""

import threading
from typing import TypeVar

import httpx
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree
from pydantic import BaseModel, ValidationError

from .config import get_settings, shared

# Lets `ask` say "the reply has the same type as the class you passed in".
T = TypeVar("T", bound=BaseModel)


class LLM:
    """Talks to Ollama or to any OpenAI-compatible server, and counts calls and tokens."""

    def __init__(self, model: str | None = None) -> None:
        s = get_settings()
        # A model name can be passed in, so the evaluation can use a larger model as the judge.
        self.model = model or s.llm_model
        self.provider = s.llm_provider
        self.context_tokens = s.llm_context_tokens
        # Hosted APIs need a key; a local Ollama server does not.
        headers = {"Authorization": f"Bearer {s.llm_api_key}"} if s.llm_api_key else {}
        # One HTTP client reuses connections. Long timeout: a small GPU can take a while.
        self._http = httpx.Client(base_url=s.llm_base_url, headers=headers, timeout=300)
        # Several threads call the model at once, so the counters below are updated under a lock.
        self._lock = threading.Lock()
        self.calls = 0  # number of requests made, reported by the evaluation
        self.tokens = 0  # tokens read and written, reported by the evaluation

    # Traced as an "llm" step when LangSmith is on (see observability in the README): the prompt,
    # the reply, the time taken and the tokens are recorded. Only the two messages are logged,
    # not the long reply schema.
    @traceable(
        run_type="llm",
        name="llm",
        process_inputs=lambda inputs: {"system": inputs["system"], "user": inputs["user"]},
    )
    def _send(self, system: str, user: str, schema: dict) -> str:
        """Send one request and return the raw text of the reply."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        if self.provider == "ollama":
            # Ollama's own API is used because its OpenAI-compatible one cannot set num_ctx,
            # and a prompt over the default context is cut without an error.
            response = self._http.post(
                "/api/chat",
                json={
                    "model": self.model,
                    "messages": messages,
                    "format": schema,  # the reply must match this JSON schema
                    "think": False,  # skip the model's slow hidden reasoning step
                    "stream": False,  # wait for the whole reply instead of reading it in pieces
                    # Temperature 0 and a fixed seed make the same input give the same output,
                    # which keeps the evaluation repeatable.
                    "options": {"temperature": 0, "num_ctx": self.context_tokens, "seed": 0},
                },
            )
            response.raise_for_status()  # turn an HTTP error into a Python exception
            body = response.json()
            text = body["message"]["content"]
            # Tokens read (the prompt) and written (the reply), as Ollama reports them.
            read, written = body.get("prompt_eval_count", 0), body.get("eval_count", 0)
        else:
            # The standard chat completions format used by OpenAI and many compatible servers.
            response = self._http.post(
                "chat/completions",
                json={
                    "model": self.model,
                    "messages": messages,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": "reply", "schema": schema},
                    },
                },
            )
            response.raise_for_status()
            body = response.json()
            text = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            read, written = usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)
        with self._lock:
            self.calls += 1
            self.tokens += read + written
        # When tracing is on, attach the model name and token counts to this step's trace,
        # so LangSmith can show the tokens (and cost, for priced models) of every call.
        run = get_current_run_tree()
        if run is not None:
            run.add_metadata({"ls_provider": self.provider, "ls_model_name": self.model})
            run.set(
                usage_metadata={
                    "input_tokens": read,
                    "output_tokens": written,
                    "total_tokens": read + written,
                }
            )
        return text

    def ask(self, system: str, user: str, reply: type[T]) -> T:
        """Ask the model and return its reply as an instance of the `reply` class.

        Args:
            system: the instructions for this step.
            user: the input for this step, such as the question and the passages.
            reply: the Pydantic class the answer must fit.
        """
        schema = reply.model_json_schema()
        text = self._send(system, user, schema)
        try:
            return reply.model_validate_json(text)
        except ValidationError as error:
            # Small models occasionally break the format. Show the model its error and ask once
            # more; if the second reply is also invalid, the error reaches the caller.
            retry = f"{user}\n\nYour last reply was not valid: {error}\nReply again as valid JSON."
            return reply.model_validate_json(self._send(system, retry, schema))


@shared
def get_llm() -> LLM:
    """The one LLM client the whole process shares."""
    return LLM()
