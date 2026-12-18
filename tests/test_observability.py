"""Tracing: every step of a question appears in one nested trace, and nothing when it is off.

Traces go to a recorder that stands in for the LangSmith service, so nothing is sent anywhere.
"""

import json

import httpx
from langsmith import Client
from langsmith.run_helpers import tracing_context

from citewright.graph import Draft, Grade, Plan, SubQuestion, build
from citewright.llm import LLM
from citewright.retrieve import Passage
from citewright.sql_tool import SQL
from citewright.verify import Claim, Verdict


class Recorder(Client):
    """A LangSmith client that keeps each run in memory instead of uploading it."""

    def __init__(self) -> None:
        # Never contacted: the two methods that would upload are replaced below.
        super().__init__(api_key="test", api_url="http://127.0.0.1:9", auto_batch_tracing=False)
        self.recorded: dict[str, dict] = {}

    def create_run(self, name, inputs, run_type, **kwargs):
        self.recorded[str(kwargs["id"])] = {
            "name": name,
            "type": run_type,
            "parent": str(kwargs.get("parent_run_id")),
        }

    def update_run(self, run_id, **kwargs):
        self.recorded[str(run_id)]["metadata"] = kwargs.get("extra", {}).get("metadata", {})

    def tree(self) -> set[tuple[str, str]]:
        """Each run as (its name, its parent's name)."""
        names = {run_id: run["name"] for run_id, run in self.recorded.items()}
        return {(run["name"], names.get(run["parent"], "ROOT")) for run in self.recorded.values()}


def test_every_step_is_traced_inside_one_run(fake_llm):
    llm = fake_llm(
        {
            "Plan": Plan(sub_questions=[SubQuestion(question="Which use a GAN?", source="table")]),
            "SQL": SQL(sql="SELECT name FROM papers WHERE task = 'video'"),
            "Grade": Grade(sufficient=True, better_query=""),
            "Draft": Draft(claims=[Claim(text="VRT is a video paper.", citations=[1])]),
            "Verdict": Verdict(reason="stated", supported=True),
        }
    )
    recorder = Recorder()
    with tracing_context(enabled=True, client=recorder, project_name="test"):
        build(llm, lambda q: []).invoke({"question": "q"}, config={"run_name": "answer_question"})
    assert {
        ("answer_question", "ROOT"),
        ("plan", "answer_question"),
        ("gather", "answer_question"),
        ("sql_tool", "gather"),  # the SQL lookup sits inside the step that ran it
        ("grade", "answer_question"),
        ("draft", "answer_question"),
        ("verify", "answer_question"),
        ("check_claim", "verify"),  # so does each claim check, despite running in a thread
    } <= recorder.tree()


def test_an_llm_call_records_its_model_and_tokens():
    def ollama(request: httpx.Request) -> httpx.Response:
        reply = {"reason": "stated", "supported": True}
        return httpx.Response(
            200,
            json={
                "message": {"content": json.dumps(reply)},
                "prompt_eval_count": 11,
                "eval_count": 4,
            },
        )

    llm = LLM()
    llm._http = httpx.Client(base_url="http://ollama", transport=httpx.MockTransport(ollama))
    recorder = Recorder()
    with tracing_context(enabled=True, client=recorder, project_name="test"):
        assert llm.ask("system", "user", Verdict).supported
    (run,) = recorder.recorded.values()
    assert run["type"] == "llm"
    assert run["metadata"]["ls_model_name"] == llm.model
    assert run["metadata"]["usage_metadata"] == {
        "input_tokens": 11,
        "output_tokens": 4,
        "total_tokens": 15,
    }


def test_nothing_is_recorded_when_tracing_is_off(fake_llm):
    llm = fake_llm(
        {
            "Plan": Plan(sub_questions=[SubQuestion(question="q", source="text")]),
            "Grade": Grade(sufficient=True, better_query=""),
            "Draft": Draft(claims=[]),
        }
    )
    passage = Passage("1", "T", "S", 1, "text", 1.0)
    recorder = Recorder()
    with tracing_context(enabled=False, client=recorder):
        build(llm, lambda q: [passage]).invoke({"question": "q"})
    assert recorder.recorded == {}
