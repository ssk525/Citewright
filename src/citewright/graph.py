"""The workflow: plan, retrieve, grade, rewrite what failed, draft, verify.

The steps are nodes of a LangGraph state graph. Each node reads the shared state and returns
only the fields it changed; LangGraph merges them in and decides which node runs next.

    plan -> gather -> grade -> (route) -> draft -> verify -> end

After grading, `route` picks the next step:
- every sub-question has enough evidence          -> draft
- some do not, and a rewrite is still allowed     -> rewrite -> gather (search again)
- some do not, no rewrite left, web search is on  -> web -> draft
- some do not, no rewrite left, web search is off -> draft (verify may then abstain)

This is corrective RAG: when the evidence for a sub-question is weak, the fix is a better search
for that sub-question only, not a reworded answer from the same weak evidence.
"""

import time
from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langsmith.utils import ContextThreadPoolExecutor
from pydantic import BaseModel, Field

from . import sql_tool
from . import web as web_search  # renamed so it is not confused with the web() step
from .config import get_settings, shared
from .guardrails import check_question, looks_like_injection
from .llm import LLM, get_llm
from .retrieve import Passage, retrieve
from .verify import CheckedClaim, Claim, check_claims

# The answer when no claim survives verification: an honest "not found" instead of a guess.
ABSTAIN = "I could not find support for an answer in the indexed sources."


# --- Reply formats: the exact shape the LLM must answer in at each step ---


class SubQuestion(BaseModel):
    question: str
    source: Literal["text", "table"]  # search the papers' text, or query the papers table


class Plan(BaseModel):
    sub_questions: list[SubQuestion] = Field(min_length=1, max_length=4)


class Grade(BaseModel):
    sufficient: bool
    better_query: str = Field(description="A different search query, or empty if sufficient")


class Draft(BaseModel):
    claims: list[Claim] = Field(description="Empty if the passages do not answer the question")


# --- State: the data that flows through the graph ---


class Task(TypedDict):
    """One sub-question and everything found for it so far."""

    question: str
    source: str  # "text" or "table"
    query: str  # the search query; starts as the question and may be rewritten
    passages: list[Passage]
    sufficient: bool  # True once the grader says the passages answer the sub-question


class State(TypedDict, total=False):
    """The whole state. total=False: fields are filled in as the steps run."""

    question: str  # the user's question
    tasks: list[Task]
    rewrites: int  # how many times the searches have been rewritten
    passages: list[Passage]  # all distinct passages, numbered from 1 in this order
    claims: list[Claim]  # the draft answer
    checked: list[CheckedClaim]  # each claim with its verdict
    answer: str  # the final text shown to the user
    timings: dict[str, float]  # seconds spent in each step
    blocked: list[Passage]  # passages dropped by the prompt-injection guardrail


# --- Instructions for each LLM step ---

PLAN_SYSTEM = f"""Split a question about research papers into as few sub-questions as possible.
A question about one thing needs exactly one sub-question. A comparison needs one per item.
Each must make sense alone, so name the paper or method in it.
Choose a source for each:
- text: how a method works, its results, reasons, anything found by reading a paper
- table: listing, counting or filtering papers by {sql_tool.SCHEMA}"""

GRADE_SYSTEM = """Decide whether the passages contain the information needed to answer the question.
If they do not, write a better search query: use the terms a paper would use, expand or add
acronyms, and name the specific mechanism, dataset or metric. Do not repeat the old query."""

DRAFT_SYSTEM = """Answer the question using only the numbered passages.
Write the answer as a list of claims, each one sentence, in reading order.
Give every claim the numbers of the passages that state it.
Copy figures and names exactly. If the passages do not answer the question, return no claims."""


def _format(passages: list[Passage]) -> str:
    """Number the passages [1], [2], ... with their title and section, for a prompt."""
    return "\n\n".join(
        f"[{i}] {p.title}, {p.section}\n{p.text}" for i, p in enumerate(passages, start=1)
    )


class Workflow:
    """The steps of the graph. Each public method below is one node."""

    def __init__(self, llm: LLM, retriever=retrieve) -> None:
        # Both can be replaced, so tests run with a fake LLM and a fake search.
        self.llm = llm
        self.retriever = retriever

    # --- Node: plan ---

    def plan(self, state: State) -> State:
        """Split the question into 1 to 4 sub-questions, each with a source."""
        plan = self.llm.ask(PLAN_SYSTEM, state["question"], Plan)
        if len(plan.sub_questions) == 1:
            # Nothing was split, so keep the user's words: a paraphrase can lose "how many".
            plan.sub_questions[0].question = state["question"]
        tasks = [
            Task(
                question=q.question,
                source=q.source,
                query=q.question,
                passages=[],
                sufficient=False,
            )
            for q in plan.sub_questions
        ]
        return {"tasks": tasks, "rewrites": 0}

    # --- Node: gather (find evidence for every sub-question) ---

    def _run_task(self, task: Task) -> Task:
        """Find evidence for one sub-question, from the table or from the text."""
        if task["sufficient"]:  # already answered in an earlier round: nothing to do
            return task
        if task["source"] == "table":
            try:
                sql, rows = sql_tool.answer(task["question"], self.llm)
            except Exception as error:  # a bad generated query must not end the run
                print(f"table lookup failed, searching the text instead: {error}")
                rows = []
            if rows:
                # Turn the rows into one passage, e.g. "name: VRT, arxiv_year: 2022".
                # The SQL is kept as the "section", so the answer can show how it was found.
                text = "\n".join(", ".join(f"{k}: {v}" for k, v in r.items()) for r in rows)
                passage = Passage("papers table", "Papers table", sql, 0, text, 1.0)
                return {**task, "passages": [passage], "sufficient": True}
            # No rows, or the query was refused: fall back to searching the text.
            task = {**task, "source": "text"}
        found = self.retriever(task["query"])
        # Keep what earlier queries found: a rewrite may drift away from a useful passage.
        known = {p.text for p in found}
        return {**task, "passages": found + [p for p in task["passages"] if p.text not in known]}

    # --- Node: grade (is the evidence enough?) ---

    def _grade_task(self, task: Task) -> Task:
        """Ask the LLM whether the passages answer the sub-question, and for a better query."""
        if task["sufficient"]:
            return task
        grade = self.llm.ask(
            GRADE_SYSTEM,
            f"Question: {task['question']}\nOld query: {task['query']}\n\n"
            f"Passages:\n{_format(task['passages'])}",
            Grade,
        )
        # Use the new query on the next search; keep the old one if the LLM gave none.
        query = grade.better_query.strip() or task["query"]
        return {**task, "sufficient": grade.sufficient, "query": query}

    def _each(self, function, tasks: list[Task]) -> list[Task]:
        """Run `function` on every task at the same time, keeping their order."""
        # This pool copies the tracing context into each thread, so the work done for each
        # sub-question appears inside the current step of the trace.
        with ContextThreadPoolExecutor(max_workers=4) as pool:
            return list(pool.map(function, tasks))

    def gather(self, state: State) -> State:
        return {"tasks": self._each(self._run_task, state["tasks"])}

    def grade(self, state: State) -> State:
        return {"tasks": self._each(self._grade_task, state["tasks"])}

    # --- Decision after grading: where to go next ---

    def route(self, state: State) -> str:
        """Return the name of the next node."""
        if all(t["sufficient"] for t in state["tasks"]):
            return "draft"  # every sub-question has its evidence
        if state["rewrites"] < get_settings().max_rewrites:
            return "rewrite"  # try once more with the better queries
        # Out of rewrites: search the web if it is switched on, else answer from what was found.
        return "web" if web_search.enabled() else "draft"

    # --- Node: rewrite ---

    def rewrite(self, state: State) -> State:
        # The new queries were written while grading; this step only counts the attempt.
        return {"rewrites": state["rewrites"] + 1}

    # --- Node: web (optional) ---

    def web(self, state: State) -> State:
        """Add web results to the sub-questions that are still not answered."""

        def search(task: Task) -> Task:
            if task["sufficient"]:
                return task
            # Web results go first; the passages already found are kept after them.
            return {**task, "passages": web_search.search(task["question"]) + task["passages"]}

        return {"tasks": self._each(search, state["tasks"])}

    # --- Node: draft ---

    def draft(self, state: State) -> State:
        """Write the answer as a list of claims, each citing passage numbers."""
        # Merge the passages of all sub-questions, removing duplicates and keeping their order.
        unique: dict[str, Passage] = {}
        for task in state["tasks"]:
            for p in task["passages"]:
                unique.setdefault(p.text, p)
        # Guardrail: drop passages that read like orders to the model (prompt injection) before
        # the model reads them. They are kept in the state, so the page can show what was dropped.
        passages: list[Passage] = []
        blocked: list[Passage] = []
        for p in unique.values():
            # The title is scanned too: it goes into the prompt, and a web page chooses its own.
            phrase = looks_like_injection(f"{p.title}\n{p.section}\n{p.text}")
            if phrase:
                print(f"dropped a passage from {p.source}: it contains {phrase!r}")
                blocked.append(p)
            else:
                passages.append(p)
        draft = self.llm.ask(
            DRAFT_SYSTEM,
            f"Passages:\n{_format(passages)}\n\nQuestion: {state['question']}",
            Draft,
        )
        # The passage list is saved, so citation [n] always means passages[n - 1].
        return {"passages": passages, "claims": draft.claims, "blocked": blocked}

    # --- Node: verify ---

    def verify(self, state: State) -> State:
        """Check every claim, then build the answer from the supported ones only."""
        checked = check_claims(state["claims"], state["passages"], self.llm)
        kept = [c for c in checked if c.supported]
        # Each kept claim is followed by its citation markers, e.g. "ESRGAN uses RRDB. [1][3]".
        answer = " ".join(
            f"{c.text.rstrip()} {''.join(f'[{n}]' for n in c.citations)}" for c in kept
        )
        # If nothing survived, say so instead of returning an empty answer.
        return {"checked": checked, "answer": answer or ABSTAIN}


def _timed(name: str, function):
    """Wrap a node so the seconds it takes are added to state["timings"][name]."""

    def node(state: State) -> State:
        start = time.perf_counter()
        update = function(state)
        timings = dict(state.get("timings", {}))
        # Added, not replaced: gather and grade can run twice when a rewrite happens.
        timings[name] = round(timings.get(name, 0) + time.perf_counter() - start, 3)
        return {**update, "timings": timings}

    return node


def build(llm: LLM, retriever=retrieve):
    """Connect the nodes into the graph shown at the top of this file, and compile it."""
    w = Workflow(llm, retriever)
    g = StateGraph(State)
    for name in ("plan", "gather", "grade", "rewrite", "web", "draft", "verify"):
        g.add_node(name, _timed(name, getattr(w, name)))
    # Fixed edges: these steps always follow each other.
    g.add_edge(START, "plan")
    g.add_edge("plan", "gather")
    g.add_edge("gather", "grade")
    # Conditional edge: after grading, `route` picks one of these three.
    g.add_conditional_edges("grade", w.route, ["draft", "rewrite", "web"])
    g.add_edge("rewrite", "gather")  # the loop back for a second search
    g.add_edge("web", "draft")
    g.add_edge("draft", "verify")
    g.add_edge("verify", END)
    return g.compile()


@shared
def get_graph():
    """The compiled graph with the real LLM, built once and shared."""
    return build(get_llm())


def ask(question: str) -> State:
    """Answer one question. Returns the final state: answer, passages, claims and timings.

    Raises InvalidQuestion for an empty or oversized question, before any model is called.
    """
    # Checked first, so a refused question never even builds the workflow.
    question = check_question(question)
    # run_name labels the whole run in LangSmith, when tracing is on.
    return get_graph().invoke({"question": question}, config={"run_name": "answer_question"})
