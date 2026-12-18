"""Compare complete answers: the version 1 workflow against CiteWright, with the same models.

python evals/answers.py run v1
python evals/answers.py run citewright
python evals/answers.py judge            (a different, larger model checks every sentence)

How scoring works:
- A question with an answer lists its gold facts in evals/questions.json. An answer is correct
  only if it mentions every fact, AND the judge model agrees the answer actually concludes it.
- A question with no answer in the papers (gold is null) is correct only if the system refuses.
- Each sentence of every answer is also checked against the evidence the system had, to count
  how many sentences are supported.
"""

import argparse
import json
import re
import statistics
import time
from pathlib import Path

from pydantic import BaseModel

from citewright.graph import ABSTAIN, build
from citewright.ingest import load_titles
from citewright.llm import LLM
from citewright.parsing import _pages
from citewright.retrieve import Passage

RESULTS = Path("evals/results")
SYSTEMS = ("v1", "citewright")
# Phrases that mean "the sources do not answer this", in either system's wording.
_REFUSAL = re.compile(
    r"insufficient|not (?:contain|provide|mention|specif|include|state|report|available|address)"
    r"|no (?:information|mention|evidence|data)|cannot (?:be )?(?:answer|determin)|could not find",
    re.IGNORECASE,
)


# --- Reply formats for the LLM calls in this file ---


class Text(BaseModel):
    answer: str


class Critique(BaseModel):
    overall: float
    feedback: str


class Support(BaseModel):
    supported: bool


class Match(BaseModel):
    reason: str
    matches: bool


class VersionOne:
    """The version 1 workflow: fixed chunks, dense search, same queries on every retry, and a
    critic that sees 200 characters of each passage. Prompts are copied from that version."""

    def __init__(self, llm: LLM) -> None:
        from retrieval import Index

        from citewright.config import get_settings

        s = get_settings()
        # The same LLM and reranker as CiteWright, so only the method differs.
        self.llm, self.model = llm, s.rerank_model
        titles = load_titles(s.papers_csv)
        # Version 1's chunking: 500-character windows over each page, starting every 425
        # characters (75 characters of overlap), with no regard for sentences or sections.
        self.chunks = [
            (f.stem, titles[f.stem], page[i : i + 500])
            for f in sorted(s.corpus_dir.glob("*.pdf"))
            for page in _pages(f)
            for i in range(0, len(page), 425)
        ]
        self.index = Index([c[2] for c in self.chunks])

    def ask(self, question: str) -> tuple[str, list[str]]:
        """Answer as version 1 did. Returns the answer and the evidence it was given."""

        class Plan(BaseModel):
            sub_questions: list[str]

        # Planner: always splits the question into 2 to 4 sub-questions.
        plan = self.llm.ask(
            "You are a research planner. Given the user's question, break it into 2-4 focused "
            "sub-questions.",
            question,
            Plan,
        )
        evidence: list[Passage] = []
        feedback = ""
        # Up to three rounds of: search, draft, critique.
        for _ in range(3):
            # Worker: runs the SAME sub-questions every round, so retries find the same passages.
            for q in plan.sub_questions[:4]:
                for i in self.index.reranked(q, "dense", 20, self.model)[:4]:
                    doc, title, text = self.chunks[i]
                    evidence.append(Passage(doc, title, "", 0, text, 0))
            block = "\n\n".join(f"[{p.source}] {p.text}" for p in evidence[:30])
            draft = self.llm.ask(
                "You are a research worker. Given a question and a body of evidence, write a "
                "concise, grounded answer. Use ONLY the evidence provided. Cite every claim "
                "inline as [source_name]. If evidence is insufficient, say so explicitly.",
                f"Question: {question}\n\nEvidence:\n{block}\n\nPrior critique: {feedback}",
                Text,
            ).answer
            # Critic: sees only the first 200 characters of each passage, as in version 1.
            short = "\n".join(f"[{p.source}] {p.text[:200]}" for p in evidence[:30])
            critique = self.llm.ask(
                "You are a strict research critic. Score the draft's faithfulness, citation "
                "coverage and completeness as one overall number from 0 to 1, and give feedback.",
                f"Question: {question}\n\nDraft:\n{draft}\n\nEvidence:\n{short}",
                Critique,
            )
            feedback = critique.feedback
            if critique.overall >= 0.8:  # version 1's pass mark
                break
        return draft, [p.text for p in evidence[:30]]


def mentions(answer: str, option: str) -> bool:
    """Whole-word match outside citations, so the 3 in [2104.13371] or the "two" in "network"
    does not count."""
    plain = re.sub(r"\[[^\]]*\]", " ", answer)  # remove citation markers such as [2] or [id]
    # For a number, also make sure it is not the start of a longer number ("3" in "3.5").
    end = r"(?!\.?\d)" if option[-1].isdigit() else ""
    return bool(re.search(rf"(?<![\w.]){re.escape(option)}{end}", plain, re.IGNORECASE))


def correct(answer: str, gold: list[list[str]] | None) -> bool:
    """Every gold fact must be present; for a question with no answer, the system must refuse."""
    if gold is None:
        return answer == ABSTAIN or bool(_REFUSAL.search(answer))
    # `gold` is a list of facts, each a list of accepted spellings ("4x", "x4", "four times").
    return all(any(mentions(answer, option) for option in group) for group in gold)


def run(system: str, split: str) -> None:
    """Answer every question of one split with one system, and save the answers."""
    llm = LLM()
    if system == "v1":
        ask = VersionOne(llm).ask
    else:
        graph = build(llm)

        def ask(question: str) -> tuple[str, list[str]]:
            state = graph.invoke({"question": question})
            # With the heading, as the system sees it: for a table result that is the SQL, without
            # which a row such as "COUNT(*): 3" means nothing to the judge.
            return state["answer"], [f"{p.title}, {p.section}\n{p.text}" for p in state["passages"]]

    rows = []
    questions = json.loads(Path("evals/questions.json").read_text("utf-8"))
    questions = [q for q in questions if q["split"] == split]
    ask(questions[0]["q"])  # load the models before timing
    for q in questions:
        # Snapshot the counters, so this question's own calls and tokens can be computed.
        calls, tokens, start = llm.calls, llm.tokens, time.perf_counter()
        answer, evidence = ask(q["q"])
        rows.append(
            {
                "id": q["id"],
                "correct": correct(answer, q["answer"]),  # the first, word-match score
                "answer": answer,
                "seconds": round(time.perf_counter() - start, 2),
                "calls": llm.calls - calls,
                "tokens": llm.tokens - tokens,
                "evidence": evidence,
            }
        )
        print(q["id"], rows[-1]["correct"], rows[-1]["seconds"], flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"answers_{system}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")


def judge(model: str) -> None:
    """Score both systems' saved answers with a larger model, and write the summary."""
    llm = LLM(model)
    gold = {q["id"]: q for q in json.loads(Path("evals/questions.json").read_text("utf-8"))}
    summary = []
    for system in SYSTEMS:
        path = RESULTS / f"answers_{system}.json"
        rows = json.loads(path.read_text("utf-8"))
        for row in rows:
            q = gold[row["id"]]

            # --- 1. Is the answer correct? ---
            row["correct"] = correct(row["answer"], q["answer"])
            if row["correct"] and q["answer"]:
                # An answer can mention the right fact and still conclude something else.
                facts = "; ".join(" or ".join(group) for group in q["answer"])
                match = llm.ask(
                    "Decide whether the answer gives the reference facts as its answer to the "
                    "question. It does not match if it says the information is missing or "
                    "concludes something else. Extra detail is fine.",
                    f"Question: {q['q']}\nReference facts: {facts}\n\nAnswer: {row['answer']}",
                    Match,
                )
                row["correct"], row["match_reason"] = match.matches, match.reason

            # --- 2. Is every sentence supported by the evidence? (refusals have none) ---
            if row["answer"] == ABSTAIN or _REFUSAL.search(row["answer"]):
                row["sentences"] = []
                continue
            plain = re.sub(r"\[[^\]]*\]", "", row["answer"])
            # Split into sentences, skipping fragments too short to be a claim.
            sentences = [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", plain) if len(s) > 15]
            evidence = "\n\n".join(dict.fromkeys(row["evidence"]))  # without duplicates
            row["sentences"] = [
                {
                    "text": s,
                    "supported": llm.ask(
                        "Decide whether the evidence states or directly implies the sentence. "
                        "Use only the evidence. If any part is missing, it is not supported.",
                        f"Evidence:\n{evidence}\n\nSentence: {s}",
                        Support,
                    ).supported,
                }
                for s in sentences
            ]
        path.write_text(json.dumps(rows, indent=1), encoding="utf-8")

        # --- 3. Summarise ---
        def share(kind, rows=rows) -> str:
            """'correct/total' over the questions that `kind` selects."""
            chosen = [r for r in rows if kind(gold[r["id"]])]
            return f"{sum(r['correct'] for r in chosen)}/{len(chosen)}"

        sentences = [s["supported"] for r in rows for s in r["sentences"]]
        summary.append(
            {
                "system": system,
                "single_paper": share(lambda q: q["doc"]),
                "comparison_or_table": share(lambda q: not q["doc"] and q["answer"]),
                "unanswerable_refused": share(lambda q: q["answer"] is None),
                "sentences_supported": f"{sum(sentences)}/{len(sentences)}",
                "median_seconds": statistics.median(r["seconds"] for r in rows),
                "mean_llm_calls": round(statistics.mean(r["calls"] for r in rows), 1),
                "mean_tokens": round(statistics.mean(r["tokens"] for r in rows)),
                "judge": model,
            }
        )
        print(summary[-1])
    (RESULTS / "answers_summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    # Two commands: "run <system>" and "judge".
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("system", choices=SYSTEMS)
    runner.add_argument("--split", choices=["dev", "test"], default="test")
    commands.add_parser("judge").add_argument("--model", default="qwen3:14b")
    args = parser.parse_args()
    if args.command == "run":
        run(args.system, args.split)
    else:
        judge(args.model)
