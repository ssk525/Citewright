"""Check each claim of a draft against the full text of the passages it cites.

The draft arrives as a list of claims, each one sentence with the numbers of the passages it cites.
Each claim is checked on its own, in two stages:
1. Number check, with no LLM: every number in the claim must appear in a cited passage.
   Invented figures (a wrong PSNR, a wrong year) are the most damaging kind of mistake, and this
   check catches them for free and with certainty.
2. LLM check: the model reads the full cited passages and decides whether they support the claim.

Claims that fail either stage are removed from the answer, and the reason is kept for display.
"""

import re

from langsmith import traceable
from langsmith.utils import ContextThreadPoolExecutor
from pydantic import BaseModel, Field

from .llm import LLM
from .retrieve import Passage

# Standalone numbers only: the 5 in "Set5" is part of a name.
# (?<![\w.]) and (?![\w]) mean "no letter, digit or dot directly before, no letter or digit after".
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?![\w])")


class Claim(BaseModel):
    """One sentence of the draft answer, as the LLM writes it."""

    # The descriptions below are sent to the LLM as part of the reply format.
    text: str = Field(description="One self-contained sentence, without citation markers")
    citations: list[int] = Field(description="Numbers of the passages that support it")


class Verdict(BaseModel):
    """The LLM's decision about one claim."""

    # The reason comes before the decision, so the model explains first and then decides.
    reason: str = Field(description="One short sentence")
    supported: bool


class CheckedClaim(BaseModel):
    """A claim after checking: kept if `supported`, with the reason either way."""

    text: str
    citations: list[int]
    supported: bool
    reason: str


SYSTEM = """You check citations. Decide whether the passages state or directly imply the claim.
Use only the passages, never your own knowledge.
Each passage starts with its paper's title. "We", "our network" and "the proposed method" in a
passage mean the method of that paper.
Mark it unsupported if any part of the claim is missing from the passages or contradicts them.
A difference in wording is fine."""


# The number in front of a heading, such as the "3.2." of "3.2. Network Architecture".
_SECTION_NUMBER = re.compile(r"^\d+(?:\.\d+)*\.?\s+")


def missing_numbers(claim: str, source: str) -> list[str]:
    """Numbers in the claim that appear nowhere in the source text."""
    # Commas are removed first, so "1,000" in a claim matches "1000" in a passage.
    present = set(_NUMBER.findall(source.replace(",", "")))
    return [n for n in _NUMBER.findall(claim.replace(",", "")) if n not in present]


# Traced as its own step, so each claim's verdict and reason can be read in the trace.
@traceable(
    name="check_claim",
    process_inputs=lambda i: {"claim": i["claim"].text, "citations": i["claim"].citations},
)
def check_claim(claim: Claim, passages: list[Passage], llm: LLM) -> CheckedClaim:
    """Check one claim against the passages it cites."""
    # Keep only citation numbers that point to a real passage (they are counted from 1).
    cited = sorted({n for n in claim.citations if 1 <= n <= len(passages)})

    def result(supported: bool, reason: str) -> CheckedClaim:
        return CheckedClaim(text=claim.text, citations=cited, supported=supported, reason=reason)

    # A claim with no valid citation cannot be checked, so it cannot be kept.
    if not cited:
        return result(False, "no valid citation")
    # The full text of every cited passage, each headed by its paper title and section.
    source = "\n\n".join(
        f"[{n}] {passages[n - 1].title}, {passages[n - 1].section}\n{passages[n - 1].text}"
        for n in cited
    )
    # Stage 1, the number check.
    # Free, exact, and catches the most damaging kind of invention before any LLM call.
    # It leaves out the [n] markers and section numbers added above: they are not evidence, and a
    # claim about "1 block" must not pass because it cites passage [1].
    evidence = "\n".join(
        f"{p.title}\n{_SECTION_NUMBER.sub('', p.section)}\n{p.text}"
        for p in (passages[n - 1] for n in cited)
    )
    missing = missing_numbers(claim.text, evidence)
    if missing:
        return result(False, f"not in the cited passage: {', '.join(missing)}")
    # Stage 2, the LLM check.
    verdict = llm.ask(SYSTEM, f"Passages:\n{source}\n\nClaim: {claim.text}", Verdict)
    return result(verdict.supported, verdict.reason)


def check_claims(claims: list[Claim], passages: list[Passage], llm: LLM) -> list[CheckedClaim]:
    """Check all claims at the same time (up to four at once), keeping their order."""
    # This pool copies the tracing context into each thread, so the checks appear inside the
    # verify step of the trace instead of as separate, unconnected traces.
    with ContextThreadPoolExecutor(max_workers=4) as pool:
        return list(pool.map(lambda c: check_claim(c, passages, llm), claims))
