"""The workflow's routing: rewrites, abstaining, removing claims and the table path.

The LLM and the search are replaced by fakes, so each test controls exactly what they return.
"""

from citewright.graph import ABSTAIN, Draft, Grade, Plan, SubQuestion, build
from citewright.retrieve import Passage
from citewright.sql_tool import SQL
from citewright.verify import Claim, Verdict

# One passage that answers the question and one that does not.
GOOD = Passage("1", "ESRGAN", "Method", 1, "ESRGAN uses the RRDB block.", 1.0)
BAD = Passage("2", "Other", "Intro", 1, "Nothing useful here.", 0.1)


def plan(*pairs):
    """Build a Plan from (sub-question, source) pairs."""
    return Plan(sub_questions=[SubQuestion(question=q, source=s) for q, s in pairs])


def test_only_the_failed_sub_question_is_searched_again(fake_llm):
    searches = []

    def retriever(query):
        searches.append(query)
        return [BAD] if query == "hard" else [GOOD]

    # The grader passes "easy" and fails "hard", suggesting a better query for it.
    def grade(user):
        failed = "Old query: hard" in user
        return Grade(sufficient=not failed, better_query="RRDB block" if failed else "")

    llm = fake_llm(
        {
            "Plan": plan(("easy", "text"), ("hard", "text")),
            "Grade": grade,
            "Draft": Draft(claims=[Claim(text="ESRGAN uses RRDB.", citations=[1])]),
            "Verdict": Verdict(reason="stated", supported=True),
        }
    )
    state = build(llm, retriever).invoke({"question": "q"})
    # "easy" was searched once; only "hard" was searched again, with the better query.
    assert sorted(searches) == ["RRDB block", "easy", "hard"]
    assert state["rewrites"] == 1
    assert state["answer"] == "ESRGAN uses RRDB. [1]"


def test_rewriting_stops_and_the_answer_abstains(fake_llm):
    llm = fake_llm(
        {
            "Plan": plan(("unknown", "text")),
            "Grade": Grade(sufficient=False, better_query="another"),
            "Draft": Draft(claims=[]),
        }
    )
    state = build(llm, lambda q: [BAD]).invoke({"question": "q"})
    assert state["rewrites"] == 1
    assert state["answer"] == ABSTAIN


def test_unsupported_claims_are_removed(fake_llm):
    llm = fake_llm(
        {
            "Plan": plan(("q", "text")),
            "Grade": Grade(sufficient=True, better_query=""),
            "Draft": Draft(
                claims=[
                    Claim(text="ESRGAN uses RRDB.", citations=[1]),
                    Claim(text="ESRGAN won an award.", citations=[1]),
                ]
            ),
            "Verdict": lambda user: Verdict(reason="", supported="award" not in user),
        }
    )
    state = build(llm, lambda q: [GOOD]).invoke({"question": "q"})
    assert state["answer"] == "ESRGAN uses RRDB. [1]"
    assert [c.supported for c in state["checked"]] == [True, False]


def test_table_question_uses_sql_and_falls_back_to_text(fake_llm):
    # A valid query answers from the table; a refused one falls back to the text search.
    for sql, expected in [
        ("SELECT name FROM papers WHERE backbone = 'Transformer'", "name: VRT"),
        ("DROP TABLE papers", GOOD.text),
    ]:
        llm = fake_llm(
            {
                "Plan": plan(("which papers", "table")),
                "SQL": SQL(sql=sql),
                "Grade": Grade(sufficient=True, better_query=""),
                "Draft": Draft(claims=[]),
            }
        )
        state = build(llm, lambda q: [GOOD]).invoke({"question": "q"})
        assert state["passages"][0].text == expected
