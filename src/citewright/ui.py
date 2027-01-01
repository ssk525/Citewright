"""Streamlit front end: `streamlit run src/citewright/ui.py`.

Streamlit runs this file from top to bottom every time the user interacts with the page.
The page shows each workflow step as it finishes, then the answer, any claims that were removed,
the cited sources, and the time each step took.
"""

import httpx
import streamlit as st

from citewright import web
from citewright.config import get_settings
from citewright.graph import get_graph
from citewright.guardrails import InvalidQuestion, check_question
from citewright.retrieve import NotIndexed

# The message shown when each workflow step (graph node) finishes.
STEPS = {
    "plan": "Split the question",
    "gather": "Searched the sources",
    "grade": "Graded the evidence",
    "rewrite": "Rewrote the searches that failed",
    "web": "Searched the web",
    "draft": "Drafted the answer",
    "verify": "Checked every claim",
}

# --- Page header and question box ---
st.set_page_config(page_title="CiteWright", layout="wide")
st.title("CiteWright")
st.caption("Answers from research papers, with every citation checked.")

# Tell the user up front when web search is unavailable, and how to turn it on.
WEB_HINT = (
    "Web search is not available. Add `CITEWRIGHT_TAVILY_API_KEY` to `.env` (free key at "
    "tavily.com) to search the web when the papers do not have the answer."
)
if not web.enabled():
    st.sidebar.info(WEB_HINT)

# A form, so the page reruns only when Ask is pressed, not on every key typed.
with st.form("ask"):
    question = st.text_input("Question", placeholder="How does ESRGAN improve on SRGAN?")
    submitted = st.form_submit_button("Ask", type="primary")

# The same input check as the API and the MCP server.
try:
    question = check_question(question) if submitted else ""
except InvalidQuestion as error:
    st.error(str(error))
    question = ""

if question:
    # --- Run the workflow, showing progress as each step finishes ---
    state: dict = {"question": question}
    with st.status("Working", expanded=True) as status:
        try:
            # stream_mode="updates" yields {node name: fields it changed} after every step.
            stream = get_graph().stream(
                state, stream_mode="updates", config={"run_name": "answer_question"}
            )
            for event in stream:
                for node, update in event.items():
                    state.update(update)  # rebuild the full state from the updates
                    st.write(STEPS[node])
                    if node in ("plan", "rewrite"):
                        # Show the searches about to run, so the user sees what is being looked up.
                        for task in state["tasks"]:
                            if not task["sufficient"]:
                                st.caption(f"{task['source']}: {task['query']}")
        except (NotIndexed, httpx.HTTPError) as error:
            status.update(label="Stopped", state="error")
            if isinstance(error, NotIndexed):
                st.error(str(error))
            else:
                st.error(
                    f"The language model did not answer at {get_settings().llm_base_url}. "
                    "Check that it is running and that the model is installed."
                )
            st.stop()
        status.update(label="Done", state="complete", expanded=False)

    # --- The answer ---
    st.markdown(state["answer"])

    # --- Parts of the question the papers could not answer, when the web could have helped ---
    unanswered = [t for t in state.get("tasks", []) if not t["sufficient"]]
    if unanswered and not web.enabled():
        st.warning(
            f"{len(unanswered)} part(s) of the question were not found in the papers. " + WEB_HINT
        )

    # --- Passages dropped by the prompt-injection guardrail ---
    blocked = state.get("blocked", [])
    if blocked:
        with st.expander(f"Ignored {len(blocked)} passage(s) that contained instructions"):
            for p in blocked:
                st.caption(p.source)

    # --- Claims removed by the checker, with the reason for each ---
    removed = [c for c in state["checked"] if not c.supported]
    if removed:
        with st.expander(f"Removed {len(removed)} unsupported claim(s)"):
            for claim in removed:
                st.markdown(f"- {claim.text}\n\n  *{claim.reason}*")

    # --- The sources cited by the answer, each expandable to its full text ---
    st.subheader("Sources")
    cited = {n for c in state["checked"] if c.supported for n in c.citations}
    for i, p in enumerate(state["passages"], start=1):
        if i in cited:
            with st.expander(f"[{i}] {p.title}, {p.section}"):
                # Page 0 means there is no page, as for table and web results.
                st.caption(f"{p.source}, page {p.page}" if p.page else p.source)
                st.write(p.text)
    st.caption(
        "Seconds per step: " + ", ".join(f"{k} {v:.1f}" for k, v in state["timings"].items())
    )
