"""Streamlit UI: paste or upload an official letter (or ask a question) and get a plain-language
explanation with citations to the exact law paragraphs.

Run:  streamlit run app.py
"""

import asyncio
import threading
from dataclasses import dataclass, field

import streamlit as st

from taxhelper.citations import cites_source
from taxhelper.config import load_settings
from taxhelper.documents import pdf_text
from taxhelper.service import Explanation, TaxHelper

LANGUAGE_CODES = {"English": "en", "Deutsch": "de"}
# Names of the workflow nodes (taxhelper/pipeline.py) as the user should read them.
STEP_LABELS = {
    "analyse": "Reading the letter",
    "retrieve": "Searching the law texts",
    "explain": "Writing the explanation",
    "check_answer": "Checking citations and numbers",
    "judge": "Checking the answer against the law texts",
    "revise": "Revising the answer",
}
EXAMPLES = {
    "Late filing surcharge": "Das Finanzamt hat mir einen Verspätungszuschlag von 150 Euro festgesetzt, "
                             "weil ich meine Steuererklärung für 2024 zu spät abgegeben habe. Ist das rechtens?",
    "Objection deadline": "I received my tax assessment dated 3 November and I think it is wrong. "
                          "How long do I have to object?",
    "Home office": "Ich arbeite drei Tage pro Woche im Homeoffice. Kann ich dafür etwas von der Steuer absetzen?",
}
DISCLAIMER = ("This tool explains letters and laws in plain language. It is not tax advice: "
              "only a Steuerberater or the authority can give you a binding answer.")


@dataclass
class AppState:
    """Shared by all browser tabs. LiteLLM keeps its HTTP clients per event loop, so there is one
    loop for the whole app, and the lock lets one question at a time use it (and the GPU)."""
    helper: TaxHelper
    loop: asyncio.AbstractEventLoop = field(default_factory=asyncio.new_event_loop)
    lock: threading.Lock = field(default_factory=threading.Lock)


@st.cache_resource(show_spinner="Loading the search index and the embedding model ...")
def load_app_state() -> AppState:
    return AppState(TaxHelper(load_settings()))


def main() -> None:
    st.set_page_config(page_title="German tax and bureaucracy helper", page_icon="§", layout="wide")
    language = show_sidebar()
    st.title("German tax and bureaucracy helper")
    st.caption("Paste an official letter or describe your situation. Every statement in the answer "
               "points to the law paragraph it comes from.")

    text = read_input()
    # Not disabled while the box is empty: Streamlit only sees typed text when the box loses
    # focus, so a disabled button would swallow the first click after typing.
    if st.button("Explain", type="primary"):
        if text.strip():
            st.session_state["explanation"] = run_helper(text, language)
        else:
            st.warning("Paste a letter or type a question first.")
    if "explanation" in st.session_state:
        show_explanation(st.session_state["explanation"])


def show_sidebar() -> str:
    with st.sidebar:
        language = st.radio("Answer language", list(LANGUAGE_CODES))
        st.info(DISCLAIMER)
        laws = sorted({chunk.law for chunk in load_app_state().helper.retriever.chunks})
        settings = load_settings()
        st.caption(f"Model: `{settings.llm_model}` · Judge: `{settings.judge_model}`  \n"
                   f"Laws: {', '.join(laws)}")
    return LANGUAGE_CODES[language]


def read_input() -> str:
    """The pasted text, or the text of the uploaded PDF if there is one."""
    example = st.pills("Examples", list(EXAMPLES), label_visibility="collapsed")
    pasted = st.text_area("Letter or question", value=EXAMPLES.get(example, ""), height=180,
                          placeholder="e.g. a paragraph from a letter by the Finanzamt, or a question")
    upload = st.file_uploader("... or upload the letter as a PDF", type="pdf")
    if upload is None:
        return pasted
    text = pdf_text(upload)
    if not text:
        st.warning("This PDF has no text layer (probably a scan). Please paste the text instead.")
        return pasted
    with st.expander(f"Text read from {upload.name}"):
        st.text(text)
    return text


def run_helper(text: str, language: str) -> Explanation:
    app = load_app_state()
    with st.status("Working on it ...", expanded=True) as status:
        def on_step(step: str) -> None:
            if step in STEP_LABELS:
                status.write(STEP_LABELS[step])

        if app.lock.locked():
            status.write("Another question is being answered, yours comes next ...")
        with app.lock:
            explanation = app.loop.run_until_complete(app.helper.explain(text, language, on_step=on_step))
        status.update(label=f"Done in {explanation.seconds:.0f} s", state="complete", expanded=False)
    return explanation


def show_explanation(explanation: Explanation) -> None:
    show_key_facts(explanation.analysis)
    if explanation.warning:
        st.warning(f"Not every check passed, so read this answer with care: {explanation.warning}")
    with st.container(border=True):
        st.markdown(explanation.answer)
    show_checks(explanation)
    show_sources(explanation)


def show_key_facts(analysis: dict) -> None:
    deadlines, amounts = analysis.get("deadlines", []), analysis.get("amounts", [])
    if not (deadlines or amounts or analysis.get("document_type")):
        return
    type_column, deadline_column, amount_column = st.columns(3)
    type_column.markdown(f"**Type**  \n{analysis.get('document_type') or '-'}")
    deadline_column.markdown("**Deadlines**  \n" + ("  \n".join(deadlines) or "none in the text"))
    amount_column.markdown("**Amounts**  \n" + ("  \n".join(amounts) or "none in the text"))


def show_checks(explanation: Explanation) -> None:
    citations_ok = bool(explanation.citation_check.get("cited")) and not explanation.citation_check.get("unknown")
    numbers_ok = not explanation.number_check.get("unsupported")
    judge = (explanation.judge or {}).get("supported")
    st.caption(" · ".join([
        f"{'✅' if citations_ok else '⚠️'} citations are in the law texts",
        f"{'✅' if numbers_ok else '⚠️'} numbers are in the law texts",
        f"{'✅' if judge else '⚠️' if judge is False else '❔'} judge: answer backed by the law texts",
        f"{explanation.rounds} round{'s' if explanation.rounds > 1 else ''}",
    ]))


def show_sources(explanation: Explanation) -> None:
    """Cited law texts first, so the user can check every statement against the original."""
    cited = explanation.citation_check.get("cited", [])

    def is_cited(source: dict) -> bool:
        return any(cites_source(citation, source["citation"]) for citation in cited)

    sources = sorted(explanation.sources, key=lambda source: not is_cited(source))
    st.subheader("Law texts")
    for source in sources:
        mark = "cited" if is_cited(source) else "found, not cited"
        with st.expander(f"{source['citation']} – {source['title']} ({mark})"):
            st.text(source["text"])


main()
