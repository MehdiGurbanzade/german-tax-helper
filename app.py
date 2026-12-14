"""Streamlit UI: ask a question about German tax or bureaucracy and get a plain answer that
cites the exact law paragraphs.

Run:  streamlit run app.py
"""

import streamlit as st

from taxhelper.citations import cites_source
from taxhelper.config import load_settings
from taxhelper.laws import LawChunk
from taxhelper.pipeline import Answer, TaxHelper

LANGUAGE_CODES = {"English": "en", "Deutsch": "de"}


@st.cache_resource(show_spinner="Loading the search index and the embedding model ...")
def load_helper() -> TaxHelper:
    """Loaded once and shared by all browser tabs, because the model and the index are large."""
    return TaxHelper(load_settings())


def main() -> None:
    st.set_page_config(page_title="German tax and bureaucracy helper", page_icon="§")
    st.title("German tax and bureaucracy helper")
    st.caption("Ask a question about German tax or bureaucracy. Every statement in the answer "
               "points to the law paragraph it comes from.")

    language = st.radio("Answer language", list(LANGUAGE_CODES), horizontal=True)
    question = st.text_area("Your question", height=120,
                            placeholder="e.g. How long do I have to object to my tax assessment?")
    if st.button("Ask", type="primary"):
        if question.strip():
            with st.spinner("Searching the law texts and writing the answer ..."):
                st.session_state["answer"] = load_helper().ask(question, LANGUAGE_CODES[language])
        else:
            st.warning("Type a question first.")
    if "answer" in st.session_state:
        show_answer(st.session_state["answer"])


def show_answer(answer: Answer) -> None:
    if answer.warning:
        st.warning(f"Not every check passed, so read this answer with care: {answer.warning}")
    with st.container(border=True):
        st.markdown(answer.text)
    judge = answer.judge.supported if answer.judge else None
    st.caption(" · ".join([
        f"{'✅' if answer.citations.passed else '⚠️'} citations are in the law texts",
        f"{'✅' if judge else '⚠️' if judge is False else '❔'} judge: answer backed by the law texts",
        f"{answer.rounds} round{'s' if answer.rounds > 1 else ''}, {answer.seconds:.0f} s",
    ]))
    show_sources(answer)


def show_sources(answer: Answer) -> None:
    """Cited law texts first, so the user can check every statement against the original."""
    def is_cited(chunk: LawChunk) -> bool:
        return any(cites_source(citation, chunk.citation) for citation in answer.citations.cited)

    st.subheader("Law texts")
    for chunk in sorted(answer.sources, key=lambda chunk: not is_cited(chunk)):
        mark = "cited" if is_cited(chunk) else "found, not cited"
        with st.expander(f"{chunk.citation} – {chunk.title} ({mark})"):
            st.text(chunk.text)


main()
