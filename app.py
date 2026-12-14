"""Streamlit UI: ask a question about German tax or bureaucracy and get a plain answer that
cites the exact law paragraphs.

Run:  python -m streamlit run app.py
"""

import streamlit as st

from taxhelper.citations import cites_source
from taxhelper.config import load_settings
from taxhelper.laws import LawChunk, law_ids_by_name, paragraph_url
from taxhelper.pipeline import Answer, TaxHelper

LANGUAGE_CODES = {"English": "en", "Deutsch": "de"}
# The sidebar shows the question cut to this length, so long questions fit on one button.
HISTORY_LABEL_CHARS = 60


@st.cache_resource(show_spinner="Loading the search index and the embedding model ...")
def load_helper() -> TaxHelper:
    """Loaded once and shared by all browser tabs, because the model and the index are large."""
    return TaxHelper(load_settings())


@st.cache_data
def load_law_ids() -> dict[str, str]:
    settings = load_settings()
    return law_ids_by_name(settings.laws_dir, settings.law_ids)


def main() -> None:
    st.set_page_config(page_title="German tax and bureaucracy helper", page_icon="§")
    st.session_state.setdefault("history", [])
    st.title("German tax and bureaucracy helper")
    st.caption("Ask a question about German tax or bureaucracy. Every statement in the answer "
               "points to the law paragraph it comes from.")

    language = st.radio("Answer language", list(LANGUAGE_CODES), horizontal=True)
    question = st.text_area("Your question", height=120,
                            placeholder="e.g. How long do I have to object to my tax assessment?")
    if st.button("Ask", type="primary"):
        if question.strip():
            with st.spinner("Searching the law texts and writing the answer ..."):
                answer = load_helper().ask(question, LANGUAGE_CODES[language])
            st.session_state["history"].insert(0, (question.strip(), answer))
            st.session_state["shown"] = 0
        else:
            st.warning("Type a question first.")

    show_history()
    if "shown" in st.session_state:
        shown_question, answer = st.session_state["history"][st.session_state["shown"]]
        show_answer(shown_question, answer)


def show_history() -> None:
    """Earlier questions of this browser session, newest first; a click shows that answer again."""
    with st.sidebar:
        st.subheader("Earlier questions")
        if not st.session_state["history"]:
            st.caption("Your questions will appear here.")
        for index, (question, _) in enumerate(st.session_state["history"]):
            label = question if len(question) <= HISTORY_LABEL_CHARS else question[:HISTORY_LABEL_CHARS] + " ..."
            st.button(label, key=f"history-{index}", width="stretch", on_click=show_earlier, args=(index,))


def show_earlier(index: int) -> None:
    st.session_state["shown"] = index


def show_answer(question: str, answer: Answer) -> None:
    st.markdown(f"**Question:** {question}")
    if answer.warning:
        st.warning(f"Not every check passed, so read this answer with care: {answer.warning}")
    with st.container(border=True):
        st.markdown(answer.text)
    st.caption(f"{answer.rounds} round{'s' if answer.rounds > 1 else ''}, {answer.seconds:.0f} s")
    show_sources(answer)


def show_sources(answer: Answer) -> None:
    """Cited law texts first, so the user can check every statement against the original."""
    def is_cited(chunk: LawChunk) -> bool:
        return any(cites_source(citation, chunk.citation) for citation in answer.citations.cited)

    law_ids = load_law_ids()
    st.subheader("Law texts")
    for chunk in sorted(answer.sources, key=lambda chunk: not is_cited(chunk)):
        mark = "cited" if is_cited(chunk) else "found, not cited"
        with st.expander(f"{chunk.citation} – {chunk.title} ({mark})"):
            st.text(chunk.text)
            st.markdown(f"[Official text on gesetze-im-internet.de]({paragraph_url(chunk, law_ids[chunk.law])})")


main()
