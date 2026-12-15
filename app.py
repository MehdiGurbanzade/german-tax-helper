"""Streamlit UI: ask a question about German tax or bureaucracy and get a plain answer that
cites the exact law paragraphs.

Run:  python -m streamlit run app.py
"""

import streamlit as st

from taxhelper.citations import cites_source
from taxhelper.config import load_settings
from taxhelper.laws import law_ids_by_name, paragraph_url
from taxhelper.pipeline import Answer, TaxHelper

DISCLAIMER = ("Eine Erklärung des Gesetzes, keine Steuerberatung. Verbindlich antworten können nur "
              "Steuerberater oder die zuständige Behörde.")
# The sidebar shows the question cut to this length, so long questions fit on one button.
HISTORY_LABEL_CHARS = 60


@st.cache_resource(show_spinner="Suchindex und Embedding-Modell werden geladen ...")
def load_helper() -> TaxHelper:
    """Loaded once and shared by all browser tabs, because the model and the index are large."""
    return TaxHelper(load_settings())


# Read once: opening 14 XML files on every click would make the page slow.
@st.cache_data
def load_law_ids() -> dict[str, str]:
    settings = load_settings()
    return law_ids_by_name(settings.laws_dir, settings.law_ids)


def main() -> None:
    st.set_page_config(page_title="Steuer- und Behördenhelfer", page_icon="§")
    st.session_state.setdefault("history", [])
    st.title("Steuer- und Behördenhelfer")
    st.caption("Stellen Sie eine Frage zu Steuern oder Behörden. Jede Aussage in der Antwort "
               "nennt den Paragraphen, aus dem sie stammt.")

    question = st.text_area("Ihre Frage", height=120,
                            placeholder="z. B. Wie lange habe ich Zeit, Einspruch gegen meinen Steuerbescheid einzulegen?")
    if st.button("Fragen", type="primary", icon=":material/send:"):
        if question.strip():
            with st.spinner("Gesetzestexte werden durchsucht und die Antwort wird geschrieben ..."):
                answer = load_helper().ask(question)
            st.session_state["history"].insert(0, (question.strip(), answer))
            # The new answer is first in the history list, so show index 0.
            st.session_state["shown"] = 0
        else:
            st.warning("Bitte zuerst eine Frage eingeben.")

    show_history()
    if "shown" in st.session_state:
        shown_question, answer = st.session_state["history"][st.session_state["shown"]]
        show_answer(shown_question, answer)
    st.caption(DISCLAIMER)


def show_history() -> None:
    """Earlier questions of this browser session, newest first; a click shows that answer again."""
    if not st.session_state["history"]:
        return
    with st.sidebar:
        st.subheader("Frühere Fragen")
        for index, (question, _) in enumerate(st.session_state["history"]):
            label = question if len(question) <= HISTORY_LABEL_CHARS else question[:HISTORY_LABEL_CHARS] + " ..."
            st.button(label, key=f"history-{index}", width="stretch", on_click=show_earlier, args=(index,))


def show_earlier(index: int) -> None:
    st.session_state["shown"] = index


def show_answer(question: str, answer: Answer) -> None:
    with st.chat_message("user", avatar=":material/person:"):
        st.markdown(question)
    with st.chat_message("assistant", avatar=":material/balance:"):
        st.markdown(answer.text)
        show_cited_laws(answer)


def show_cited_laws(answer: Answer) -> None:
    """The law texts the answer cites, so the user can check every statement against the original."""
    cited = [chunk for chunk in answer.sources
             if any(cites_source(citation, chunk.citation) for citation in answer.citations.cited)]
    if not cited:
        return
    law_ids = load_law_ids()
    st.markdown("**Gesetzestexte**")
    for chunk in cited:
        with st.expander(f"{chunk.citation} – {chunk.title}", icon=":material/menu_book:"):
            st.text(chunk.text)
            st.markdown(f"[Amtlicher Text auf gesetze-im-internet.de]({paragraph_url(chunk, law_ids[chunk.law])})")


main()
