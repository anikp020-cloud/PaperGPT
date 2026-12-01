"""
PaperGPT — Streamlit entrypoint.

This file is UI wiring ONLY. All extraction, embedding, retrieval, generation,
summarization, and comparison logic lives in utils/. Business logic does not
belong here by design.
"""

from __future__ import annotations

import streamlit as st

from utils.comparator import compare_papers
from utils.config import ConfigError, get_api_key
from utils.pdf_processor import PDFProcessingError, process_pdf
from utils.rag_chain import answer_question
from utils.summarizer import summarize_paper
from utils.vector_store import VectorStore

st.set_page_config(page_title="PaperGPT", page_icon="📄", layout="wide")


# --------------------------------------------------------------------------- #
# Resource wiring
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_store() -> VectorStore:
    """One persistent VectorStore per process (embeddings client + Chroma)."""
    return VectorStore()


def _init_state() -> None:
    st.session_state.setdefault("papers", {})       # paper_id -> filename
    st.session_state.setdefault("chat", [])          # [(role, text, sources)]


def _fail_fast_key() -> bool:
    """Show a loud, blocking error if the API key is missing. Returns ok?"""
    try:
        get_api_key()
        return True
    except ConfigError as e:
        st.error(f"⚠️ {e}")
        return False


# --------------------------------------------------------------------------- #
# Sidebar: upload + process
# --------------------------------------------------------------------------- #
def sidebar(store: VectorStore) -> None:
    with st.sidebar:
        st.header("📄 Papers")

        # Reflect anything already persisted in Chroma from prior sessions.
        for p in store.list_papers():
            st.session_state["papers"][p["paper_id"]] = p["paper_filename"]

        uploads = st.file_uploader(
            "Upload research paper PDFs",
            type=["pdf"],
            accept_multiple_files=True,
        )

        if st.button("Process / embed uploads", use_container_width=True):
            if not uploads:
                st.error("No files selected — choose one or more PDFs first.")
            else:
                _process(store, uploads)

        st.divider()
        loaded = st.session_state["papers"]
        if loaded:
            st.caption(f"Loaded ({len(loaded)}):")
            for fn in loaded.values():
                st.write(f"• {fn}")
        else:
            st.caption("No papers loaded yet.")


def _process(store: VectorStore, uploads) -> None:
    added_any = False
    for uf in uploads:
        with st.spinner(f"Processing {uf.name}…"):
            try:
                paper_id, chunks = process_pdf(uf.getvalue(), uf.name)
                n = store.add_chunks(chunks)
                st.session_state["papers"][paper_id] = uf.name
                added_any = True
                if n == 0:
                    st.info(f"'{uf.name}' was already embedded — skipped.")
                else:
                    st.success(f"'{uf.name}': {n} chunks embedded.")
            except PDFProcessingError as e:
                st.error(f"❌ {uf.name}: {e}")      # loud, per-file
            except ConfigError as e:
                st.error(f"⚠️ {e}")
                break
            except Exception as e:                    # noqa: BLE001
                st.error(f"❌ Unexpected error on {uf.name}: {e}")
    if added_any:
        st.rerun()


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def _paper_picker(label: str, key: str, allow_all: bool = False):
    papers = st.session_state["papers"]
    options = list(papers.keys())
    labels = dict(papers)
    if allow_all:
        options = ["__all__"] + options
        labels = {"__all__": "All papers", **labels}
    return st.selectbox(label, options, format_func=lambda o: labels.get(o, o), key=key)


def tab_qa(store: VectorStore) -> None:
    st.subheader("Ask across your papers")
    if not st.session_state["papers"]:
        st.info("Upload and process at least one paper to begin.")
        return

    scope = _paper_picker("Scope", key="qa_scope", allow_all=True)
    paper_id = None if scope == "__all__" else scope

    # Replay history
    for role, text, sources in st.session_state["chat"]:
        with st.chat_message(role):
            st.markdown(text)
            _render_sources(sources)

    question = st.chat_input("Ask a question about the paper(s)…")
    if question:
        st.session_state["chat"].append(("user", question, None))
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving and answering…"):
                try:
                    result = answer_question(store, question, paper_id=paper_id)
                except Exception as e:  # noqa: BLE001
                    st.error(f"❌ {e}")
                    return
            st.markdown(result["answer"])
            _render_sources(result["sources"])
        st.session_state["chat"].append(
            ("assistant", result["answer"], result["sources"])
        )

    if st.session_state["chat"] and st.button("Clear chat"):
        st.session_state["chat"] = []
        st.rerun()


def tab_summarize(store: VectorStore) -> None:
    st.subheader("Summarize a paper")
    if not st.session_state["papers"]:
        st.info("Upload and process a paper first.")
        return
    paper_id = _paper_picker("Paper", key="sum_paper")
    if st.button("Summarize"):
        with st.spinner("Summarizing (refine over full paper)…"):
            try:
                st.markdown(summarize_paper(store, paper_id))
            except Exception as e:  # noqa: BLE001
                st.error(f"❌ {e}")


def tab_compare(store: VectorStore) -> None:
    st.subheader("Compare two papers")
    if len(st.session_state["papers"]) < 2:
        st.info("Upload and process at least two papers to compare.")
        return
    c1, c2 = st.columns(2)
    with c1:
        a = _paper_picker("Paper A", key="cmp_a")
    with c2:
        b = _paper_picker("Paper B", key="cmp_b")
    focus = st.text_input("Comparison focus (optional)", placeholder="e.g. evaluation methodology")
    if st.button("Compare"):
        if a == b:
            st.error("Pick two different papers.")
            return
        with st.spinner("Retrieving each paper separately and comparing…"):
            try:
                res = compare_papers(store, a, b, focus=focus)
            except Exception as e:  # noqa: BLE001
                st.error(f"❌ {e}")
                return
        st.markdown(res["comparison"])
        with st.expander("Sources used"):
            st.caption("Paper A")
            _render_sources(res["sources_a"])
            st.caption("Paper B")
            _render_sources(res["sources_b"])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _render_sources(sources) -> None:
    if not sources:
        return
    with st.expander("Citations / sources"):
        for s in sources:
            fn = s.get("paper_filename", "?")
            pg = s.get("page_number", "?")
            snip = s.get("snippet", "")
            st.markdown(f"**[{fn}, page {pg}]** — {snip}…")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    _init_state()
    st.title("📄 PaperGPT")
    st.caption("Upload papers, ask cited questions, summarize, and compare.")

    if not _fail_fast_key():
        st.stop()

    store = get_store()
    sidebar(store)

    qa, summ, cmp = st.tabs(["Q&A", "Summarize", "Compare"])
    with qa:
        tab_qa(store)
    with summ:
        tab_summarize(store)
    with cmp:
        tab_compare(store)


if __name__ == "__main__":
    main()
