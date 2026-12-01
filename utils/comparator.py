"""
Two-paper comparison.

Key design point (per spec): we retrieve top-k chunks from paper A and paper B
*separately*, each filtered by paper_id (this is why we need Chroma's metadata
filter). We never let one shared retrieval blur the two papers together. Both
labelled context sets go into a comparison prompt that MUST return structured
sections: Similarities, Differences, Verdict — not a generic RAG paragraph.
"""

from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.config import LLM_MODEL, TOP_K, get_api_key
from utils.vector_store import VectorStore

_SYSTEM = """You compare two research papers using ONLY the provided excerpts \
from each. Do not use outside knowledge. Cite claims inline with \
[filename, page X] labels drawn from the excerpts.

You MUST format your answer with exactly these three markdown sections and \
nothing before or after:

## Similarities
- ...

## Differences
- ...

## Verdict
<2-4 sentences: how the papers relate, and when a reader would prefer one over \
the other, grounded only in the excerpts>

If the excerpts are insufficient to compare on some dimension, say so explicitly \
rather than inventing a comparison."""

_HUMAN = """PAPER A = {name_a}
Excerpts from A:
{context_a}

=====

PAPER B = {name_b}
Excerpts from B:
{context_b}

=====

Comparison focus (may be blank for a general comparison): {focus}

Produce the three-section comparison now."""

_PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])


def _format(hits: list[dict[str, Any]]) -> str:
    if not hits:
        return "(no relevant excerpts retrieved)"
    blocks = []
    for h in hits:
        m = h["metadata"]
        blocks.append(
            f"[{m.get('paper_filename','?')}, page {m.get('page_number','?')}]\n{h['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def _llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL, google_api_key=get_api_key(), temperature=0.1
    )


def compare_papers(
    store: VectorStore,
    paper_id_a: str,
    paper_id_b: str,
    focus: str = "",
    k: int = TOP_K,
) -> dict[str, Any]:
    """Compare two papers. `focus` optionally steers what to compare on.

    Returns {"comparison": markdown_str, "sources_a": [...], "sources_b": [...]}.
    """
    if paper_id_a == paper_id_b:
        raise ValueError("Pick two different papers to compare.")

    # Query text: use the focus if provided, else a neutral seed that pulls the
    # papers' core contributions.
    query_text = focus.strip() or "main contribution, method, and results"

    hits_a = store.query(query_text, k=k, paper_id=paper_id_a)
    hits_b = store.query(query_text, k=k, paper_id=paper_id_b)

    name_a = hits_a[0]["metadata"].get("paper_filename", paper_id_a) if hits_a else paper_id_a
    name_b = hits_b[0]["metadata"].get("paper_filename", paper_id_b) if hits_b else paper_id_b

    chain = _PROMPT | _llm() | StrOutputParser()
    comparison = chain.invoke({
        "name_a": name_a,
        "name_b": name_b,
        "context_a": _format(hits_a),
        "context_b": _format(hits_b),
        "focus": focus or "(general comparison)",
    }).strip()

    return {
        "comparison": comparison,
        "sources_a": [_src(h) for h in hits_a],
        "sources_b": [_src(h) for h in hits_b],
    }


def _src(h: dict[str, Any]) -> dict[str, Any]:
    m = h["metadata"]
    return {
        "paper_filename": m.get("paper_filename"),
        "page_number": m.get("page_number"),
        "snippet": h["text"][:200].replace("\n", " "),
    }
