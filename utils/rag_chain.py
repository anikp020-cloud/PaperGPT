"""
Retrieval-augmented answering with enforced grounding + inline citations.

Guardrails baked in here:
  - The model is instructed to answer ONLY from the provided context.
  - If the context doesn't support an answer, it must return the exact refusal
    string ("I couldn't find this in the uploaded papers.") instead of guessing.
  - Every context block is labelled [filename, page X]; the prompt requires the
    model to cite those labels inline.
  - We also return the structured source list so the UI can render citations
    independently of what the model wrote.
"""

from __future__ import annotations

from typing import Any

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.config import LLM_MODEL, TOP_K, get_api_key
from utils.vector_store import VectorStore

REFUSAL = "I couldn't find this in the uploaded papers."

_SYSTEM = """You are PaperGPT, a research assistant that answers strictly from \
provided excerpts of uploaded papers.

Rules:
1. Use ONLY the information in the CONTEXT below. Do not use outside knowledge.
2. Cite every claim inline using the exact source labels shown, e.g. \
[sparse_attention.pdf, page 4]. Put the citation right after the sentence it \
supports.
3. If the CONTEXT does not contain enough information to answer, reply with \
exactly this and nothing else: "{refusal}"
4. Do not speculate, do not fill gaps with general knowledge, do not invent \
page numbers or filenames.""".format(refusal=REFUSAL)

_HUMAN = """CONTEXT:
{context}

QUESTION:
{question}

Answer (grounded, with inline [filename, page X] citations):"""

_PROMPT = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])


def _format_context(hits: list[dict[str, Any]]) -> str:
    blocks = []
    for h in hits:
        meta = h["metadata"]
        label = f"[{meta.get('paper_filename', '?')}, page {meta.get('page_number', '?')}]"
        blocks.append(f"{label}\n{h['text']}")
    return "\n\n---\n\n".join(blocks)


def _llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        google_api_key=get_api_key(),
        temperature=0.0,  # deterministic, grounded answers
    )


def answer_question(
    store: VectorStore,
    question: str,
    k: int = TOP_K,
    paper_id: str | None = None,
) -> dict[str, Any]:
    """Answer a question over the store.

    Returns:
        {
          "answer": str,
          "sources": [{"paper_filename","page_number","paper_id","snippet"}...],
          "grounded": bool,   # False when nothing relevant was retrieved
        }
    """
    hits = store.query(question, k=k, paper_id=paper_id)

    if not hits:
        # Nothing retrieved at all -> never hand the question to the LLM.
        return {"answer": REFUSAL, "sources": [], "grounded": False}

    context = _format_context(hits)
    chain = _PROMPT | _llm() | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question}).strip()

    sources = [
        {
            "paper_filename": h["metadata"].get("paper_filename"),
            "page_number": h["metadata"].get("page_number"),
            "paper_id": h["metadata"].get("paper_id"),
            "snippet": h["text"][:200].replace("\n", " "),
        }
        for h in hits
    ]

    grounded = answer != REFUSAL
    # If the model refused, don't show sources (they weren't used).
    return {
        "answer": answer,
        "sources": sources if grounded else [],
        "grounded": grounded,
    }
