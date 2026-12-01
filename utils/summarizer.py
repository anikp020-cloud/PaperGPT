"""
Single-paper summarization.

Uses a refine strategy: seed a summary from the first chunk, then walk the
remaining chunks in order, refining. Refine (vs. stuff) keeps us within the
model's context window for long papers, and (vs. map-reduce) preserves the
paper's narrative order, which reads better for a research summary.
"""

from __future__ import annotations

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from utils.config import LLM_MODEL, get_api_key
from utils.vector_store import VectorStore

# How many chunks to fold into one refine step. Keeps request sizes sane.
_BATCH = 6

_INITIAL = ChatPromptTemplate.from_messages([
    ("system",
     "You summarize academic papers. Produce a concise, faithful summary of the "
     "excerpt. Cover: problem, method, key results, and stated limitations if "
     "present. Do not add information that is not in the text."),
    ("human", "Paper: {filename}\n\nExcerpt:\n{text}\n\nSummary:"),
])

_REFINE = ChatPromptTemplate.from_messages([
    ("system",
     "You are refining a running summary of an academic paper as more of the "
     "paper is revealed. Integrate new information; keep it concise and "
     "faithful; never invent content beyond the text provided."),
    ("human",
     "Paper: {filename}\n\nSummary so far:\n{existing}\n\n"
     "New excerpt:\n{text}\n\nUpdated summary:"),
])


def _llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=LLM_MODEL, google_api_key=get_api_key(), temperature=0.2
    )


def _batched(items: list, n: int):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def summarize_paper(store: VectorStore, paper_id: str) -> str:
    """Return a prose summary of one paper, or raise if it has no chunks."""
    chunks = store.get_all_chunks(paper_id)
    if not chunks:
        raise ValueError(f"No chunks found for paper_id={paper_id!r}.")

    filename = chunks[0]["metadata"].get("paper_filename", paper_id)
    llm = _llm()
    parser = StrOutputParser()
    initial_chain = _INITIAL | llm | parser
    refine_chain = _REFINE | llm | parser

    batches = list(_batched(chunks, _BATCH))
    summary = initial_chain.invoke({
        "filename": filename,
        "text": "\n\n".join(c["text"] for c in batches[0]),
    })
    for batch in batches[1:]:
        summary = refine_chain.invoke({
            "filename": filename,
            "existing": summary,
            "text": "\n\n".join(c["text"] for c in batch),
        })
    return summary.strip()
