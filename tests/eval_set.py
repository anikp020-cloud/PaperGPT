"""
Citation eval set — run this after every change to rag_chain.py.

Why this exists: a RAG system can produce fluent answers with WRONG citations,
and nobody notices until a user checks page 7 and the claim isn't there. This
harness catches silently-wrong citations by asserting, for each question, that
the answer is grounded AND that the expected paper/page shows up in the returned
sources. It also checks that an out-of-scope question triggers the refusal
instead of a hallucinated answer.

Fixture: tests/fixtures/sample.pdf — a 3-page synthetic paper ("SparseRAG"):
  page 1: abstract — 40% memory reduction, 98% dense accuracy, 3 benchmarks
  page 2: method   — chunk size 1000 tokens, 150 overlap; learned sparsity mask
  page 3: results  — NaturalQuestions 61.2 EM vs 62.0 dense baseline

Run:
    python -m tests.eval_set
Requires GEMINI_API_KEY in .env (this makes real embedding + LLM calls).

NOTE: This harness has been verified by inspection but NOT executed against a
live Gemini endpoint in the environment where it was written (no network/key
there). Run it locally once with your key to get a green baseline.
"""

from __future__ import annotations

import sys
from pathlib import Path

from utils.pdf_processor import process_pdf
from utils.rag_chain import REFUSAL, answer_question
from utils.vector_store import VectorStore

FIXTURE = Path(__file__).parent / "fixtures" / "sample.pdf"

# Each case: question, expected page (or None if it should be refused),
# and keyword(s) we expect to see in a grounded answer.
CASES = [
    # --- answerable, page-specific ------------------------------------------
    {"q": "How much memory does SparseRAG reduce?",
     "expect_page": 1, "expect_terms": ["40"]},
    {"q": "What fraction of dense retrieval accuracy does the method retain?",
     "expect_page": 1, "expect_terms": ["98"]},
    {"q": "On how many benchmarks is the method evaluated?",
     "expect_page": 1, "expect_terms": ["three", "3"]},
    {"q": "What chunk size and overlap does the paper use?",
     "expect_page": 2, "expect_terms": ["1000", "150"]},
    {"q": "What is applied over the cross-attention weights at query time?",
     "expect_page": 2, "expect_terms": ["mask", "sparsity"]},
    {"q": "What exact match score does SparseRAG get on NaturalQuestions?",
     "expect_page": 3, "expect_terms": ["61.2"]},
    {"q": "What is the dense baseline's exact match on NaturalQuestions?",
     "expect_page": 3, "expect_terms": ["62.0", "62"]},
    {"q": "Which benchmark are the exact-match results reported on?",
     "expect_page": 3, "expect_terms": ["naturalquestions", "natural questions"]},
    # --- out of scope: MUST refuse, not guess -------------------------------
    {"q": "What learning rate and optimizer were used for training?",
     "expect_page": None, "expect_terms": []},
    {"q": "Who are the authors and what is their institution?",
     "expect_page": None, "expect_terms": []},
]


def _setup_store() -> tuple[VectorStore, str]:
    if not FIXTURE.exists():
        raise FileNotFoundError(f"Missing fixture: {FIXTURE}")
    store = VectorStore()
    paper_id, chunks = process_pdf(FIXTURE.read_bytes(), FIXTURE.name)
    store.add_chunks(chunks)  # no-op if already embedded
    return store, paper_id


def _has_expected_page(sources, page: int) -> bool:
    return any(s.get("page_number") == page for s in sources)


def _mentions_any(text: str, terms: list[str]) -> bool:
    if not terms:
        return True
    low = text.lower()
    return any(t.lower() in low for t in terms)


def run() -> int:
    store, paper_id = _setup_store()
    passed = failed = 0

    for i, case in enumerate(CASES, 1):
        res = answer_question(store, case["q"], paper_id=paper_id)
        answer, sources, grounded = res["answer"], res["sources"], res["grounded"]

        if case["expect_page"] is None:
            # Expect a refusal.
            ok = (not grounded) and answer.strip() == REFUSAL
            reason = "" if ok else "expected refusal but got an answer"
        else:
            ok_grounded = grounded
            ok_page = _has_expected_page(sources, case["expect_page"])
            ok_terms = _mentions_any(answer, case["expect_terms"])
            ok = ok_grounded and ok_page and ok_terms
            reasons = []
            if not ok_grounded:
                reasons.append("refused an answerable question")
            if not ok_page:
                reasons.append(f"page {case['expect_page']} not in citations")
            if not ok_terms:
                reasons.append(f"missing expected term(s) {case['expect_terms']}")
            reason = "; ".join(reasons)

        status = "PASS" if ok else "FAIL"
        passed += ok
        failed += not ok
        print(f"[{status}] {i:>2}. {case['q']}")
        if not ok:
            print(f"        -> {reason}")
            print(f"        -> answer: {answer[:120]!r}")

    print(f"\n{passed}/{len(CASES)} passed, {failed} failed.")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(run())
