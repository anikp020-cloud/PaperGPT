# PaperGPT

![PaperGPT pipeline](docs/PaperGPT_infographic_A4.png)

Upload multiple research-paper PDFs, ask cited questions across them, summarize a
paper, and compare two papers — grounded strictly in the uploaded text.

## Stack
Streamlit · PyMuPDF (page-aware extraction) · LangChain · ChromaDB (persistent,
per-paper metadata filtering) · Google Gemini (`text-embedding-004` embeddings +
`gemini-flash-latest` LLM).

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # then put your real GEMINI_API_KEY in .env
streamlit run app.py
```

## Run the citation eval (do this after any change to rag_chain.py)
```bash
python -m tests.eval_set
```
This embeds `tests/fixtures/sample.pdf` and asserts that answers are grounded,
cite the correct page, and that out-of-scope questions return the refusal string
instead of a hallucination.

## Model notes
- **Gemini 1.5 is shut down (404).** The LLM defaults to the `gemini-flash-latest`
  alias so it always points at the current GA flash model. Pin a specific ID with
  `GEMINI_LLM_MODEL` (e.g. `gemini-3.5-flash`).
- Embeddings are pinned to `text-embedding-004` per spec. If Google retires it,
  the app fails loudly; set `GEMINI_EMBED_MODEL=gemini-embedding-001` to move on.

## Layout
```
app.py                 UI wiring only (no business logic)
utils/config.py        env + model IDs + chunk params (added; centralizes constants)
utils/pdf_processor.py PyMuPDF per-page extraction + page-aware token chunking
utils/vector_store.py  Chroma init / add / query-with-paper_id-filter
utils/rag_chain.py     grounded retrieval + inline [file, page X] citations
utils/summarizer.py    refine-chain single-paper summary
utils/comparator.py    separate per-paper retrieval -> similarities/differences/verdict
tests/eval_set.py      10 citation checks against tests/fixtures/sample.pdf
```

## Guardrails
- Answers come only from retrieved context; empty/irrelevant retrieval returns
  "I couldn't find this in the uploaded papers." — never a guess.
- Every answer shows the paper(s) and page(s) it used.
- PDF parse failures, empty uploads, and a missing API key are surfaced as
  visible Streamlit errors, never swallowed.

## Author
Anik Paul, B.Tech Electronics and Computer Engineering, Punjabi University, Patiala.
