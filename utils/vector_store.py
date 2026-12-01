"""
Chroma vector store wrapper.

Persistent Chroma client + Gemini embeddings. Exposes:
  - add_chunks(chunks): embed & store, skipping papers already present
  - query(text, k, paper_id): similarity search with OPTIONAL per-paper filter
  - list_papers(): which papers are currently in the store
  - get_all_chunks(paper_id): every chunk of one paper (used by summarizer)

The paper_id metadata filter is the whole reason we use Chroma over FAISS: it
lets the comparison feature retrieve from paper A and paper B independently.
"""

from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from utils.config import (
    COLLECTION_NAME,
    EMBED_MODEL,
    VECTORSTORE_DIR,
    get_api_key,
)
from utils.pdf_processor import Chunk


class VectorStore:
    def __init__(self) -> None:
        # get_api_key() raises loudly if the key is missing.
        self._embeddings = GoogleGenerativeAIEmbeddings(
            model=EMBED_MODEL,
            google_api_key=get_api_key(),
        )
        self._client = chromadb.PersistentClient(
            path=str(VECTORSTORE_DIR),
            settings=Settings(anonymized_telemetry=False, allow_reset=False),
        )
        # We manage embeddings ourselves (via LangChain) rather than letting
        # Chroma call an embedding function, so we pass embeddings on add/query.
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # --- write path ---------------------------------------------------------

    def has_paper(self, paper_id: str) -> bool:
        got = self._collection.get(where={"paper_id": paper_id}, limit=1)
        return len(got.get("ids", [])) > 0

    def add_chunks(self, chunks: list[Chunk]) -> int:
        """Embed and store chunks. Returns the number actually added.

        Idempotent per paper: if a paper_id is already present we skip it, so
        re-processing the same upload doesn't duplicate vectors.
        """
        if not chunks:
            return 0

        paper_id = chunks[0].metadata["paper_id"]
        if self.has_paper(paper_id):
            return 0  # already embedded

        texts = [c.text for c in chunks]
        vectors = self._embeddings.embed_documents(texts)
        self._collection.add(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=texts,
            metadatas=[c.metadata for c in chunks],
        )
        return len(chunks)

    # --- read path ----------------------------------------------------------

    def query(
        self,
        text: str,
        k: int = 5,
        paper_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Similarity search. If paper_id is given, restrict to that paper.

        Returns a list of {text, metadata, distance} dicts, closest first.
        """
        query_vec = self._embeddings.embed_query(text)
        where = {"paper_id": paper_id} if paper_id else None
        res = self._collection.query(
            query_embeddings=[query_vec],
            n_results=k,
            where=where,
        )
        return self._flatten(res)

    def get_all_chunks(self, paper_id: str) -> list[dict[str, Any]]:
        """Return every chunk for one paper, ordered by chunk_index."""
        got = self._collection.get(where={"paper_id": paper_id})
        items = [
            {"text": doc, "metadata": meta}
            for doc, meta in zip(got.get("documents", []), got.get("metadatas", []))
        ]
        items.sort(key=lambda x: x["metadata"].get("chunk_index", 0))
        return items

    def list_papers(self) -> list[dict[str, str]]:
        """Distinct papers currently stored: [{paper_id, paper_filename}, ...]."""
        got = self._collection.get()  # all metadatas
        seen: dict[str, str] = {}
        for meta in got.get("metadatas", []):
            pid = meta.get("paper_id")
            if pid and pid not in seen:
                seen[pid] = meta.get("paper_filename", pid)
        return [{"paper_id": pid, "paper_filename": fn} for pid, fn in seen.items()]

    @staticmethod
    def _flatten(res: dict[str, Any]) -> list[dict[str, Any]]:
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        out: list[dict[str, Any]] = []
        for i, doc in enumerate(docs):
            out.append(
                {
                    "text": doc,
                    "metadata": metas[i] if i < len(metas) else {},
                    "distance": dists[i] if i < len(dists) else None,
                }
            )
        return out
