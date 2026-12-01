"""
Central configuration for PaperGPT.

This is a small addition to the spec's folder structure. It exists so that
model IDs, chunk parameters, and paths live in exactly one place instead of
being copy-pasted across pdf_processor / vector_store / rag_chain / summarizer /
comparator. app.py stays free of business logic; this is just constants + env.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
DATA_DIR.mkdir(exist_ok=True)
VECTORSTORE_DIR.mkdir(exist_ok=True)

# --- Chunking (LOCKED per build spec) ---
CHUNK_SIZE_TOKENS = 1000
CHUNK_OVERLAP_TOKENS = 150

# --- Retrieval ---
TOP_K = 5

# --- Models ---
# Gemini 1.5 flash is fully shut down (returns 404), so we default to the
# `gemini-flash-latest` alias, which Google keeps pointed at the current GA
# flash model. Override via GEMINI_LLM_MODEL if you want a pinned ID
# (e.g. gemini-3.5-flash, gemini-3.6-flash).
LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-flash-latest")

# Embedding model is LOCKED to text-embedding-004 per spec. If Google retires
# it, this call will fail loudly (by design) and you bump to the newer
# gemini-embedding-001 via GEMINI_EMBED_MODEL.
EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "text-embedding-004")

# Chroma collection name
COLLECTION_NAME = "papergpt"


class ConfigError(RuntimeError):
    """Raised when required configuration is missing."""


def get_api_key() -> str:
    """Return the Gemini API key or raise loudly if it's missing.

    We never fall back to a default or silently disable features — a missing
    key is a hard, visible error (guardrail: fail loudly, never silently).
    """
    key = os.getenv("GEMINI_API_KEY")
    if not key or not key.strip():
        raise ConfigError(
            "GEMINI_API_KEY is not set. Create a `.env` file (see .env.example) "
            "with GEMINI_API_KEY=your-key, then restart the app."
        )
    return key.strip()
