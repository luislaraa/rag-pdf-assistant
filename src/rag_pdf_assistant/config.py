"""Runtime configuration, read from environment variables (optionally via a local .env)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Settings:
    """All tunables in one place. Defaults match the original MSc project."""

    pdf_path: Path = Path("data/sample.pdf")
    index_dir: Path = Path("data/chroma_index")
    collection_name: str = "pdf_chunks"
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = 500
    chunk_overlap: int = 100
    top_k: int = 3
    llm_provider: str = "gemini"
    llm_model: str | None = None  # None -> provider default

    @classmethod
    def from_env(cls, *, load_dotenv_file: bool = True) -> Settings:
        """Build settings from ``RAG_*`` / ``LLM_*`` environment variables.

        API keys are never stored here; each LLM adapter reads its own key from the
        environment at construction time.
        """
        if load_dotenv_file:
            load_dotenv()
        defaults = cls()
        return cls(
            pdf_path=Path(os.getenv("RAG_PDF_PATH", str(defaults.pdf_path))),
            index_dir=Path(os.getenv("RAG_INDEX_DIR", str(defaults.index_dir))),
            collection_name=os.getenv("RAG_COLLECTION", defaults.collection_name),
            embedding_model=os.getenv("RAG_EMBEDDING_MODEL", defaults.embedding_model),
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", defaults.chunk_size)),
            chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", defaults.chunk_overlap)),
            top_k=int(os.getenv("RAG_TOP_K", defaults.top_k)),
            llm_provider=os.getenv("LLM_PROVIDER", defaults.llm_provider).lower(),
            llm_model=os.getenv("LLM_MODEL") or None,
        )
