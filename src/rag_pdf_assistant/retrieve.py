"""Retrieval: top-k semantic search over the Chroma index, plus context formatting."""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore


@dataclass(frozen=True)
class Source:
    """A retrieved chunk as shown to the user (the "Sources" list in the UI)."""

    source: str
    page: int | str
    snippet: str
    distance: float | None = None  # cosine distance, lower = closer


class Retriever:
    """Thin wrapper around any LangChain ``VectorStore`` (Chroma in practice)."""

    def __init__(self, vectorstore: VectorStore, k: int = 3) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        self.vectorstore = vectorstore
        self.k = k

    def search(self, question: str) -> list[tuple[Document, float]]:
        return self.vectorstore.similarity_search_with_score(question, k=self.k)

    def sample_chunks(self, n: int, rng: random.Random | None = None) -> list[str]:
        """Random chunk texts, used to seed quiz generation.

        The original project flattened ``vectordb.get()["documents"]`` as if it were a list
        of lists, which silently produced single characters; this returns whole chunks.
        """
        getter: Any = getattr(self.vectorstore, "get", None)
        if getter is None:
            raise TypeError("Vector store does not support listing documents")
        texts: list[str] = [t for t in getter(include=["documents"])["documents"] if t]
        rng = rng or random.Random()
        return rng.sample(texts, min(n, len(texts)))


def to_sources(results: Sequence[tuple[Document, float]]) -> list[Source]:
    return [
        Source(
            source=str(doc.metadata.get("source", "unknown")),
            page=doc.metadata.get("page", "n/a"),
            snippet=doc.page_content.strip(),
            distance=float(score),
        )
        for doc, score in results
    ]


def format_context(sources: Sequence[Source]) -> str:
    """Numbered context blocks, so the model can cite ``[Source n]``."""
    return "\n\n".join(
        f"[Source {i}] (page {s.page})\n{s.snippet}" for i, s in enumerate(sources, start=1)
    )
