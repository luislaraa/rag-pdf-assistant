from __future__ import annotations

import random

import pytest
from langchain_core.documents import Document

from rag_pdf_assistant.config import Settings
from rag_pdf_assistant.ingest import (
    build_index,
    ingest,
    load_pdf,
    open_vectorstore,
    split_documents,
)
from rag_pdf_assistant.retrieve import Retriever, format_context, to_sources


def test_load_pdf_extracts_pages_with_1_based_numbers(sample_pdf):
    docs = load_pdf(sample_pdf)
    assert [d.metadata["page"] for d in docs] == [1, 2]  # blank page 3 skipped
    assert "Collaborative filtering" in docs[0].page_content
    assert all(d.metadata["source"] == "toy.pdf" for d in docs)


def test_load_pdf_missing_file_has_helpful_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_sample"):
        load_pdf(tmp_path / "nope.pdf")


def test_split_documents_respects_size_and_keeps_metadata():
    page = Document(page_content="word " * 400, metadata={"source": "x.pdf", "page": 7})
    chunks = split_documents([page], chunk_size=200, chunk_overlap=40)
    assert len(chunks) > 1
    assert all(len(c.page_content) <= 200 for c in chunks)
    assert all(c.metadata["page"] == 7 for c in chunks)
    assert [c.metadata["chunk_id"] for c in chunks] == list(range(len(chunks)))


def test_ingest_then_retrieve_roundtrip(tmp_path, sample_pdf, fake_embeddings):
    settings = Settings(pdf_path=sample_pdf, index_dir=tmp_path / "index", top_k=2)
    n = ingest(settings, embeddings=fake_embeddings)
    assert n == 2

    store = open_vectorstore(settings.index_dir, settings.collection_name, fake_embeddings)
    retriever = Retriever(store, k=settings.top_k)
    # DeterministicFakeEmbedding hashes the text, so an exact chunk is its own nearest neighbour.
    query = "Dense retrieval encodes queries and passages into vectors."
    results = retriever.search(query)
    assert len(results) == 2
    top_doc, top_distance = results[0]
    assert top_doc.metadata["page"] == 2
    assert top_distance == pytest.approx(0.0, abs=1e-5)


def test_reingest_does_not_duplicate_chunks(tmp_path, sample_pdf, fake_embeddings):
    settings = Settings(pdf_path=sample_pdf, index_dir=tmp_path / "index")
    ingest(settings, embeddings=fake_embeddings)
    ingest(settings, embeddings=fake_embeddings)
    store = open_vectorstore(settings.index_dir, settings.collection_name, fake_embeddings)
    assert len(store.get()["ids"]) == 2


def test_sample_chunks_returns_whole_chunks(tmp_path, fake_embeddings):
    chunks = [
        Document(page_content=f"chunk number {i}", metadata={"source": "s", "chunk_id": i})
        for i in range(5)
    ]
    store = build_index(chunks, fake_embeddings, tmp_path / "idx", "test")
    sampled = Retriever(store).sample_chunks(3, random.Random(0))
    assert len(sampled) == 3
    assert all(s.startswith("chunk number") for s in sampled)


def test_format_context_numbers_sources():
    docs = [
        (Document(page_content=" alpha ", metadata={"source": "a.pdf", "page": 1}), 0.1),
        (Document(page_content="beta", metadata={}), 0.2),
    ]
    sources = to_sources(docs)
    assert sources[0].snippet == "alpha"
    assert sources[1].page == "n/a"
    context = format_context(sources)
    assert context.startswith("[Source 1] (page 1)\nalpha")
    assert "[Source 2] (page n/a)\nbeta" in context


def test_retriever_rejects_invalid_k(fake_embeddings, tmp_path):
    with pytest.raises(ValueError):
        Retriever(object(), k=0)  # type: ignore[arg-type]
