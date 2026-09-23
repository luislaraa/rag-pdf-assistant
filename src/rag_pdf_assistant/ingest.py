"""Ingestion: PDF -> page documents -> overlapping chunks -> Chroma vector index."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from rag_pdf_assistant.config import Settings


def load_pdf(path: Path) -> list[Document]:
    """Extract text page by page. ``page`` metadata is 1-based, as printed in the PDF viewer."""
    if not path.exists():
        raise FileNotFoundError(
            f"PDF not found: {path}. Run `python scripts/download_sample.py` or set RAG_PDF_PATH."
        )
    reader = PdfReader(str(path))
    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            documents.append(
                Document(page_content=text, metadata={"source": path.name, "page": page_number})
            )
    return documents


def split_documents(
    documents: Sequence[Document], chunk_size: int = 500, chunk_overlap: int = 100
) -> list[Document]:
    """Split pages into overlapping character chunks, keeping page metadata on every chunk."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    chunks = splitter.split_documents(list(documents))
    for chunk_id, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = chunk_id
    return chunks


def get_embeddings(model_name: str) -> Embeddings:
    """Local sentence-transformers embeddings (imported lazily: pulls in torch)."""
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name, encode_kwargs={"normalize_embeddings": True}
    )


def open_vectorstore(persist_dir: Path, collection_name: str, embeddings: Embeddings):
    """Open (or create) a persistent Chroma collection with telemetry disabled."""
    from chromadb.config import Settings as ChromaSettings
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(persist_dir),
        client_settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True),
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index(
    chunks: Sequence[Document],
    embeddings: Embeddings,
    persist_dir: Path,
    collection_name: str,
):
    """(Re)build the collection from scratch so re-ingesting never duplicates chunks."""
    persist_dir.mkdir(parents=True, exist_ok=True)
    store = open_vectorstore(persist_dir, collection_name, embeddings)
    store.delete_collection()
    store = open_vectorstore(persist_dir, collection_name, embeddings)
    ids = [f"{c.metadata['source']}-{c.metadata['chunk_id']}" for c in chunks]
    store.add_documents(list(chunks), ids=ids)
    return store


def ingest(settings: Settings, embeddings: Embeddings | None = None) -> int:
    """Full pipeline. Returns the number of chunks indexed."""
    pages = load_pdf(settings.pdf_path)
    if not pages:
        raise ValueError(f"No extractable text in {settings.pdf_path} (scanned PDF?).")
    chunks = split_documents(pages, settings.chunk_size, settings.chunk_overlap)
    build_index(
        chunks,
        embeddings or get_embeddings(settings.embedding_model),
        settings.index_dir,
        settings.collection_name,
    )
    return len(chunks)
