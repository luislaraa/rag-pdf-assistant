from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from rag_pdf_assistant.generate import RAGPipeline, build_prompt, parse_quiz
from rag_pdf_assistant.ingest import build_index
from rag_pdf_assistant.retrieve import Retriever


class StubRetriever:
    def __init__(self, results, chunks=None):
        self.results = results
        self.chunks = chunks or []

    def search(self, question):
        return self.results

    def sample_chunks(self, n, rng=None):
        return self.chunks[:n]


def test_build_prompt_contains_context_question_and_guardrails():
    prompt = build_prompt("What is RAG?", "[Source 1] (page 3)\nRAG combines retrieval...")
    assert "What is RAG?" in prompt
    assert "RAG combines retrieval" in prompt
    assert "Do not invent information" in prompt
    assert "[Source n]" in prompt


def test_ask_returns_answer_and_sources(fake_llm):
    doc = Document(page_content="Chroma stores vectors.", metadata={"source": "d.pdf", "page": 4})
    pipeline = RAGPipeline(StubRetriever([(doc, 0.12)]), fake_llm)
    result = pipeline.ask("  Where are vectors stored?  ")
    assert result.answer == fake_llm.response
    assert result.sources[0].page == 4
    assert result.sources[0].distance == pytest.approx(0.12)
    assert "Chroma stores vectors." in fake_llm.prompts[0]
    assert "Where are vectors stored?" in fake_llm.prompts[0]


def test_ask_with_empty_index_skips_llm(fake_llm):
    result = RAGPipeline(StubRetriever([]), fake_llm).ask("anything")
    assert "empty" in result.answer
    assert fake_llm.prompts == []


def test_ask_rejects_blank_question(fake_llm):
    with pytest.raises(ValueError):
        RAGPipeline(StubRetriever([]), fake_llm).ask("   ")


def test_end_to_end_with_real_chroma(tmp_path, fake_embeddings, fake_llm):
    chunks = [
        Document(page_content=t, metadata={"source": "s.pdf", "page": i + 1, "chunk_id": i})
        for i, t in enumerate(["BM25 is a sparse retriever.", "DPR is a dense retriever."])
    ]
    store = build_index(chunks, fake_embeddings, tmp_path / "idx", "e2e")
    result = RAGPipeline(Retriever(store, k=1), fake_llm).ask("DPR is a dense retriever.")
    assert [s.page for s in result.sources] == [2]


QUIZ_ITEM = {"question": "Q?", "options": ["a", "b", "c", "d"], "answer": "a"}


def test_parse_quiz_accepts_fenced_json_and_shuffles():
    raw = "```json\n" + json.dumps([QUIZ_ITEM]) + "\n```"
    questions = parse_quiz(raw, random.Random(1))
    assert len(questions) == 1
    assert sorted(questions[0].options) == ["a", "b", "c", "d"]
    assert questions[0].answer == "a"


@pytest.mark.parametrize(
    "raw",
    [
        "not json",
        json.dumps({"question": "Q?"}),
        json.dumps([{**QUIZ_ITEM, "answer": "z"}]),  # answer not among options
        json.dumps([{**QUIZ_ITEM, "options": ["a", "b"]}]),  # wrong option count
    ],
)
def test_parse_quiz_drops_invalid_output(raw):
    assert parse_quiz(raw) == []


def test_quiz_uses_sampled_chunks():
    llm = SimpleNamespace(model="m", prompts=[])

    def generate(prompt):
        llm.prompts.append(prompt)
        return json.dumps([QUIZ_ITEM])

    llm.generate = generate
    pipeline = RAGPipeline(StubRetriever([], chunks=["chunk one", "chunk two"]), llm)
    questions = pipeline.quiz(2, random.Random(0))
    assert len(questions) == 1
    assert "chunk one" in llm.prompts[0] and "chunk two" in llm.prompts[0]
