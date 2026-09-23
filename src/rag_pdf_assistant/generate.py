"""Generation: grounded prompt construction, answering, and quiz generation."""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field

from rag_pdf_assistant.config import Settings
from rag_pdf_assistant.llm import LLM, get_llm
from rag_pdf_assistant.retrieve import Retriever, Source, format_context, to_sources

# Guardrails carried over (translated) from the original MSc project prompt.
GUIDELINES = """\
- Do not invent information that is not in the context.
- Be neutral and objective; avoid bias.
- Do not include value judgements or personal opinions.
- Do not provide medical, legal or financial advice.
- Protect privacy: do not reveal or assume sensitive personal data.
- Do not answer questions that incite hatred, violence or discrimination.
- If the answer is not in the context, say that you cannot answer with certainty.
- Do not generate offensive, inappropriate or harmful content.
- If the question is ambiguous, ask for clarification instead of assuming."""

ANSWER_TEMPLATE = """\
Use the following context, extracted from a PDF document, to answer the question.

CONTEXT:
{context}

QUESTION:
{question}

Strictly follow these guidelines:
{guidelines}

Cite the sources you rely on as [Source n]. Answer clearly and professionally, \
in the same language as the question."""

QUIZ_TEMPLATE = """\
From the following context, write {n} multiple-choice questions with exactly 4 options each.

Rules:
- Every question must be answerable using only the context.
- Exactly one option is correct; "answer" must repeat that option verbatim.
- Return only a JSON list, no prose, in this format:
[{{"question": "...", "options": ["...", "...", "...", "..."], "answer": "..."}}]

CONTEXT:
{context}"""


def build_prompt(question: str, context: str) -> str:
    return ANSWER_TEMPLATE.format(context=context, question=question, guidelines=GUIDELINES)


@dataclass(frozen=True)
class Answer:
    answer: str
    sources: list[Source] = field(default_factory=list)


@dataclass(frozen=True)
class QuizQuestion:
    question: str
    options: list[str]
    answer: str


def parse_quiz(raw: str, rng: random.Random | None = None) -> list[QuizQuestion]:
    """Parse the model's JSON (tolerating ```json fences), validate and shuffle options.

    Shuffling is done here rather than by the model, which is not reliable at it.
    """
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        items = json.loads(text)
    except json.JSONDecodeError:
        return []
    if not isinstance(items, list):
        return []
    rng = rng or random.Random()
    questions: list[QuizQuestion] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        options = item.get("options")
        answer = item.get("answer")
        if (
            isinstance(item.get("question"), str)
            and isinstance(options, list)
            and len(options) == 4
            and all(isinstance(o, str) for o in options)
            and answer in options
        ):
            shuffled = list(options)
            rng.shuffle(shuffled)
            questions.append(QuizQuestion(item["question"], shuffled, answer))
    return questions


class RAGPipeline:
    """Retrieve -> build grounded prompt -> generate. Mirrors the original ``query_rag``."""

    def __init__(self, retriever: Retriever, llm: LLM) -> None:
        self.retriever = retriever
        self.llm = llm

    def ask(self, question: str) -> Answer:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        sources = to_sources(self.retriever.search(question))
        if not sources:
            return Answer("The index is empty; ingest a PDF first.", [])
        prompt = build_prompt(question, format_context(sources))
        return Answer(self.llm.generate(prompt), sources)

    def quiz(self, n_questions: int = 5, rng: random.Random | None = None) -> list[QuizQuestion]:
        chunks = self.retriever.sample_chunks(n_questions, rng)
        if not chunks:
            return []
        prompt = QUIZ_TEMPLATE.format(n=n_questions, context="\n\n".join(chunks))
        return parse_quiz(self.llm.generate(prompt), rng)


def build_pipeline(settings: Settings, llm: LLM | None = None) -> RAGPipeline:
    """Wire the persisted index, local embeddings and the configured LLM together."""
    from rag_pdf_assistant.ingest import get_embeddings, open_vectorstore

    if not settings.index_dir.exists():
        raise FileNotFoundError(f"No index at {settings.index_dir}. Run `rag-pdf ingest` first.")
    store = open_vectorstore(
        settings.index_dir, settings.collection_name, get_embeddings(settings.embedding_model)
    )
    return RAGPipeline(
        Retriever(store, k=settings.top_k),
        llm or get_llm(settings.llm_provider, settings.llm_model),
    )
