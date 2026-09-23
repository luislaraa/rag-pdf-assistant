# RAG PDF Assistant

[![CI](https://github.com/luislaraa/rag-pdf-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/luislaraa/rag-pdf-assistant/actions/workflows/ci.yml)

Ask questions about a PDF and get answers grounded in the document, with page-level citations.
Retrieval-augmented generation (RAG) with local MiniLM embeddings, a Chroma vector index, and
a pluggable LLM (Gemini by default, Claude via the Anthropic API or Amazon Bedrock optional),
served through a Streamlit chat UI or a small CLI.

This project started as my GenAI final project for the **MSc in Big Data Science at
Universidad de Navarra (2025)**. It keeps the original design (PyPDF, 500/100 character
chunks, `all-MiniLM-L6-v2`, Chroma, top-3 retrieval, a guard-railed prompt, a quiz generator)
and turns the four-script prototype into a typed, tested package.

## Features

- **Grounded answers with sources**: every answer lists the retrieved chunks with page numbers.
- **Guardrails in the prompt**: answer only from context, say so when the answer is not there,
  no medical/legal/financial advice, ask for clarification on ambiguous questions.
- **Self-assessment quiz**: multiple-choice questions generated from random chunks.
- **Pluggable LLM**: `LLM_PROVIDER=gemini | anthropic | bedrock`; adding one is a class with
  a single `generate(prompt) -> str` method.
- **Runs locally**: embeddings and the vector index live on your machine; only the final
  prompt (question + top-k chunks) is sent to the LLM provider.

## Architecture

```mermaid
flowchart LR
    subgraph Ingest ["Ingest (offline, once per document)"]
        PDF[PDF] --> Load["load_pdf<br/>pypdf, per page"]
        Load --> Split["split_documents<br/>500 chars, 100 overlap"]
        Split --> Embed1["MiniLM-L6-v2<br/>embeddings"]
        Embed1 --> DB[(Chroma<br/>cosine index)]
    end

    subgraph Query ["Query (per question)"]
        Q[Question] --> Embed2[MiniLM-L6-v2]
        Embed2 --> Search["Retriever<br/>top-k similarity"]
        DB --> Search
        Search --> Prompt["build_prompt<br/>context + guardrails"]
        Prompt --> LLM{{"LLM provider<br/>Gemini / Claude / Bedrock"}}
        LLM --> A["Answer + cited sources"]
    end

    A --> UI["Streamlit UI / CLI"]
```

| Module | Responsibility |
| --- | --- |
| `ingest.py` | PDF to page documents, chunking, embedding, (re)building the Chroma collection |
| `retrieve.py` | Top-k search, `Source` objects, numbered context formatting, chunk sampling |
| `generate.py` | Prompt templates, `RAGPipeline.ask()` / `.quiz()`, quiz JSON validation |
| `llm.py` | `LLM` protocol and the Gemini, Anthropic and Bedrock adapters |
| `app.py` / `cli.py` | Streamlit chat + quiz pages; `rag-pdf ingest` / `rag-pdf ask` |
| `config.py` | All settings from environment variables |

## Quickstart

Requires Python 3.10+.

```bash
git clone https://github.com/luislaraa/rag-pdf-assistant.git
cd rag-pdf-assistant
python -m venv .venv && source .venv/bin/activate
pip install -e .                      # add ".[anthropic]" or ".[bedrock]" for Claude

python scripts/download_sample.py     # fetches an openly licensed paper into data/sample.pdf
rag-pdf ingest                        # chunks + embeds + indexes it (first run downloads MiniLM)

cp .env.example .env                  # then set GEMINI_API_KEY (or another provider)
streamlit run src/rag_pdf_assistant/app.py
```

Or from the terminal:

```bash
rag-pdf ask "What are the two branches of logits-based fusion?"
```

To use your own document: `rag-pdf ingest --pdf path/to/file.pdf` (and set `RAG_PDF_PATH`
so the UI shows its name).

### Configuration

All settings are environment variables (see [`.env.example`](.env.example)). API keys are read
from the environment only and are never logged or stored.

| Variable | Default | Notes |
| --- | --- | --- |
| `LLM_PROVIDER` | `gemini` | `gemini`, `anthropic` or `bedrock` |
| `LLM_MODEL` | provider default | `gemini-2.5-flash`, `claude-sonnet-5`, `eu.anthropic.claude-sonnet-5` |
| `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` / `AWS_REGION` | | Credentials for the chosen provider (Bedrock uses the standard AWS credential chain) |
| `RAG_PDF_PATH` | `data/sample.pdf` | |
| `RAG_INDEX_DIR` | `data/chroma_index` | |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `500` / `100` | Characters |
| `RAG_TOP_K` | `3` | Chunks passed to the LLM |

## How retrieval works

1. **Parsing.** `pypdf` extracts text page by page; each page becomes a document tagged with
   its file name and 1-based page number. Pages without extractable text are skipped.
2. **Chunking.** `RecursiveCharacterTextSplitter` cuts pages into ~500-character chunks with a
   100-character overlap, preferring paragraph and sentence boundaries, so an idea split
   across a boundary still appears whole in one chunk. Page metadata is kept on every chunk.
3. **Embedding.** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, runs on CPU) maps
   each chunk to a normalised vector. The same model embeds the question at query time.
4. **Indexing.** Vectors go into a persistent Chroma collection using cosine distance
   (HNSW). Re-ingesting rebuilds the collection, so chunks are never duplicated.
5. **Search and prompting.** The question is embedded, the `k` nearest chunks are
   retrieved, and they are numbered `[Source 1..k]` in the prompt together with the
   guardrails. The model is asked to cite the sources it uses; the UI shows the same chunks
   with page numbers and distances so the answer can be checked.

## Evaluation

`scripts/eval_retrieval.py` measures retrieval alone (no LLM calls, so it is free): for 12
hand-written questions about the sample paper, it checks whether a chunk from the page that
contains the answer is retrieved.

```bash
python scripts/eval_retrieval.py --k 1 3 5
```

Results on arXiv:2407.13193v4 (MiniLM-L6-v2, cosine):

| Chunking | Chunks | hit@1 | hit@3 | hit@5 | MRR@5 |
| --- | --- | --- | --- | --- | --- |
| 500 / 100 (default) | 509 | 0.50 | 0.75 | 0.92 | 0.66 |
| 1000 / 200 | 243 | 0.67 | 0.67 | 0.75 | 0.68 |

Takeaways: smaller chunks recall more with k >= 3, larger chunks put the right page first more
often. With the default settings the right page is in the top 3 for 3 out of 4 questions,
which is what the LLM sees. Twelve questions is a sanity check, not a benchmark. Evaluating
answer quality (faithfulness, answer relevance) needs an LLM judge or human labels and is
not included yet.

## Tests

```bash
pip install -e ".[dev,anthropic]"
pytest          # offline: fake embeddings, mocked LLM clients, a generated in-memory PDF
ruff check . && ruff format --check .
```

CI (GitHub Actions) runs the same on Python 3.11 and 3.12.

## Limitations

- **Text-only PDFs.** Scanned pages, tables and figures are not parsed (no OCR or layout
  model); multi-column layouts can interleave text.
- **Dense retrieval only.** No keyword/BM25 hybrid and no re-ranker, so exact terms such as
  acronyms or IDs can be missed.
- **Single document, single turn.** One index per PDF; follow-up questions do not use chat
  history for retrieval.
- **English-centric embeddings.** MiniLM-L6-v2 is trained mostly on English. The prompt asks
  the model to answer in the question's language, but retrieval quality in other languages
  is lower (a multilingual model can be set via `RAG_EMBEDDING_MODEL`).
- **Guardrails are prompt-level.** They reduce but do not guarantee against hallucination or
  unsafe output, and retrieved text is not screened for prompt injection.
- **Quiz quality** depends on the model returning valid JSON; invalid items are dropped.

## What changed from the original MSc prototype

- Four scripts refactored into a typed package (`ingest` / `retrieve` / `generate` / `llm` /
  `app`), configured via environment variables instead of hard-coded paths.
- LLM made pluggable; the deprecated `google-generativeai` SDK and retired `gemini-1.5-flash`
  replaced by `google-genai` with a configurable model. Optional Claude adapters added.
- LangChain imports moved to the maintained `langchain-chroma` / `langchain-huggingface`
  packages; the Tkinter window replaced by a CLI; the Streamlit UI became a chat with history
  and a quiz page (the quiz generator existed but was not wired into the UI).
- Fixes: quiz chunk sampling flattened strings into characters; re-ingesting duplicated
  chunks; page numbers were 0-based; the prompt asked the model to both keep the correct
  option first and shuffle (now shuffled in code).
- The copyrighted course PDF was replaced by an openly licensed paper fetched at setup time;
  added tests, CI, and the retrieval evaluation.

## Sample document and licence

The sample document is not stored in this repository. `scripts/download_sample.py` checks
the licence in arXiv's metadata before downloading and only accepts CC BY, CC BY-SA or CC0.
The default is:

> Shangyu Wu, Ying Xiong, Yufei Cui, et al. *Retrieval-Augmented Generation for Natural
> Language Processing: A Survey.* arXiv:2407.13193v4.
> Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
