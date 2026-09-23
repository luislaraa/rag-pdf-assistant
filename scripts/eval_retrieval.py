#!/usr/bin/env python3
"""Retrieval-only evaluation: page-level hit rate@k and MRR over a small labelled set.

No LLM is called, so this is free to run. Requires an index built with `rag-pdf ingest`.

    python scripts/eval_retrieval.py --k 1 3 5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from rag_pdf_assistant.config import Settings
from rag_pdf_assistant.ingest import get_embeddings, open_vectorstore
from rag_pdf_assistant.retrieve import Retriever, to_sources


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", type=Path, default=Path("eval/retrieval_questions.json"))
    parser.add_argument("--k", type=int, nargs="+", default=[1, 3, 5])
    args = parser.parse_args()

    settings = Settings.from_env()
    store = open_vectorstore(
        settings.index_dir, settings.collection_name, get_embeddings(settings.embedding_model)
    )
    retriever = Retriever(store, k=max(args.k))
    items = json.loads(args.questions.read_text())["questions"]

    ranks: list[int | None] = []
    for item in items:
        pages = [s.page for s in to_sources(retriever.search(item["question"]))]
        rank = next((i for i, p in enumerate(pages, 1) if p in item["expected_pages"]), None)
        ranks.append(rank)
        print(f"rank={rank!s:>4}  pages={pages}  {item['question']}")

    n = len(items)
    print(f"\n{n} questions, chunk_size={settings.chunk_size}, overlap={settings.chunk_overlap}")
    for k in sorted(args.k):
        hits = sum(1 for r in ranks if r is not None and r <= k)
        print(f"hit@{k}: {hits}/{n} = {hits / n:.2f}")
    mrr = sum(1 / r for r in ranks if r is not None) / n
    print(f"MRR@{max(args.k)}: {mrr:.2f}")


if __name__ == "__main__":
    main()
