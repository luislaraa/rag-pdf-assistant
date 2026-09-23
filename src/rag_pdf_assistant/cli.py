"""Command-line interface: ``rag-pdf ingest`` and ``rag-pdf ask "..."``.

Replaces the original Tkinter window as the lightweight, non-browser front end.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from rag_pdf_assistant.config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-pdf", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Chunk, embed and index a PDF")
    p_ingest.add_argument("--pdf", type=Path, help="PDF to index (default: RAG_PDF_PATH)")

    p_ask = sub.add_parser("ask", help="Ask a question about the indexed PDF")
    p_ask.add_argument("question")
    p_ask.add_argument("-k", type=int, help="Number of chunks to retrieve")

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "ingest":
        from rag_pdf_assistant.ingest import ingest

        if args.pdf:
            settings = replace(settings, pdf_path=args.pdf)
        n = ingest(settings)
        print(f"Indexed {n} chunks from {settings.pdf_path} into {settings.index_dir}")
        return 0

    from rag_pdf_assistant.generate import build_pipeline

    if args.k:
        settings = replace(settings, top_k=args.k)
    result = build_pipeline(settings).ask(args.question)
    print(result.answer, "\n\nSources:")
    for i, src in enumerate(result.sources, start=1):
        print(f"  [{i}] page {src.page} ({src.source}): {src.snippet[:120]!r}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
