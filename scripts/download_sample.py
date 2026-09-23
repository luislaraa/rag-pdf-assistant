#!/usr/bin/env python3
"""Download an openly licensed sample PDF from arXiv into ``data/sample.pdf``.

The licence is checked against arXiv's OAI-PMH metadata *before* downloading, and the
script refuses anything that is not Creative Commons BY / BY-SA / CC0.

Default document (pinned version, so page numbers in eval/ stay stable):
    Wu, S. et al. "Retrieval-Augmented Generation for Natural Language Processing:
    A Survey", arXiv:2407.13193v4, licensed CC BY 4.0.

Standard library only, so it runs before installing the project.
"""

from __future__ import annotations

import argparse
import re
import sys
import urllib.request
from pathlib import Path

DEFAULT_ID = "2407.13193"
DEFAULT_VERSION = "v4"
OAI_URL = (
    "https://oaipmh.arxiv.org/oai?verb=GetRecord&identifier=oai:arXiv.org:{id}&metadataPrefix=arXiv"
)
PDF_URL = "https://arxiv.org/pdf/{id}{version}"
ALLOWED_LICENCES = (
    "creativecommons.org/licenses/by/",
    "creativecommons.org/licenses/by-sa/",
    "creativecommons.org/publicdomain/zero/",
)
USER_AGENT = "rag-pdf-assistant/0.2 (sample downloader)"


def _get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (fixed https hosts)
        return resp.read()


def parse_metadata(xml: str) -> tuple[str | None, str | None]:
    """Return (title, licence URL) from an arXiv OAI-PMH record."""

    def first(tag: str) -> str | None:
        m = re.search(rf"<{tag}>\s*(.*?)\s*</{tag}>", xml, flags=re.S)
        return re.sub(r"\s+", " ", m.group(1)) if m else None

    return first("title"), first("license")


def is_open_licence(licence: str | None) -> bool:
    return bool(licence) and any(allowed in licence for allowed in ALLOWED_LICENCES)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arxiv-id", default=DEFAULT_ID)
    parser.add_argument("--version", default=DEFAULT_VERSION, help="e.g. v4; '' for latest")
    parser.add_argument("--out", type=Path, default=Path("data/sample.pdf"))
    parser.add_argument("--force", action="store_true", help="Overwrite an existing file")
    args = parser.parse_args(argv)

    if args.out.exists() and not args.force:
        print(f"{args.out} already exists (use --force to re-download).")
        return 0

    title, licence = parse_metadata(_get(OAI_URL.format(id=args.arxiv_id)).decode("utf-8"))
    print(f"arXiv:{args.arxiv_id}{args.version} - {title}\nLicence: {licence}")
    if not is_open_licence(licence):
        print("Refusing to download: licence is not CC BY / BY-SA / CC0.", file=sys.stderr)
        return 1

    pdf = _get(PDF_URL.format(id=args.arxiv_id, version=args.version))
    if not pdf.startswith(b"%PDF"):
        print("Downloaded file is not a PDF.", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(pdf)
    print(f"Saved {len(pdf) / 1e6:.1f} MB to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
