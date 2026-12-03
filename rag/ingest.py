"""Load any supported file, chunk it, and print what happened at each stage.

Usage: python -m rag.ingest <file> [--max-tokens N]
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

from rag.chunk import approx_tokens, chunk_document
from rag.document import LoadError
from rag.loaders.registry import SUPPORTED, load_bytes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m rag.ingest", description=__doc__.splitlines()[0])
    parser.add_argument("file", type=Path, help=f"a {', '.join(SUPPORTED)} file")
    parser.add_argument("--max-tokens", type=int, default=500, help="chunk size limit (approx tokens)")
    args = parser.parse_args(argv)

    try:
        doc = load_bytes(args.file.read_bytes(), args.file.name, project="local", url=args.file.resolve().as_uri())
    except (LoadError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    chunks = chunk_document(doc, max_tokens=args.max_tokens)
    sizes = [approx_tokens(c.text) for c in chunks]
    print(f"loader: {doc.report.loader}")
    print(f"title: {doc.title}")
    print(f"characters: {len(doc.text)}")
    print(f"sections: {len(doc.sections)}")
    print(f"chunks: {len(chunks)}")
    if sizes:
        print(f"chunk tokens: min {min(sizes)}, median {statistics.median(sizes):g}, max {max(sizes)}")
    print(f"dropped: {', '.join(doc.report.dropped) or 'nothing'}")
    print(f"warnings: {'; '.join(doc.report.warnings) or 'none'}")
    for section in doc.sections[:3]:
        print(f"  section: {' > '.join(section.heading_path) or '(before first heading)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
