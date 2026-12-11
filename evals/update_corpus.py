"""Compare the pinned FastAPI docs with a newer commit, and move to it only on request.

Usage: python -m evals.update_corpus (--sha <40 hex> | --latest) [--write] [--report out.md]

Without `--write` nothing in the repository changes: the command fetches the other commit
into data/raw/fastapi-next, rebuilds the chunks with the production chunker and reports what
differs and which golden labels would break. With `--write` it replaces the chunks and the
vectors and moves the pin. It never edits a label and never uploads anything.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from evals.golden.schema import GoldenItem, read_items
from rag.bm25 import index_text
from rag.build_chunks import build_chunks, chunk_digest, read_chunks, write_chunks
from rag.build_vectors import write_vectors
from rag.embed import DIM, MODEL_NAME
from rag.fetch_docs import FASTAPI_REPO, fetch_fastapi_docs
from rag.qdrant_store import collection_name
from rag.types import Chunk

ROOT = Path(__file__).resolve().parents[1]
_SHA = re.compile(r"[0-9a-f]{40}")
PIN_LINE = r'(FASTAPI_SHA = ")[0-9a-f]{40}("[^\r\n]*)'
SOURCE_ROW = r"`[0-9a-f]{40}` \| \d{4}-\d{2}-\d{2}"

# What a real move to a new corpus has to redo; `--write` covers only the first line.
AFTER_WRITE = """\
Written by `--write`: data/chunks.jsonl, data/dense/, FASTAPI_SHA, data/SOURCES.md.

Still to do, in this order:
1. `python -m rag.fetch_docs`, so data/raw/fastapi holds the new commit too.
2. Relabel the broken gold items above and reread the changed ones (by hand).
3. Set the new count and digest in tests/test_fastapi_snapshot.py, and the counts in data/SOURCES.md.
4. `python -m evals.run_retrieval --systems bm25,hybrid,served --split all`, review, and commit the new baseline on its own.
5. `python -m evals.summary`.
6. Refresh the smoke caches and baseline (`python -m evals.smoke.run --env-file .env ...`): uses Groq and Gemini quota.
7. `python -m evals.presets --env-file .env`: uses Groq quota.
8. Upload the new collection before merging (docs/DEPLOYMENT.md, "Updating the corpus")."""


def _pages(chunks: list[Chunk]) -> dict[str, list[tuple]]:
    pages: dict[str, list[tuple]] = {}
    for c in chunks:
        pages.setdefault(c.source, []).append((c.id, c.heading_path, c.url, c.text))
    return pages


def _sections(chunks: list[Chunk]) -> dict[tuple[str, str], str]:
    sections: dict[tuple[str, str], str] = {}
    for c in chunks:
        sections[c.source, c.anchor] = sections.get((c.source, c.anchor), "") + c.text
    return sections


def report(old: list[Chunk], new: list[Chunk], items: list[GoldenItem], sha: str) -> str:
    before, after = _pages(old), _pages(new)
    both = before.keys() & after.keys()
    changed = sorted(p for p in both if before[p] != after[p])
    added, removed = sorted(after.keys() - before.keys()), sorted(before.keys() - after.keys())
    lines = [f"# Corpus update to `{sha}`", ""]
    if chunk_digest(old) == chunk_digest(new):
        return "\n".join(lines + ["No change to the chunks."]) + "\n"

    old_sections, new_sections = _sections(old), _sections(new)
    broken, reread = [], []
    for it in items:
        for g in it.gold:
            key = (g.source, g.anchor)
            if key not in new_sections:
                broken.append(f"- {it.id}: {g}")
            elif old_sections.get(key) != new_sections[key]:
                reread.append(f"- {it.id}: {g}")

    old_ids, new_ids = {c.id: c.text for c in old}, {c.id: c.text for c in new}
    rewritten = sum(old_ids[i] != new_ids[i] for i in old_ids.keys() & new_ids.keys())
    lines += [
        f"- pages: {len(added)} added, {len(removed)} removed, {len(changed)} changed, {len(both) - len(changed)} unchanged",
        f"- chunks: {len(old)} to {len(new)}; {len(new_ids.keys() - old_ids.keys())} new ids, "
        f"{len(old_ids.keys() - new_ids.keys())} gone, {rewritten} with new text",
        f"- digest: `{chunk_digest(old)[:12]}` to `{chunk_digest(new)[:12]}`",
        f"- vector collection: `{collection_name(old)}` to `{collection_name(new)}`",
        "",
        f"## Gold labels that no longer resolve ({len(broken)})",
        *(broken or ["None."]),
        "",
        f"## Gold sections whose text changed ({len(reread)})",
        *(reread or ["None."]),
    ]
    for title, pages in (("Pages added", added), ("Pages removed", removed), ("Pages changed", changed)):
        lines += ["", f"## {title} ({len(pages)})", *([f"- {p}" for p in pages] or ["None."])]
    return "\n".join(lines + ["", "## To apply", AFTER_WRITE]) + "\n"


def latest_sha() -> str:
    out = subprocess.run(["git", "ls-remote", FASTAPI_REPO, "HEAD"], capture_output=True, text=True, check=True).stdout
    return out.split()[0]


def _embed(chunks: list[Chunk]):
    import numpy as np

    from rag.embed import Embedder

    embedder = Embedder()
    rows = [embedder.embed_documents([index_text(c) for c in chunks[i : i + 64]]) for i in range(0, len(chunks), 64)]
    return np.concatenate(rows) if rows else np.zeros((0, DIM), dtype=np.float32)


def _sha(value: str) -> str:
    if not _SHA.fullmatch(value):
        raise argparse.ArgumentTypeError("give the full 40-character commit hash")
    return value


def _replace(path: Path, pattern: str, new: str) -> None:
    text, found = re.subn(pattern, new, path.read_bytes().decode("utf-8"), count=1)
    if not found:
        raise SystemExit(f"{path}: expected line not found; nothing after it was changed")
    path.write_bytes(text.encode("utf-8"))


def _write(root: Path, chunks: list[Chunk], vectors, sha: str) -> None:
    import fastembed

    write_chunks(chunks, root / "data" / "chunks.jsonl")
    write_vectors(root / "data" / "dense", vectors, chunks, MODEL_NAME, fastembed.__version__)
    _replace(root / "rag" / "fetch_docs.py", PIN_LINE, rf"\g<1>{sha}\g<2>")
    today = datetime.date.today().isoformat()
    _replace(root / "data" / "SOURCES.md", SOURCE_ROW, f"`{sha}` | {today}")


def main(argv: list[str] | None = None, *, root: Path = ROOT, fetch: Callable = fetch_fastapi_docs,
         latest: Callable[[], str] = latest_sha, embed: Callable = _embed) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.update_corpus", description=__doc__.splitlines()[0])
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument("--sha", type=_sha, help="upstream commit to compare with")
    which.add_argument("--latest", action="store_true", help="compare with the upstream default branch")
    parser.add_argument("--write", action="store_true", help="replace the chunks and vectors and move the pin")
    parser.add_argument("--report", type=Path, help="also save the report here")
    args = parser.parse_args(argv)

    sha = args.sha or _sha(latest())
    checkout = fetch(root / "data" / "raw" / "fastapi-next", sha)
    old = read_chunks(root / "data" / "chunks.jsonl")
    new = build_chunks(checkout, "fastapi")
    if not new:
        print("The fetched commit yields no chunks: its layout differs or the fetch failed. Nothing changed.", file=sys.stderr)
        return 1
    items = [i for path in sorted((root / "evals" / "golden").glob("v*/items.jsonl")) for i in read_items(path)]
    text = report(old, new, items, sha)
    print(text)
    if args.report:
        args.report.write_text(text, encoding="utf-8", newline="\n")
    if args.write and chunk_digest(old) != chunk_digest(new):
        _write(root, new, embed(new), sha)  # embed first: a model failure leaves the files alone
        print("Written. Follow the steps under 'To apply'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
