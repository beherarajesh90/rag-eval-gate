"""Fetch the FastAPI docs at a pinned commit.

Usage: python -m rag.fetch_docs [dest]   (default dest: data/raw/fastapi)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

FASTAPI_REPO = "https://github.com/fastapi/fastapi.git"
FASTAPI_SHA = "7249dc22a18a6292dc784876fd2d9853cead2cf7"  # master HEAD on 2026-12-02

ENGLISH_DOCS = Path("docs") / "en" / "docs"

# P0 exclusions (see docs/DECISIONS.md, Task 2 findings):
# release-notes.md is ~48% of the corpus and would dominate BM25 (kept for P1 version questions);
# reference/ pages are mkdocstrings stubs whose content lives in Python docstrings.
DEFAULT_EXCLUDES: tuple[str, ...] = ("release-notes.md", "reference/")


def _is_excluded(rel: str, exclude: tuple[str, ...]) -> bool:
    return any(rel == e or (e.endswith("/") and rel.startswith(e)) for e in exclude)


def select_markdown_files(repo_root: Path, exclude: tuple[str, ...] = ()) -> list[Path]:
    """Sorted English markdown pages under docs/en/docs; translations are never included.

    `exclude` entries are paths relative to docs/en/docs: an exact file path, or a folder
    prefix ending in "/".
    """
    docs_dir = repo_root / ENGLISH_DOCS
    files = [
        p
        for p in docs_dir.rglob("*.md")
        if p.is_file() and not _is_excluded(p.relative_to(docs_dir).as_posix(), exclude)
    ]
    return sorted(files, key=lambda p: p.relative_to(repo_root).as_posix())


def _git(args: list[str], cwd: Path) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True)


def fetch_fastapi_docs(dest: Path, sha: str) -> Path:
    """Sparse, blobless clone of FastAPI with only docs/en and docs_src, checked out at `sha`."""
    dest.mkdir(parents=True, exist_ok=True)
    if not (dest / ".git").exists():
        _git(["clone", "--filter=blob:none", "--no-checkout", FASTAPI_REPO, "."], dest)
        _git(["sparse-checkout", "set", "docs/en", "docs_src"], dest)
    _git(["fetch", "--filter=blob:none", "origin", sha], dest)
    _git(["checkout", "--detach", sha], dest)
    return dest


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/raw/fastapi")
    root = fetch_fastapi_docs(target, FASTAPI_SHA)
    print(f"fetched {FASTAPI_SHA} into {root}: {len(select_markdown_files(root))} pages")
