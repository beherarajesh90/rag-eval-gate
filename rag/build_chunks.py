"""Build data/chunks.jsonl from the fetched docs.

Usage: python -m rag.build_chunks   (reads data/raw/fastapi, writes data/chunks.jsonl)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict
from pathlib import Path

from rag.chunk import chunk_document
from rag.document import Document
from rag.fetch_docs import DEFAULT_EXCLUDES, ENGLISH_DOCS, select_markdown_files
from rag.loaders.markdown import load_markdown
from rag.types import Chunk

# Citation links point at the rendered docs site: GitHub does not render the mkdocs
# `{ #id }` heading ids or the code-include directives. The live site can drift from the
# pinned SHA; `source` + `anchor` stay the stable key for gold labels.
DOCS_SITE = "https://fastapi.tiangolo.com/"


def page_url_for(source: str) -> str:
    rel = source.removeprefix(ENGLISH_DOCS.as_posix() + "/")
    if rel == "index.md":
        path = ""
    elif rel.endswith("/index.md"):
        path = rel.removesuffix("index.md")
    else:
        path = rel.removesuffix(".md") + "/"
    return DOCS_SITE + path


def load_documents(repo_root: Path, project: str, exclude: tuple[str, ...] = DEFAULT_EXCLUDES) -> list[Document]:
    docs: list[Document] = []
    for md in select_markdown_files(repo_root, exclude):
        source = md.relative_to(repo_root).as_posix()
        docs.append(
            load_markdown(
                md.read_text(encoding="utf-8"),
                project=project,
                source=source,
                url=page_url_for(source),
                repo_root=repo_root,
            )
        )
    return docs


def build_chunks(repo_root: Path, project: str, exclude: tuple[str, ...] = DEFAULT_EXCLUDES) -> list[Chunk]:
    return [c for doc in load_documents(repo_root, project, exclude) for c in chunk_document(doc)]


def chunk_digest(chunks: Iterable[Chunk]) -> str:
    """sha256 over the fields that live citations depend on (spans excluded). The FastAPI
    snapshot test and the dense vectors' metadata both key on it."""
    h = hashlib.sha256()
    for c in chunks:
        record = [c.id, c.project, c.source, list(c.heading_path), c.anchor, c.url, c.text]
        h.update((json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8"))
    return h.hexdigest()


def write_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c), ensure_ascii=False) + "\n")


def read_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                d = json.loads(line)
                d["heading_path"] = tuple(d["heading_path"])
                chunks.append(Chunk(**d))
    return chunks


if __name__ == "__main__":
    out = Path("data/chunks.jsonl")
    built = build_chunks(Path("data/raw/fastapi"), "fastapi")
    write_chunks(built, out)
    print(f"wrote {len(built)} chunks to {out} ({out.stat().st_size / 1e6:.2f} MB)")
