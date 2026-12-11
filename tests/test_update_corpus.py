"""Moving the corpus to a newer upstream commit: what the report says and what gets written."""

from pathlib import Path

import numpy as np
import pytest

from evals.golden.schema import GoldenItem, GoldRef, write_items
from evals.update_corpus import main
from rag.build_chunks import build_chunks, chunk_digest, read_chunks, write_chunks
from rag.dense import DenseIndex
from rag.embed import DIM, MODEL_NAME
from rag.qdrant_store import collection_name

OLD_SHA, NEW_SHA = "a" * 40, "b" * 40
DOC = "docs/en/docs/"

OLD = {
    "kept.md": "# Kept\n\n## Same\n\nNothing changes here.\n",
    "edited.md": "# Edited\n\n## Rewritten\n\nThe old words.\n\n## Dropped\n\nSoon gone.\n",
    "removed.md": "# Removed\n\n## Bye\n\nThis page goes away.\n",
}
NEW = {
    "kept.md": OLD["kept.md"],
    "edited.md": "# Edited\n\n## Rewritten\n\nThe new words.\n",
    "added.md": "# Added\n\n## Hello\n\nA new page.\n",
}


def tree(root: Path, pages: dict) -> Path:
    for rel, text in pages.items():
        path = root / DOC / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
    return root


def item(n, *gold):
    return GoldenItem(id=f"q{n}", question=f"Question {n}?", category="single-hop", phrasing="paraphrase", split="dev",
                      gold=tuple(GoldRef(DOC + s, a) for s, a in gold), label_origin="claude-drafted", status="reviewed",
                      drafted_by="test", docs_version=OLD_SHA)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    chunks = build_chunks(tree(tmp_path / "old", OLD), "fastapi")
    write_chunks(chunks, root / "data" / "chunks.jsonl")
    (root / "data" / "SOURCES.md").write_text(f"| FastAPI | x | `{OLD_SHA}` | 2026-01-01 | MIT |\n", encoding="utf-8")
    (root / "rag").mkdir()
    (root / "rag" / "fetch_docs.py").write_text(f'FASTAPI_SHA = "{OLD_SHA}"  # pinned\n', encoding="utf-8")
    (root / "evals" / "golden" / "v0").mkdir(parents=True)
    write_items([item(1, ("kept.md", "same")), item(2, ("removed.md", "bye")), item(3, ("edited.md", "rewritten")),
                 item(4, ("edited.md", "dropped"), ("kept.md", "same"))], root / "evals" / "golden" / "v0" / "items.jsonl")
    tree(tmp_path / "new", NEW)
    return root


def fake_embed(chunks):
    vectors = np.zeros((len(chunks), DIM), dtype=np.float32)
    vectors[:, 0] = 1
    return vectors


def run(repo, *argv, source="new"):
    fetched = []

    def fetch(dest, sha):
        fetched.append((dest, sha))
        return repo.parent / source

    out = repo.parent / "report.md"
    code = main([*argv, "--report", str(out)], root=repo, fetch=fetch, latest=lambda: NEW_SHA, embed=fake_embed)
    return code, (out.read_text(encoding="utf-8") if out.exists() else ""), fetched


def snapshot(repo):
    return {p.relative_to(repo).as_posix(): p.read_bytes() for p in sorted(repo.rglob("*")) if p.is_file()}


def test_a_dry_run_reports_the_difference_and_writes_nothing(repo):
    before = snapshot(repo)
    code, report, fetched = run(repo, "--sha", NEW_SHA)
    assert code == 0 and snapshot(repo) == before
    assert fetched == [(repo / "data" / "raw" / "fastapi-next", NEW_SHA)]  # never the pinned checkout
    assert "pages: 1 added, 1 removed, 1 changed, 1 unchanged" in report
    old = read_chunks(repo / "data" / "chunks.jsonl")
    new = build_chunks(repo.parent / "new", "fastapi")
    assert collection_name(old) in report and collection_name(new) in report


def test_the_report_names_labels_that_break_and_labels_to_reread(repo):
    _, report, _ = run(repo, "--latest")
    broken = report.split("## Gold labels that no longer resolve")[1].split("##")[0]
    assert "q2" in broken and "removed.md#bye" in broken and "q4" in broken and "edited.md#dropped" in broken
    assert "q1" not in broken and "q3" not in broken
    reread = report.split("## Gold sections whose text changed")[1].split("##")[0]
    assert "q3" in reread and "q1" not in reread


def test_write_moves_the_pin_and_leaves_vectors_that_load(repo):
    labels = (repo / "evals" / "golden" / "v0" / "items.jsonl").read_bytes()
    code, report, _ = run(repo, "--sha", NEW_SHA, "--write")
    chunks = read_chunks(repo / "data" / "chunks.jsonl")
    assert code == 0 and chunk_digest(chunks) == chunk_digest(build_chunks(repo.parent / "new", "fastapi"))
    assert len(DenseIndex.load(repo / "data" / "dense", chunks)) == len(chunks)
    assert f'FASTAPI_SHA = "{NEW_SHA}"  # pinned' in (repo / "rag" / "fetch_docs.py").read_text(encoding="utf-8")
    assert NEW_SHA in (repo / "data" / "SOURCES.md").read_text(encoding="utf-8")
    assert (repo / "evals" / "golden" / "v0" / "items.jsonl").read_bytes() == labels  # labels are the owner's


def test_an_unchanged_corpus_is_left_alone(repo, tmp_path):
    before = snapshot(repo)
    code, report, _ = run(repo, "--sha", NEW_SHA, "--write", source="old")
    assert code == 0 and snapshot(repo) == before and "No change to the chunks." in report


def test_an_empty_checkout_is_refused(repo):
    (repo.parent / "empty" / DOC).mkdir(parents=True)
    before = snapshot(repo)
    code, _, _ = run(repo, "--sha", NEW_SHA, "--write", source="empty")
    assert code != 0 and snapshot(repo) == before


@pytest.mark.parametrize("bad", ["master", "--upload-pack=x", "abc123", "B" * 40 + "x"])
def test_only_a_full_commit_hash_reaches_git(repo, bad):
    with pytest.raises(SystemExit):
        run(repo, f"--sha={bad}")


def test_the_real_pin_lines_are_the_ones_write_looks_for():
    import re

    from evals import update_corpus
    from rag.fetch_docs import FASTAPI_SHA

    assert re.search(update_corpus.PIN_LINE, (update_corpus.ROOT / "rag" / "fetch_docs.py").read_text(encoding="utf-8"))
    (found,) = re.findall(update_corpus.SOURCE_ROW, (update_corpus.ROOT / "data" / "SOURCES.md").read_text(encoding="utf-8"))
    assert FASTAPI_SHA in found
