from pathlib import Path

import pytest
from pdf_fixtures import make_pdf

from rag.document import LoadError
from rag.ingest import main
from rag.loaders.registry import SUPPORTED, load_bytes


@pytest.mark.parametrize(
    ("filename", "data", "loader"),
    [
        ("notes.md", b"# T\nbody\n", "markdown"),
        ("NOTES.MARKDOWN", b"# T\nbody\n", "markdown"),
        ("paper.PDF", None, "pdf"),
        ("page.html", b"<html><body><h1>T</h1><p>x</p></body></html>", "html"),
        ("page.htm", b"<html><body><p>x</p></body></html>", "html"),
    ],
)
def test_dispatch_by_suffix(filename, data, loader):
    data = data if data is not None else make_pdf([["pdf text"]])
    doc = load_bytes(data, filename)
    assert doc.report.loader == loader
    assert doc.source == filename
    assert doc.project == "upload"


def test_unknown_suffix_lists_supported_types():
    with pytest.raises(LoadError) as e:
        load_bytes(b"x", "sheet.xlsx")
    for suffix in SUPPORTED:
        assert suffix in str(e.value)


def test_markdown_upload_strips_front_matter():
    doc = load_bytes(b"---\ntitle: x\n---\n# T\nbody\n", "a.md")
    assert doc.text.startswith("# T")


def test_invalid_utf8_markdown_is_replaced_with_warning():
    doc = load_bytes(b"# T\ncaf\xe9\n", "a.md")
    assert "�" in doc.text
    assert "invalid UTF-8 replaced" in doc.report.warnings


def test_ingest_cli_prints_report(tmp_path: Path, capsys):
    f = tmp_path / "guide.md"
    f.write_text("# Guide\nintro\n\n## Install\nsteps\n", encoding="utf-8")
    assert main([str(f)]) == 0
    out = capsys.readouterr().out
    assert "loader: markdown" in out
    assert "title: Guide" in out
    assert "sections: 2" in out
    assert "chunks: 2" in out
    assert "Guide > Install" in out


def test_ingest_cli_exit_code_on_corrupt_pdf(tmp_path: Path, capsys):
    f = tmp_path / "bad.pdf"
    f.write_bytes(b"%PDF-1.4 garbage")
    assert main([str(f)]) == 1
    assert "Could not read this PDF" in capsys.readouterr().err


def test_chat_startup_does_not_import_loader_libraries():
    import subprocess
    import sys

    code = "import sys, backend.app, rag.pipeline, rag.hybrid; print(sorted(m for m in ('pypdf', 'bs4', 'fastembed', 'onnxruntime') if m in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


GUIDE = "# Guide\nintro\n\n## Install\n" + " ".join(f"Step {i} installs a package." for i in range(60)) + "\n"


def test_cli_strategy_and_size(tmp_path: Path, capsys):
    from rag.chunkers import chunk

    f = tmp_path / "guide.md"
    f.write_text(GUIDE, encoding="utf-8")
    assert main([str(f), "--strategy", "fixed", "--size", "64", "--overlap", "8"]) == 0
    out = capsys.readouterr().out
    expected = len(chunk(load_bytes(GUIDE.encode(), "guide.md"), "fixed", size=64, overlap=8))
    assert "strategy: fixed" in out
    assert f"chunks: {expected}" in out
    assert "coverage:" in out and "cross-section chunks:" in out
    assert "split code blocks:" in out and "split tables:" in out


def test_cli_compare_lists_every_live_strategy(tmp_path: Path, capsys):
    from rag.chunkers import LIVE_STRATEGIES

    f = tmp_path / "guide.md"
    f.write_text(GUIDE, encoding="utf-8")
    assert main([str(f), "--compare", "--size", "64"]) == 0
    lines = capsys.readouterr().out.splitlines()
    for name in LIVE_STRATEGIES:
        assert any(line.startswith(name) for line in lines), name


def test_cli_compare_shows_na_for_pdf_code_blocks(tmp_path: Path, capsys):
    f = tmp_path / "a.pdf"
    f.write_bytes(make_pdf([["page text here"]]))
    assert main([str(f), "--compare"]) == 0
    assert "n/a" in capsys.readouterr().out


def test_cli_invalid_parameters_exit_2(tmp_path: Path, capsys):
    f = tmp_path / "guide.md"
    f.write_text(GUIDE, encoding="utf-8")
    assert main([str(f), "--size", "8"]) == 2
    assert "error:" in capsys.readouterr().err


class _FakeEmbedder:
    def __init__(self, *args, **kwargs):
        pass

    def embed_documents(self, texts):
        import numpy as np

        return np.array([[1.0, float("Install" in t)] for t in texts])


def test_cli_semantic_strategy_uses_embedder(tmp_path: Path, capsys, monkeypatch):
    import rag.embed

    monkeypatch.setattr(rag.embed, "Embedder", _FakeEmbedder)
    f = tmp_path / "guide.md"
    f.write_text(GUIDE, encoding="utf-8")
    assert main([str(f), "--strategy", "semantic", "--size", "64"]) == 0
    assert "strategy: semantic" in capsys.readouterr().out


def test_cli_compare_semantic_adds_row(tmp_path: Path, capsys, monkeypatch):
    import rag.embed

    monkeypatch.setattr(rag.embed, "Embedder", _FakeEmbedder)
    f = tmp_path / "guide.md"
    f.write_text(GUIDE, encoding="utf-8")
    assert main([str(f), "--compare", "--semantic", "--size", "64"]) == 0
    assert any(line.startswith("semantic") for line in capsys.readouterr().out.splitlines())
