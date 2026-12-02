from pathlib import Path

import pytest

from rag.space_bundle import MARKER, build_bundle

REPO = Path(__file__).resolve().parents[1]


def _fake_repo(root: Path) -> Path:
    files = {
        "Dockerfile": "FROM python:3.12-slim\n",
        "pyproject.toml": "[project]\n",
        "constraints.txt": "x==1\n",
        "rag/__init__.py": "",
        "rag/config.py": "X = 1\n",
        "rag/__pycache__/config.cpython-312.pyc": "bytes",
        "backend/__init__.py": "",
        "backend/app.py": "Y = 1\n",
        "data/chunks.jsonl": "{}\n",
        "data/LICENSE-fastapi.txt": "MIT\n",
        "data/SOURCES.md": "sources\n",
        "deploy/space/README.md": "---\nsdk: docker\n---\n",
        # decoys that must never ship
        ".env": "GROQ_API_KEY=secret\n",
        "data/raw/fastapi/x.md": "raw\n",
        "tests/t.py": "test\n",
        "docs/d.md": "doc\n",
        "frontend/f.ts": "ts\n",
    }
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
    return root


def _rels(out: Path) -> set[str]:
    return {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}


def test_bundle_contains_required_files(tmp_path: Path):
    out = tmp_path / "dist"
    build_bundle(_fake_repo(tmp_path / "repo"), out)
    rels = _rels(out)
    for required in [
        "Dockerfile",
        "pyproject.toml",
        "constraints.txt",
        "README.md",
        "rag/config.py",
        "backend/app.py",
        "data/chunks.jsonl",
        "data/LICENSE-fastapi.txt",
    ]:
        assert required in rels
    assert (out / "README.md").read_text(encoding="utf-8").startswith("---\nsdk: docker")


def test_bundle_excludes_secrets_raw_data_tests_docs_frontend_and_bytecode(tmp_path: Path):
    out = tmp_path / "dist"
    build_bundle(_fake_repo(tmp_path / "repo"), out)
    rels = _rels(out)
    assert not any(r.startswith((".env", "data/raw", "tests/", "docs/", "frontend/")) for r in rels)
    assert not any("__pycache__" in r or r.endswith(".pyc") for r in rels)
    assert "data/SOURCES.md" not in rels


def test_bundle_refuses_non_empty_directory_it_did_not_create(tmp_path: Path):
    out = tmp_path / "precious"
    out.mkdir()
    (out / "keep.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError):
        build_bundle(_fake_repo(tmp_path / "repo"), out)
    assert (out / "keep.txt").exists()


def test_bundle_rebuild_replaces_stale_files(tmp_path: Path):
    repo = _fake_repo(tmp_path / "repo")
    out = tmp_path / "dist"
    build_bundle(repo, out)
    (out / "stale.txt").write_text("old", encoding="utf-8")
    build_bundle(repo, out)
    assert not (out / "stale.txt").exists()
    assert (out / MARKER).exists()


def test_dockerfile_builds_index_as_app_user_and_runs_factory():
    text = (REPO / "Dockerfile").read_text(encoding="utf-8")
    assert text.index("USER user") < text.index("python -m rag.build_index")
    assert text.index("chown user:user /home/user/app") < text.index("WORKDIR /home/user/app")
    assert "-c constraints.txt" in text
    assert "PYTHONUNBUFFERED=1" in text
    assert "backend.app:build_app --factory" in text
    # Render injects PORT; the HF-style default 7860 is used when it is unset.
    assert "--port ${PORT:-7860}" in text
    assert "exec uvicorn" in text  # uvicorn is PID 1 and receives SIGTERM


def test_render_blueprint_uses_free_docker_plan_and_unsynced_key():
    text = (REPO / "render.yaml").read_text(encoding="utf-8")
    assert "runtime: docker" in text
    assert "plan: free" in text
    assert "healthCheckPath: /health" in text
    assert "key: GROQ_API_KEY" in text
    assert "sync: false" in text  # value is entered in the dashboard, never committed
    assert "gsk_" not in text
    # Values the owner edits in the dashboard must not be reapplied from YAML on each sync.
    origin = text[text.index("key: ALLOWED_ORIGIN"):]
    assert origin.splitlines()[1].strip() == "sync: false"
    assert "key: TRUSTED_PROXY_HOPS" in text
    per_ip = text[text.index("key: PER_IP_PER_MINUTE"):]
    assert per_ip.splitlines()[1].strip() == 'value: "5"'  # three example clicks fit in a minute
    cap = text[text.index("key: DAILY_CAP"):]
    assert cap.splitlines()[1].strip() == 'value: "100"'
    assert "buildFilter:" in text and "frontend" not in text.split("buildFilter:")[1]
