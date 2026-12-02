"""Copy exactly the files the Hugging Face Space needs into a deploy folder.

Usage: python -m rag.space_bundle dist/space

An allowlist, not a denylist: secrets (.env), raw docs, tests, docs and the frontend can
never ship by accident. The output folder is wiped only if this script created it.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

MARKER = ".space-bundle"

FILES = {
    "Dockerfile": "Dockerfile",
    "pyproject.toml": "pyproject.toml",
    "constraints.txt": "constraints.txt",
    "data/chunks.jsonl": "data/chunks.jsonl",
    "data/LICENSE-fastapi.txt": "data/LICENSE-fastapi.txt",
    "deploy/space/README.md": "README.md",
}
PACKAGES = ("rag", "backend")


def _prepare(out_dir: Path) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        if not (out_dir / MARKER).exists():
            raise ValueError(f"{out_dir} is not empty and was not created by space_bundle; refusing to overwrite")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / MARKER).write_text("created by rag.space_bundle\n", encoding="utf-8")


def build_bundle(repo_root: Path, out_dir: Path) -> list[Path]:
    _prepare(out_dir)
    written: list[Path] = []
    for src_rel, dst_rel in FILES.items():
        dst = out_dir / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo_root / src_rel, dst)
        written.append(dst)
    for package in PACKAGES:
        for src in sorted((repo_root / package).rglob("*.py")):
            if "__pycache__" in src.parts:
                continue
            dst = out_dir / src.relative_to(repo_root)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
            written.append(dst)
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("dist/space")
    files = build_bundle(Path.cwd(), target)
    for f in files:
        print(f.relative_to(target).as_posix())
    print(f"{len(files)} files in {target}")
