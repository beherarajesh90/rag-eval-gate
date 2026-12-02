# Data sources

| Project | Repository | Pinned commit | Fetched | Licence |
|---|---|---|---|---|
| FastAPI | https://github.com/fastapi/fastapi | `7249dc22a18a6292dc784876fd2d9853cead2cf7` | 2026-12-02 | MIT, text in `LICENSE-fastapi.txt` |

Fetch with `python -m rag.fetch_docs` (sparse clone of `docs/en` and `docs_src` into `data/raw/fastapi`, which is git-ignored).

Scope for P0: English pages under `docs/en/docs`, excluding `release-notes.md` and `reference/` (see `docs/DECISIONS.md`). 159 English pages, 134 after exclusions.
