"""Pick a loader by file suffix. The Ingestion Lab reuses `load_bytes` for uploads.

Not imported by the chat startup path: pypdf and bs4 stay out of the server's
baseline memory until a loader is actually used.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import PurePosixPath

from rag.document import Document, LoadError

SUPPORTED: dict[str, str] = {
    ".md": "markdown",
    ".markdown": "markdown",
    ".pdf": "pdf",
    ".html": "html",
    ".htm": "html",
}


def load_bytes(data: bytes, filename: str, *, project: str = "upload", url: str = "") -> Document:
    suffix = PurePosixPath(filename).suffix.lower()
    kind = SUPPORTED.get(suffix)
    if kind is None:
        supported = ", ".join(SUPPORTED)
        raise LoadError(f"Unsupported file type {suffix or '(none)'}; supported: {supported}.")
    if kind == "pdf":
        from rag.loaders.pdf import load_pdf

        return load_pdf(data, project=project, source=filename, url=url)
    if kind == "html":
        from rag.loaders.html import load_html

        return load_html(data, project=project, source=filename, url=url)

    from rag.loaders.markdown import load_markdown

    try:
        text, replaced = data.decode("utf-8-sig"), False
    except UnicodeDecodeError:
        text, replaced = data.decode("utf-8-sig", errors="replace"), True
    doc = load_markdown(text, project=project, source=filename, url=url, strip_front_matter=True)
    if replaced:
        doc = replace(doc, report=replace(doc.report, warnings=(*doc.report.warnings, "invalid UTF-8 replaced")))
    return doc
