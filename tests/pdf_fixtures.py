"""Build small PDFs for loader tests with reportlab (dev dependency only)."""

from __future__ import annotations

import io
from collections.abc import Sequence

from reportlab.lib.pdfencrypt import StandardEncryption
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas


def make_pdf(
    pages: Sequence[Sequence[str]],
    outline: Sequence[tuple[str, int, int]] = (),
    header: str | None = None,
    footer: str | None = None,
    title: str | None = None,
    user_password: str | None = None,
    owner_password: str | None = None,
) -> bytes:
    """One list of text lines per page; an empty list draws only a box (no text layer).

    `outline` entries are (title, 1-based page, depth starting at 0). `header` and
    `footer` may contain `{n}` and `{total}`.
    """
    buf = io.BytesIO()
    encrypt = None
    if user_password is not None or owner_password is not None:
        encrypt = StandardEncryption(user_password or "", ownerPassword=owner_password or "owner", canPrint=0)
    c = canvas.Canvas(buf, pagesize=A4, encrypt=encrypt)
    if title:
        c.setTitle(title)
    _, height = A4
    total = len(pages)
    for n, lines in enumerate(pages, start=1):
        c.bookmarkPage(f"p{n}")
        for entry_title, page, depth in outline:
            if page == n:
                c.addOutlineEntry(entry_title, f"p{n}", level=depth)
        if header:
            c.drawString(72, height - 40, header.format(n=n, total=total))
        y = height - 100
        for line in lines:
            c.drawString(72, y, line)
            y -= 16
        if not lines:
            c.rect(72, 300, 200, 200, fill=1)
        if footer:
            c.drawString(72, 30, footer.format(n=n, total=total))
        c.showPage()
    c.save()
    return buf.getvalue()
