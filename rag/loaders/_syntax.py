"""Markdown syntax helpers shared by the markdown loader and the chunker."""

from __future__ import annotations

import re

_FENCE_RUN = re.compile(r"^\s*(`{3,}|~{3,})")


def slugify(heading: str) -> str:
    """Python-Markdown toc style: drop punctuation, lowercase, spaces/hyphen runs to one hyphen."""
    value = re.sub(r"[^\w\s-]", "", heading).strip().lower()
    return re.sub(r"[-\s]+", "-", value)


class FenceTracker:
    """Tracks fenced code blocks line by line, CommonMark style.

    A fence opens on a run of 3 or more backticks or tildes (any indentation) and
    closes only on a run of the same character at least as long, with nothing after it.
    """

    def __init__(self) -> None:
        self._open: tuple[str, int] | None = None

    def feed(self, line: str) -> bool:
        """Consume one line; True if it is a fence line or inside a fence."""
        m = _FENCE_RUN.match(line)
        if self._open is None:
            if m:
                run = m.group(1)
                self._open = (run[0], len(run))
                return True
            return False
        if m:
            run = m.group(1)
            char, length = self._open
            if run[0] == char and len(run) >= length and not line[m.end() :].strip():
                self._open = None
        return True
