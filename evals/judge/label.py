"""Label judge examples: one line per answer, for example `yyn`.

Usage: python -m evals.judge.label evals/judge/v0/examples.jsonl [--split test] [--no-drafts]

`--no-drafts` hides every draft and note, so no label is anchored by another model's. `--split`
keeps to one split.

The three letters answer, in order: faithful? correct? citations_ok? (y or n each). Blind examples
come first and show no draft: label them from the text alone. For the rest, Claude's draft is
shown with its note; type your own letters. Enter accepts a draft only when the drafts were
written under the current rubric (they were not: they follow the older, stricter code rule). `p` shows the full
passages, `s` skips, `x` rejects an example that is broken, `q` quits. Every decision is
written at once, so quitting loses nothing and a rerun resumes where you stopped.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

from evals.judge.rubric import DRAFT_RUBRIC_VERSION, RUBRIC, RUBRIC_VERSION
from evals.judge.schema import METRICS, Example, Labels, read_examples, write_examples

PREVIEW = 500
HELP = "faithful? correct? citations_ok?  e.g. yyn | Enter accepts draft | p full text | h rules | s skip | x reject | q quit: "
HELP_BLIND = "faithful? correct? citations_ok?  e.g. yyn | p full text | h rules | s skip | x reject | q quit: "


def _flags(labels: Labels) -> str:
    return "".join("y" if getattr(labels, m) else "n" for m in METRICS)


def _describe(e: Example, note: str, position: str, full: bool = False) -> str:
    cut = (lambda t: t) if full else (lambda t: t[:PREVIEW] + ("..." if len(t) > PREVIEW else ""))
    # Neutral header on purpose: no id and no kind, so nothing hints that an answer was altered.
    lines = [f"--- {position}", e.question, "", "Answer:", e.answer, "", "Passages given:"]
    lines += [f"[{p.n}] ({p.source}#{p.anchor}) {cut(p.text)}" for p in e.passages]
    lines += ["", "Reference sections:"] + [f"({p.source}#{p.anchor}) {cut(p.text)}" for p in e.reference]
    if e.draft is not None:
        lines += ["", f"Claude's draft (written under the older, stricter code rule): {_flags(e.draft)}" + (f"  ({note})" if note else "")]
    return "\n".join(lines)


def _parse(text: str) -> Labels | None:
    text = text.strip().lower()
    if len(text) != 3 or any(c not in "yn" for c in text):
        return None
    return Labels(**{m: c == "y" for m, c in zip(METRICS, text, strict=True)})


def label(
    path: Path, *, ask: Callable[[str], str], show: Callable[[str], None], notes: dict[str, str],
    split: str | None = None, drafts: bool = True,
) -> int:
    examples = read_examples(path)
    wanted = [i for i, e in enumerate(examples) if split is None or e.split == split]
    # A seeded shuffle hides how the file was built; blind examples still come first.
    shuffled = list(wanted)
    random.Random(0).shuffle(shuffled)
    order = sorted(shuffled, key=lambda i: not examples[i].blind)
    left = lambda: sum(examples[i].status == "draft" for i in wanted)  # noqa: E731
    show(f"{left()} to label ({sum(examples[i].status == 'draft' and examples[i].blind for i in wanted)} blind, shown first)")
    show("The rules, as the judge gets them:\n" + RUBRIC)
    # A draft written under older rules is shown for information only: accepting it would record the old rule as yours.
    enter_accepts = DRAFT_RUBRIC_VERSION == RUBRIC_VERSION
    for rank, idx in enumerate(order, start=1):
        e = examples[idx]
        if e.status != "draft":
            continue
        position = f"{rank} of {len(wanted)}"
        shown = e if drafts else replace(e, draft=None)  # hidden, not removed from the file
        show(_describe(shown, notes.get(e.id, ""), position))
        while True:
            reply = ask(HELP if enter_accepts and shown.draft is not None else HELP_BLIND).strip()
            low = reply.lower()
            if low == "q":
                return left()
            if low == "s":
                break
            if low == "p":
                show(_describe(shown, notes.get(e.id, ""), position, full=True))
                continue
            if low == "h":
                show("The rules, as the judge gets them:\n" + RUBRIC)
                continue
            if low == "x":
                examples[idx] = replace(e, status="rejected", reviewed_by="owner")
            elif low == "" and shown.draft is not None and enter_accepts:
                examples[idx] = replace(e, human=e.draft, status="accepted", label_origin="human_reviewed", reviewed_by="owner",
                                        rubric_version=RUBRIC_VERSION)
            else:
                labels = _parse(low)
                if labels is None:
                    show("needs y or n three times, for example yyn")
                    continue
                origin = "human_written" if shown.draft is None else ("human_reviewed" if labels == e.draft else "human_corrected")
                examples[idx] = replace(e, human=labels, status="accepted", label_origin=origin, reviewed_by="owner",
                                        rubric_version=RUBRIC_VERSION)
            write_examples(examples, path)
            break
    return left()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.judge.label", description="Label judge examples.")
    parser.add_argument("examples", type=Path)
    parser.add_argument("--drafts", type=Path, default=Path("evals/judge/v0/drafts.json"), help="Claude's draft notes")
    parser.add_argument("--split", choices=("dev", "test"), help="label only this split")
    parser.add_argument("--no-drafts", action="store_true", help="hide every draft and note (labels nothing else shaped)")
    args = parser.parse_args(argv)
    # Answers carry 【1】 markers, which a Windows console or pipe in a legacy code page cannot print.
    if reconfigure := getattr(sys.stdout, "reconfigure", None):
        reconfigure(encoding="utf-8", errors="replace")
    notes = {}
    if args.drafts.exists():
        notes = {k: v.get("note", "") for k, v in json.loads(args.drafts.read_text(encoding="utf-8")).items()}
    left = label(args.examples, ask=input, show=print, notes=notes, split=args.split, drafts=not args.no_drafts)
    print(f"{left} left to label")
    return 0


if __name__ == "__main__":
    sys.exit(main())
