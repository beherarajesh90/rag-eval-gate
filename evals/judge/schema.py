"""Judge examples: (question, passages, answer) with one binary label per metric.

The unit the owner labels is the whole answer, one yes or no per metric, so judge and human
are compared on the same thing:

- faithful: every claim in the answer is supported by the passages the model was given.
- correct: the answer is consistent with the reference sections and answers the question.
- citations_ok: every [n] marker supports the sentence it is attached to.

Claude drafts a label (`draft`); the owner's decision goes in `human`. Kappa is computed
against `human` only. A blind example carries no draft, so the owner labels it unprompted
(docs/EVAL_STRATEGY.md, "Label provenance").
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

METRICS = ("faithful", "correct", "citations_ok")
KINDS = ("real", "perturbed")
PERTURBATIONS = ("wrong_fact", "unsupported", "miscited", "off_question")
SPLITS = ("dev", "test")
STATUSES = ("draft", "accepted", "rejected")
ORIGINS = ("llm_drafted", "human_reviewed", "human_corrected", "human_written")


@dataclass(frozen=True)
class Passage:
    n: int
    source: str
    anchor: str
    text: str


@dataclass(frozen=True)
class Labels:
    faithful: bool
    correct: bool
    citations_ok: bool


@dataclass(frozen=True)
class Example:
    id: str
    source_id: str
    split: str
    kind: str
    perturbation: str
    question: str
    answer: str
    passages: tuple[Passage, ...]
    reference: tuple[Passage, ...]
    draft: Labels | None
    human: Labels | None
    blind: bool
    label_origin: str
    drafted_by: str
    reviewed_by: str
    status: str
    rubric_version: str = ""  # the rubric the human labels were made under (D22); empty until labelled


def final_labels(example: Example) -> Labels | None:
    """The labels kappa is computed against: the owner's, never the draft."""
    return example.human


def _to_json(e: Example) -> str:
    return json.dumps({f.name: asdict(e)[f.name] for f in fields(Example)}, ensure_ascii=False)


def _from_json(line: str) -> Example:
    d = json.loads(line)
    d["passages"] = tuple(Passage(**p) for p in d["passages"])
    d["reference"] = tuple(Passage(**p) for p in d["reference"])
    d["draft"] = Labels(**d["draft"]) if d["draft"] else None
    d["human"] = Labels(**d["human"]) if d["human"] else None
    return Example(**d)


def read_examples(path: Path) -> list[Example]:
    with path.open(encoding="utf-8") as f:
        return [_from_json(line) for line in f if line.strip()]


def write_examples(items: Iterable[Example], path: Path) -> None:
    """Atomic, like the golden files: an interrupted write never leaves half a file."""
    text = "".join(_to_json(i) + "\n" for i in items)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def validate(items: Iterable[Example]) -> list[str]:
    problems: list[str] = []
    seen: set[str] = set()
    for e in items:
        p = problems.append
        if e.id in seen:
            p(f"{e.id}: duplicate id")
        seen.add(e.id)
        for name, value, allowed in (
            ("split", e.split, SPLITS), ("kind", e.kind, KINDS),
            ("label_origin", e.label_origin, ORIGINS), ("status", e.status, STATUSES),
        ):
            if value not in allowed:
                p(f"{e.id}: unknown {name} {value!r}")
        if e.kind == "real" and e.perturbation:
            p(f"{e.id}: real answers have no perturbation")
        if e.kind == "perturbed" and not e.perturbation:
            p(f"{e.id}: perturbed answers need a perturbation type")
        if e.perturbation and e.perturbation not in PERTURBATIONS:
            p(f"{e.id}: unknown perturbation {e.perturbation!r}")
        if not e.answer.strip():
            p(f"{e.id}: empty answer")
        if not e.passages:
            p(f"{e.id}: no passages")
        if e.status == "accepted" and e.human is None:
            p(f"{e.id}: accepted without human labels")
        if e.blind and e.draft is not None:
            p(f"{e.id}: blind examples must carry no draft")
        if not e.blind and e.draft is None:
            p(f"{e.id}: only blind examples may lack a draft")
    return problems
