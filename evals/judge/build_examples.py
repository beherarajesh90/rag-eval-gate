"""Build judge examples from saved generation results (P2b).

Real examples are the served system's actual answers. Passage text is rebuilt by running the
same retrieval again (no model call) and must match the saved passage order exactly; any
mismatch stops the build, because a label on text the model never saw would be wrong.

Negatives are needed because almost every real answer is faithful and correct: with one
label nearly constant, kappa is unstable and a judge that always says yes looks good.
Two kinds are built by rule (`miscite`, `off_question`); the other two (`wrong_fact`,
`unsupported`) are written by Claude in `perturbations.json`. Every draft is Claude's;
the owner's review decides (docs/EVAL_STRATEGY.md, "Label provenance").
"""

from __future__ import annotations

import random
import re
from collections.abc import Iterable
from dataclasses import replace
from typing import Any

from evals.golden.schema import GoldenItem
from evals.judge.schema import Example, Labels, Passage
from rag.generate import fit_context
from rag.types import Chunk

# Draft labels for the rule-built negatives; the owner reviews them like any other.
PERTURBATION_DRAFTS = {
    "miscited": {"faithful": True, "correct": True, "citations_ok": False},
    "off_question": {"faithful": True, "correct": False, "citations_ok": True},
}

_CODE = re.compile(r"(```.*?(?:```|\Z)|`[^`\n]*`)", re.S)
_MARKER = re.compile(r"([\[【])(\d+(?:\s*,\s*\d+)*)([\]】])")


def rebuild_passages(item: GoldenItem, row: dict[str, Any], retriever: Any, k: int) -> tuple[Passage, ...]:
    hits = fit_context(retriever.search(item.question, k, None))
    got = [(h.chunk.source, h.chunk.anchor) for h in hits]
    saved = [(p["source"], p["anchor"]) for p in row["passages"]]
    if got != saved:
        raise ValueError(f"{item.id}: retrieval no longer matches the saved passages ({got} vs {saved})")
    return tuple(Passage(n, h.chunk.source, h.chunk.anchor, h.chunk.text) for n, h in enumerate(hits, start=1))


def reference_for(item: GoldenItem, chunks: Iterable[Chunk]) -> tuple[Passage, ...]:
    texts: dict[tuple[str, str], list[str]] = {}
    for c in chunks:
        texts.setdefault((c.source, c.anchor), []).append(c.text)
    return tuple(Passage(0, g.source, g.anchor, "\n".join(texts[(g.source, g.anchor)])) for g in item.gold)


def real_example(item: GoldenItem, answer: str, passages: tuple[Passage, ...], reference: tuple[Passage, ...]) -> Example:
    return Example(
        id=f"j-{item.id}", source_id=item.id, split=item.split, kind="real", perturbation="",
        question=item.question, answer=answer, passages=passages, reference=reference,
        draft=None, human=None, blind=False, label_origin="llm_drafted", drafted_by="claude",
        reviewed_by="", status="draft",
    )


def _cited_in_prose(answer: str) -> set[int]:
    nums: set[int] = set()
    for i, part in enumerate(_CODE.split(answer)):
        if i % 2 == 0:
            for m in _MARKER.finditer(part):
                nums.update(int(x) for x in m.group(2).split(","))
    return nums


def miscite(e: Example) -> Example | None:
    """Point every prose citation at a passage the answer did not cite."""
    cited = _cited_in_prose(e.answer)
    free = [p.n for p in e.passages if p.n not in cited]
    if not cited or not free:
        return None
    targets = {n: free[i % len(free)] for i, n in enumerate(sorted(cited))}

    def swap(m: re.Match[str]) -> str:
        nums = ", ".join(str(targets[int(x)]) for x in m.group(2).split(","))
        return f"{m.group(1)}{nums}{m.group(3)}"

    parts = _CODE.split(e.answer)
    parts = [_MARKER.sub(swap, part) if i % 2 == 0 else part for i, part in enumerate(parts)]
    return replace(e, id=f"{e.id}-miscited", kind="perturbed", perturbation="miscited", answer="".join(parts), draft=None)


def off_question(e: Example, other: Example) -> Example | None:
    """e's question with another item's answer and passages: faithful and cited, but answers something else."""
    mine = {(p.source, p.anchor) for p in e.reference}
    theirs = {(p.source, p.anchor) for p in other.reference}
    if e.split != other.split or e.source_id == other.source_id or mine & theirs:
        return None
    return replace(e, id=f"{e.id}-off_question", kind="perturbed", perturbation="off_question",
                   answer=other.answer, passages=other.passages, draft=None)


def apply_drafts(examples: Iterable[Example], drafts: dict[str, dict[str, bool]], blind_ids: set[str]) -> list[Example]:
    """Attach Claude's draft labels. A blind example keeps no draft in the file (the owner labels it unprompted)."""
    out = []
    for e in examples:
        labels = Labels(**drafts[e.id])
        out.append(replace(e, draft=None, blind=True) if e.id in blind_ids else replace(e, draft=labels))
    return out


def pick_blind(ids: Iterable[str], seed: int = 0) -> set[str]:
    ordered = sorted(ids)
    return set(random.Random(seed).sample(ordered, round(len(ordered) / 3)))


def from_perturbation(base: Example, entry: dict[str, Any]) -> tuple[Example, dict[str, Any]]:
    """An answer Claude altered by hand (wrong_fact or unsupported) and its draft labels."""
    kind = entry["perturbation"]
    e = replace(base, id=f"{base.id}-{kind}", kind="perturbed", perturbation=kind, answer=entry["answer"], draft=None)
    labels = {m: entry[m] for m in ("faithful", "correct", "citations_ok")} | {"note": entry.get("note", "")}
    return e, labels


def merge(pending: list[Example], drafts: dict[str, dict[str, Any]], perturbations: list[dict[str, Any]]) -> tuple[list[Example], dict[str, dict[str, Any]]]:
    """Pending examples plus hand-written negatives, with drafts applied and a seeded third made blind.

    Returns the examples for the labelling file and every draft (blind ones included), because the
    blind drafts are needed later to report how often the owner's unprompted label matched them."""
    by_id = {e.id: e for e in pending}
    examples = list(pending)
    all_drafts = dict(drafts)
    for entry in perturbations:
        e, labels = from_perturbation(by_id[entry["base_id"]], entry)
        examples.append(e)
        all_drafts[e.id] = labels
    blind = pick_blind([e.id for e in examples])
    return apply_drafts(examples, {k: {m: v[m] for m in ("faithful", "correct", "citations_ok")} for k, v in all_drafts.items()}, blind), all_drafts


# ---- command line -------------------------------------------------------------------------------

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
V0 = ROOT / "evals" / "judge" / "v0"
N_MISCITED, N_OFF_QUESTION = 12, 10


def build_pending(rows_path: Path, items_path: Path, retriever: Any, chunks: list[Chunk], k: int, seed: int = 0) -> list[Example]:
    from evals.golden.schema import read_items

    items = {i.id: i for i in read_items(items_path)}
    rows = json.loads(rows_path.read_text(encoding="utf-8"))["items"]
    real: list[Example] = []
    for row in rows:
        if row.get("status") != "ok" or not row["scores"]["answered"]:
            continue
        item = items[row["id"]]
        passages = rebuild_passages(item, row, retriever, k)
        real.append(real_example(item, row["answer"], passages, reference_for(item, chunks)))
    rng = random.Random(seed)
    out = list(real)
    out += [m for e in rng.sample(real, len(real)) if (m := miscite(e))][:N_MISCITED]
    pairs = 0
    for e in rng.sample(real, len(real)):
        other = rng.choice([o for o in real if o.split == e.split and o.source_id != e.source_id])
        if (o := off_question(e, other)) and pairs < N_OFF_QUESTION:
            out.append(o)
            pairs += 1
    return out


def _merge_command(draft_files: list[Path], perturbations_file: Path | None) -> int:
    from evals.judge.schema import read_examples, validate, write_examples

    drafts: dict[str, dict[str, Any]] = {}
    for f in draft_files:
        drafts.update(json.loads(f.read_text(encoding="utf-8")))
    perturbations = json.loads(perturbations_file.read_text(encoding="utf-8")) if perturbations_file else []
    examples, all_drafts = merge(read_examples(V0 / "pending.jsonl"), drafts, perturbations)
    problems = validate(examples)
    if problems:
        print("\n".join(problems))
        return 1
    write_examples(examples, V0 / "examples.jsonl")
    (V0 / "drafts.json").write_text(json.dumps(all_drafts, indent=1, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(examples)} examples ({sum(e.blind for e in examples)} blind) -> {V0 / 'examples.jsonl'}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build judge examples: `build` writes pending.jsonl, `merge` applies Claude's drafts.")
    parser.add_argument("command", choices=("build", "merge"))
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--drafts", type=Path, nargs="*", default=[], help="JSON files of draft labels (merge)")
    parser.add_argument("--perturbations", type=Path, help="JSON list of hand-written negatives (merge)")
    args = parser.parse_args(argv)
    if args.command == "merge":
        return _merge_command(args.drafts, args.perturbations)

    from evals.run_retrieval import served_systems
    from rag.build_chunks import read_chunks
    from rag.config import Settings
    from rag.qdrant_index import load_env_file
    from evals.generation import ITEMS_PATH, RESULTS_PATH
    from evals.judge.schema import write_examples

    load_env_file(args.env_file)
    settings = Settings.from_env()
    chunks = read_chunks(Path(settings.chunks_path))
    retriever = served_systems(settings, ["served"])["served"]
    pending = build_pending(RESULTS_PATH, ITEMS_PATH, retriever, chunks, settings.top_k)
    V0.mkdir(parents=True, exist_ok=True)
    write_examples(pending, V0 / "pending.jsonl")
    kinds = {k: sum(e.perturbation == k or (k == "real" and e.kind == "real") for e in pending) for k in ("real", "miscited", "off_question")}
    print(f"{len(pending)} examples -> {V0 / 'pending.jsonl'}  {kinds}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
