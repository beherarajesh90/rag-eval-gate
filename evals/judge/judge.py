"""The judge prompt and verdicts (P2b).

One call per answer returns evidence lists and three booleans: faithful, correct, citations_ok.
The lists come first in the schema so the model writes its working before it decides; a verdict
that contradicts its own list is flagged, not silently trusted. The model never sees the draft
or human labels. Abstention is measured by rule (evals/generation.py), not here.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

from evals.judge.gemini import JudgeClient, JudgeError
from evals.judge.schema import METRICS, Example, Labels

PROMPT_TEMPLATE = """You are grading one answer from a documentation question-answering system. The system was given numbered passages and told to answer only from them and to cite them like [1].

Question:
{question}

Passages the system was given:
{passages}

Reference sections (the documentation that really answers the question):
{reference}

Answer to grade:
{answer}

Grade three things. Quote or name specific evidence in each list before you decide.

1. unsupported_claims: list every factual claim in the answer, including statements made in code examples, that the given passages do not support. A claim is supported only if a passage says it or it follows directly from what a passage says. Set faithful to true only if the list is empty.
2. correctness_problems: list every statement that contradicts the reference sections, and say if the answer does not address what the question asks or answers a different question. Leaving out detail is not a problem. Set correct to true only if the list is empty.
3. citation_problems: for every [n] marker in the answer's prose (ignore brackets inside code, like items[0]), say whether passage n supports the sentence it is attached to, and list each marker that does not. If the prose has no [n] marker at all, list that as a problem. Set citations_ok to true only if the list is empty."""

PROMPT_DIGEST = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()

SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": {
        "unsupported_claims": {"type": "ARRAY", "items": {"type": "STRING"}},
        "faithful": {"type": "BOOLEAN"},
        "correctness_problems": {"type": "ARRAY", "items": {"type": "STRING"}},
        "correct": {"type": "BOOLEAN"},
        "citation_problems": {"type": "ARRAY", "items": {"type": "STRING"}},
        "citations_ok": {"type": "BOOLEAN"},
    },
    "required": ["unsupported_claims", "faithful", "correctness_problems", "correct", "citation_problems", "citations_ok"],
    "propertyOrdering": ["unsupported_claims", "faithful", "correctness_problems", "correct", "citation_problems", "citations_ok"],
}

_EVIDENCE = {"faithful": "unsupported_claims", "correct": "correctness_problems", "citations_ok": "citation_problems"}


@dataclass(frozen=True)
class Verdict:
    id: str
    labels: Labels | None
    raw: dict[str, Any]
    inconsistent: bool
    error: str
    rate_limited: bool = False


def render_prompt(e: Example) -> str:
    passages = "\n\n".join(f"[{p.n}] ({p.source}#{p.anchor})\n{p.text}" for p in e.passages)
    reference = "\n\n".join(f"({p.source}#{p.anchor})\n{p.text}" for p in e.reference)
    return PROMPT_TEMPLATE.format(question=e.question, passages=passages, reference=reference, answer=e.answer)


def judge_example(client: JudgeClient, e: Example) -> Verdict:
    try:
        raw = client.generate_json(render_prompt(e), SCHEMA)
    except JudgeError as exc:
        return Verdict(e.id, None, {}, False, str(exc), rate_limited=exc.rate_limited)
    missing = [k for k in SCHEMA["required"] if k not in raw]
    if missing:
        return Verdict(e.id, None, raw, False, f"reply missing fields: {', '.join(missing)}")
    if any(not isinstance(raw[m], bool) for m in METRICS):
        return Verdict(e.id, None, raw, False, "reply missing boolean verdicts")
    inconsistent = any(raw[m] == bool(raw[_EVIDENCE[m]]) for m in METRICS)  # true with problems listed, or false with none
    return Verdict(e.id, Labels(**{m: raw[m] for m in METRICS}), raw, inconsistent, "")


def run_judge(client: JudgeClient, examples: list[Example]) -> list[Verdict]:
    """Judge in order. A rate limit ends the run (the cache makes a rerun resume); other errors are recorded per item."""
    out: list[Verdict] = []
    for e in examples:
        v = judge_example(client, e)
        out.append(v)
        if v.rate_limited:
            break
    return out
