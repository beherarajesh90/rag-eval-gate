"""The three yes/no label definitions, shared by the judge prompt and the owner's labelling tool.

One text, shown to both, so that agreement measures the judge and not two different rules. Bump
RUBRIC_VERSION when a rule changes: labels and verdicts made under one version are not compared with
another (D22), and each version has its own result files.
"""

RUBRIC_VERSION = "v2"
DRAFT_RUBRIC_VERSION = "v1"  # the version Claude's drafts in examples.jsonl were written under

RUBRIC = """faithful: yes only if every factual claim in the answer is supported by the passages the system was given. Code makes claims too: the library functions, classes, parameters, decorators and settings it uses, with their arguments, defaults and return behaviour, must be stated in a passage or follow directly from one. Scaffolding that says nothing about the library needs no support: variable names, example values, creating the app object, imports of names the passages use, and print statements. A claim is supported if a passage says it or it follows directly from what a passage says. Leaving out detail is fine; adding a fact the passages do not state is not.
correct: yes only if the answer addresses what the question asks and nothing in it contradicts the reference sections. Leaving out detail is fine; answering a different question or contradicting the reference is not.
citations_ok: yes only if the answer's prose has at least one citation marker and every marker in the prose is attached to a sentence that its passage supports. A marker may be written [1], [1, 2] or 【1】, with or without a line suffix such as 【1†L3-L5】; the bracket shape does not matter. Brackets inside code, such as items[0], are not citations."""
