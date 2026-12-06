"""The three yes/no label definitions, shared by the judge prompt and the owner's labelling tool.

One text, shown to both, so that agreement measures the judge and not two different rules.
"""

RUBRIC = """faithful: yes only if every factual claim in the answer is supported by the passages the system was given. That includes statements made in code examples. A claim is supported if a passage says it or it follows directly from what a passage says. Leaving out detail is fine; adding a fact the passages do not state is not.
correct: yes only if the answer addresses what the question asks and nothing in it contradicts the reference sections. Leaving out detail is fine; answering a different question or contradicting the reference is not.
citations_ok: yes only if the answer's prose has at least one [n] marker and every [n] marker in the prose is attached to a sentence that passage n supports. Brackets inside code, such as items[0], are not citations."""
