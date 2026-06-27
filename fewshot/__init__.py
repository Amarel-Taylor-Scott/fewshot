"""fewshot — dynamically select the best few-shot examples for a prompt.

Stdlib only. Rank a pool of exemplars by lexical similarity to the query,
optionally diversify with MMR (drop near-duplicates), and fit the result to a
count and/or token budget.

    from fewshot import select, format_examples
    chosen = select(query, pool, k=3, mmr=True)
    block = format_examples(chosen)
"""

from __future__ import annotations

from .format import format_examples
from .select import estimate_tokens, select, similarity

__all__ = ["select", "similarity", "estimate_tokens", "format_examples"]
__version__ = "0.1.0"
