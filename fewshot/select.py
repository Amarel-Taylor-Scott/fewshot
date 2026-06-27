"""Rank and select few-shot exemplars by lexical similarity to a query.

Stdlib only (``re``, ``math``, ``collections``). No model call, no embeddings,
no network — just term-frequency cosine over word sets, with an optional MMR
pass to drop near-duplicates and a ``k``/token-``budget`` fit.

Example::

    from fewshot import select
    pool = [{"text": "reset password login"}, {"text": "update billing invoice"}]
    select("how do I reset my password", pool, k=1)
    # [{"text": "reset password login"}]
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Callable, List, Optional, Sequence

_WORD = re.compile(r"\w+")


def estimate_tokens(s: str) -> int:
    """Cheap, model-agnostic token estimate: ~4 characters per token (min 1)."""
    return max(1, len(s) // 4)


def _tf(s: str) -> Counter:
    return Counter(_WORD.findall(s.lower()))


def similarity(a: str, b: str) -> float:
    """Lexical similarity in ``[0, 1]`` — cosine over term-frequency vectors.

    Case-insensitive, word-based; ``0.0`` when either side has no words or they
    share none, ``1.0`` for the same bag of words.
    """
    ta, tb = _tf(a), _tf(b)
    if not ta or not tb:
        return 0.0
    if ta == tb:
        return 1.0  # same bag of words — avoid float drift below
    common = set(ta) & set(tb)
    dot = sum(ta[w] * tb[w] for w in common)
    if not dot:
        return 0.0
    na = math.sqrt(sum(v * v for v in ta.values()))
    nb = math.sqrt(sum(v * v for v in tb.values()))
    return dot / (na * nb)


def _rank_plain(scored: Sequence) -> List:
    # Highest score first; ties keep original pool order (stable on index).
    return [item for _, _, item in sorted(scored, key=lambda t: (-t[0], t[1]))]


def _rank_mmr(scored: Sequence, text_key: str, lambda_: float) -> List:
    # Greedy maximal-marginal-relevance: each step picks the item maximizing
    #   lambda_ * sim(query, item) - (1 - lambda_) * max sim(item, already picked)
    remaining = list(scored)
    picked: List = []
    order: List = []
    while remaining:
        best = None
        best_key = None
        for qsim, idx, item in remaining:
            if not picked:
                score = qsim
            else:
                redundancy = max(similarity(item[text_key], p[text_key]) for p in picked)
                score = lambda_ * qsim - (1.0 - lambda_) * redundancy
            key = (score, -idx)  # higher score wins; ties prefer earlier pool item
            if best_key is None or key > best_key:
                best_key, best = key, (qsim, idx, item)
        remaining.remove(best)
        picked.append(best[2])
        order.append(best[2])
    return order


def select(
    query: str,
    pool: Sequence,
    *,
    k: Optional[int] = None,
    budget: Optional[int] = None,
    count: Callable[[str], int] = estimate_tokens,
    text_key: str = "text",
    mmr: bool = False,
    lambda_: float = 0.7,
) -> List:
    """Select the best few-shot exemplars from ``pool`` for ``query``.

    Each item is scored by ``similarity(query, item[text_key])``. With
    ``mmr=False`` the top items by score are returned; with ``mmr=True`` they are
    chosen greedily to balance relevance against redundancy (``lambda_`` weights
    relevance, ``1 - lambda_`` the penalty for resembling an already-picked item).

    The ranked list is then fit to ``k`` (max count) and/or ``budget`` (the sum of
    ``count(text)`` must stay ``<= budget``). Items are returned highest-ranked
    first. An empty ``pool`` yields ``[]``.
    """
    if not pool:
        return []

    scored = [
        (similarity(query, item[text_key]), idx, item)
        for idx, item in enumerate(pool)
    ]
    ranked = _rank_mmr(scored, text_key, lambda_) if mmr else _rank_plain(scored)

    out: List = []
    total = 0
    for item in ranked:
        if k is not None and len(out) >= k:
            break
        if budget is not None:
            c = count(item[text_key])
            if total + c > budget:
                continue  # skip; a shorter lower-ranked item may still fit
            total += c
        out.append(item)
    return out
