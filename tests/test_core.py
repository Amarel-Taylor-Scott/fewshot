"""Offline tests — deterministic few-shot selection, no network, no model."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fewshot import estimate_tokens, format_examples, select, similarity  # noqa: E402


def test_similarity_and_tokens():
    assert similarity("hello world", "hello world") == 1.0
    assert similarity("cat sat mat", "dog ran far") == 0.0
    assert similarity("", "anything") == 0.0
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcdefgh") == 2  # 8 // 4


def test_most_similar_ranks_first():
    query = "deploy a docker container to kubernetes"
    pool = [
        {"text": "bake a chocolate cake"},
        {"text": "deploy a docker container to kubernetes"},
        {"text": "file your taxes online"},
    ]
    ranked = select(query, pool)
    assert ranked[0]["text"] == "deploy a docker container to kubernetes"


def test_k_cap_limits_count():
    query = "alpha beta"
    pool = [
        {"text": "alpha beta gamma"},
        {"text": "alpha beta delta"},
        {"text": "alpha epsilon"},
        {"text": "beta zeta"},
    ]
    assert len(select(query, pool, k=2)) == 2


def test_budget_limits_by_tokens():
    query = "alpha beta gamma delta"
    pool = [  # every text is 20 chars -> 5 estimated tokens
        {"text": "alpha beta gamma rho"},
        {"text": "alpha beta sigma tau"},
        {"text": "alpha kappa mu omega"},
    ]
    chosen = select(query, pool, budget=12)  # fits two (10 tokens), not three (15)
    assert len(chosen) == 2
    assert sum(estimate_tokens(i["text"]) for i in chosen) <= 12
    assert {"text": "alpha kappa mu omega"} not in chosen  # least similar dropped


def test_mmr_reduces_redundancy():
    # pwA and pwB are near-identical (the password/login theme); bill is a
    # different-but-relevant exemplar (the billing theme). The query spans both.
    query = "reset password login billing invoice"
    pool = [
        {"id": "pwA", "text": "reset password login"},
        {"id": "pwB", "text": "reset password login again"},
        {"id": "bill", "text": "update billing invoice"},
    ]

    # Pure top-k takes both near-identical password exemplars.
    plain = {i["id"] for i in select(query, pool, k=2)}
    assert plain == {"pwA", "pwB"}

    # MMR diversifies: it must NOT keep both near-identical ones, and should
    # reach for the different-but-relevant billing exemplar instead.
    mmr = {i["id"] for i in select(query, pool, k=2, mmr=True)}
    assert not {"pwA", "pwB"} <= mmr
    assert "bill" in mmr


def test_empty_pool_returns_empty():
    assert select("anything at all", []) == []


def test_format_examples_renders_pairs():
    examples = [
        {"input": "2+2", "output": "4"},
        {"input": "3+3", "output": "6"},
    ]
    assert format_examples(examples) == "Input: 2+2\nOutput: 4\n\nInput: 3+3\nOutput: 6"

    custom = format_examples(
        [{"q": "hi", "a": "yo"}],
        input_key="q", output_key="a", template="Q: {input} / A: {output}",
    )
    assert custom == "Q: hi / A: yo"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("ok", fn.__name__)
    print("\n%d passed" % len(fns))
