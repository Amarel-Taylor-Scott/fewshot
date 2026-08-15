"""UNG node adapters for fewshot: pure, JSON-port wrappers over the public API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from .format import format_examples
from .select import select, similarity

_TAGS = ["license.mit", "runtime.python", "dependency-free"]


def ung_select(
    query: str,
    pool: List[Dict[str, Any]],
    k: Optional[int] = None,
    budget: Optional[int] = None,
    text_key: str = "text",
    mmr: bool = False,
    lambda_: float = 0.7,
) -> Dict[str, Any]:
    """Select the few-shot examples most similar to a query, optionally MMR-diversified."""
    chosen = select(query, pool, k=k, budget=budget, text_key=text_key,
                    mmr=mmr, lambda_=lambda_)
    return {"selected": chosen}


def ung_similarity(a: str, b: str) -> Dict[str, float]:
    """Score term-frequency cosine similarity between two texts, in [0, 1]."""
    return {"score": similarity(a, b)}


def ung_format(
    examples: List[Dict[str, Any]],
    input_key: str = "input",
    output_key: str = "output",
    template: str = "Input: {input}\nOutput: {output}",
    sep: str = "\n\n",
) -> Dict[str, str]:
    """Render selected exemplars into a few-shot prompt block."""
    return {
        "text": format_examples(examples, input_key=input_key, output_key=output_key,
                                template=template, sep=sep)
    }


def _port(name: str, type_id: str, description: str) -> Dict[str, str]:
    return {"name": name, "type_id": type_id, "description": description}


def _param(name, value_type, default, required=False, choices=None):
    spec = {"name": name, "value_type": value_type, "default": default, "required": required}
    if choices is not None:
        spec["choices"] = choices
    return spec


def _node(fn, action, capability, summary, inputs, outputs, parameters=()):
    return {
        "fn": fn,
        "id": "amarel.fewshot." + action,
        "capabilities": [capability],
        "summary": summary,
        "inputs": list(inputs),
        "outputs": list(outputs),
        "parameters": list(parameters),
        "effects": [],
        "determinism": "deterministic",
        "idempotency": "idempotent",
        "tags": list(_TAGS),
    }


_TEXT = "amarel.types.text"
_JSON = "amarel.types.json-value"
_EXAMPLES = "amarel.types.examples"

NODES = [
    _node(
        ung_select,
        "select-examples",
        "examples.select",
        "Select the few-shot exemplars most similar to a query, with optional MMR "
        "diversification and count/token-budget limits.",
        [_port("query", _TEXT, "The query to match examples against."),
         _port("pool", _EXAMPLES, "Candidate exemplars (dicts with a ranked text field.)")],
        [_port("selected", _EXAMPLES, "Chosen pool items, best first.")],
        [_param("k", "integer", None),
         _param("budget", "integer", None),
         _param("text_key", "string", "text"),
         _param("mmr", "boolean", False, choices=[True, False]),
         _param("lambda_", "number", 0.7)],
    ),
    _node(
        ung_similarity,
        "score-similarity",
        "examples.score-similarity",
        "Score case-insensitive term-frequency cosine similarity between two texts.",
        [_port("a", _TEXT, "First text."), _port("b", _TEXT, "Second text.")],
        [_port("score", _JSON, "Similarity in [0, 1].")],
    ),
    _node(
        ung_format,
        "format-examples",
        "examples.format",
        "Render exemplars into a few-shot prompt block using a template.",
        [_port("examples", _EXAMPLES, "Exemplars with input/output fields.")],
        [_port("text", _TEXT, "The rendered few-shot block.")],
        [_param("input_key", "string", "input"),
         _param("output_key", "string", "output"),
         _param("template", "string", "Input: {input}\nOutput: {output}"),
         _param("sep", "string", "\n\n")],
    ),
]
