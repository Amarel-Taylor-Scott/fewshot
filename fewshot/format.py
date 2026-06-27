"""Render selected exemplars into a few-shot prompt block.

Stdlib only. ``format_examples`` turns a list of ``{input, output}`` dicts into
the text you paste above your real query::

    format_examples([{"input": "2+2", "output": "4"},
                     {"input": "3+3", "output": "6"}])
    # 'Input: 2+2\\nOutput: 4\\n\\nInput: 3+3\\nOutput: 6'
"""

from __future__ import annotations

from typing import Sequence


def format_examples(
    examples: Sequence,
    *,
    input_key: str = "input",
    output_key: str = "output",
    template: str = "Input: {input}\nOutput: {output}",
    sep: str = "\n\n",
) -> str:
    """Format ``examples`` into a single few-shot string.

    Each example is rendered with ``template`` (``{input}``/``{output}`` filled
    from ``input_key``/``output_key``; missing keys render empty) and the blocks
    are joined with ``sep``.
    """
    blocks = [
        template.format(
            input=ex.get(input_key, ""),
            output=ex.get(output_key, ""),
        )
        for ex in examples
    ]
    return sep.join(blocks)
