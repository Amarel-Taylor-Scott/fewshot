"""The ``fewshot`` command — select few-shot exemplars from a JSONL pool.

    fewshot pool.jsonl --query "reset my password" --k 3
    fewshot pool.jsonl --query "..." --mmr --budget 400 --format
    cat pool.jsonl | fewshot - --query "..."

Reads a JSONL pool (one exemplar object per line, or ``-`` for stdin), ranks it
against ``--query``, and prints the selected items as JSONL — or the rendered
few-shot block with ``--format``. A one-line summary goes to stderr.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .format import format_examples
from .select import select


def _read_pool(path: str) -> List:
    data = sys.stdin.read() if path == "-" else open(path, encoding="utf-8").read()
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(
        prog="fewshot",
        description="Select the best few-shot examples for a query from a JSONL pool.",
    )
    p.add_argument("pool", help="JSONL file of exemplars, or - for stdin")
    p.add_argument("--query", required=True, help="the prompt/query to match against")
    p.add_argument("--k", type=int, default=None, help="max number of examples")
    p.add_argument("--budget", type=int, default=None, help="max total estimated tokens")
    p.add_argument("--mmr", action="store_true", help="diversify with maximal marginal relevance")
    p.add_argument("--lambda", dest="lambda_", type=float, default=0.7,
                   help="MMR relevance/diversity trade-off (default 0.7)")
    p.add_argument("--text-field", default="text", help="item key to rank on (default: text)")
    p.add_argument("--format", action="store_true", help="print the few-shot block, not JSONL")
    p.add_argument("--input-key", default="input", help="--format input field (default: input)")
    p.add_argument("--output-key", default="output", help="--format output field (default: output)")
    args = p.parse_args(argv)

    pool = _read_pool(args.pool)
    selected = select(
        args.query,
        pool,
        k=args.k,
        budget=args.budget,
        text_key=args.text_field,
        mmr=args.mmr,
        lambda_=args.lambda_,
    )

    if args.format:
        print(format_examples(selected, input_key=args.input_key, output_key=args.output_key))
    else:
        for item in selected:
            print(json.dumps(item, ensure_ascii=False))

    print("fewshot: selected %d of %d" % (len(selected), len(pool)), file=sys.stderr)
    return 0
