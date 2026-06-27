# fewshot

> Pick the **right** few-shot examples for each prompt — **deterministically,
> stdlib only.** Rank a pool of exemplars by similarity to the query, drop
> near-duplicates with **MMR**, and fit the result to a **count and/or token
> budget**. No embeddings, no model call, no network.

```python
from fewshot import select, format_examples

pool = [
    {"input": "2 + 2",  "output": "4",  "text": "2 + 2 = 4 addition"},
    {"input": "10 - 3", "output": "7",  "text": "10 - 3 = 7 subtraction"},
    {"input": "4 * 5",  "output": "20", "text": "4 * 5 = 20 multiplication"},
]

chosen = select("what is 6 + 9 addition", pool, k=2)
print(format_examples(chosen))
# Input: 2 + 2
# Output: 4
#
# Input: 10 - 3
# Output: 7
```

A bigger, more relevant example pool beats a fixed one — but stuffing every
example wastes tokens and a near-duplicate teaches the model nothing new.
`fewshot` keeps the prompt small and on-target.

## The problem

You have a pool of labeled examples and a fixed prompt budget. Two things go
wrong with "just paste the first N":

- the pasted examples aren't the ones most like *this* query, and
- the top-N are often **near-duplicates** of each other — redundant tokens that
  add no new signal.

`fewshot` ranks by lexical similarity, and (optionally) uses **maximal marginal
relevance** to trade a little relevance for diversity, then trims to your limits.

## API

```python
from fewshot import select, similarity, estimate_tokens, format_examples

select(query, pool, *, k=None, budget=None, count=estimate_tokens,
       text_key="text", mmr=False, lambda_=0.7)   # -> selected pool items, best first
similarity(a, b)        # term-frequency cosine over word sets, in [0, 1]
estimate_tokens(s)      # cheap ~4-chars-per-token estimate (min 1)
format_examples(examples, *, input_key="input", output_key="output",
                template="Input: {input}\nOutput: {output}", sep="\n\n")
```

- `k` caps the **count**; `budget` caps the **total** of `count(text)` (defaults
  to the token estimate). Use either, both, or neither.
- `mmr=True` switches from pure top-k to greedy MMR: each pick maximizes
  `lambda_ * sim(query, item) - (1 - lambda_) * max sim(item, already_picked)`.
  Higher `lambda_` favors relevance; lower favors diversity.
- `text_key` is the field ranked on; the returned objects are your original pool
  items, untouched. An empty pool returns `[]`.

## CLI

```bash
fewshot pool.jsonl --query "reset my password" --k 3
fewshot pool.jsonl --query "..." --mmr --budget 400 --format
cat pool.jsonl | fewshot - --query "..." --text-field body
```

`POOL` is JSONL (one exemplar per line) or `-` for stdin. By default the
selected items are printed back as JSONL; `--format` prints the rendered
few-shot block instead. A one-line summary goes to stderr.

## How selection works

1. score every pool item by `similarity(query, item[text_key])` — case-insensitive
   term-frequency cosine over word sets (stdlib `re` + `math`)
2. order them: top-by-score, or greedy **MMR** when `mmr=True` (penalizes
   resembling an already-picked item, so near-duplicates don't all make the cut)
3. walk the ranked list, keeping items while `k` and the token `budget` allow

Every step is deterministic and offline — same pool and query, same selection.

## Layout

```
fewshot/
  select.py   estimate_tokens, similarity, select (ranking + MMR + budget)
  format.py   format_examples — render exemplars into a prompt block
  cli.py      the `fewshot` command
```

MIT. Stdlib only — no dependencies, no network, no API keys.
