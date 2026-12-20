# 棱选 · Lengxuan

[中文说明](README.zh-CN.md) · [Run the benchmark](benchmarks/README.md) · [Reader evaluation](benchmarks/reader.md)

**Find evidence across conversations and fit it into a measured token budget.** Lengxuan is a Python library and CLI for assembling context before a model answers a question. It returns complete historical turns and a separate receipt with their source IDs and cost.

Suppose a visitor asks where to stand for a telescope workshop and when to come back if it rains. The location is in the first conversation. The backup date is in the sixth. In the [synthetic example](examples/observatory.json), stopping at five sessions misses the date. Lengxuan retains both facts in **163 tokens** under the original **186-token** budget. A later revision stays out.

## Try it in a minute

Use Python 3.10 or later. Run these commands in a fresh environment.

```sh
git clone https://github.com/huanyu16/lengxuan.git
cd lengxuan
python -m pip install .
lengxuan --ranked --receipt < examples/observatory.json
```

Standard output contains the reader input. The optional receipt goes to standard error. The first use of tiktoken may download its public vocabulary. You can warm the cache before working offline. Lengxuan does not call an answering model or upload conversations.

```python
import json
from pathlib import Path
from lengxuan import canonical, pack

request = json.loads(Path("examples/observatory.json").read_text(encoding="utf-8"))
body, receipt = pack(**request, max_history=4096)
print(canonical(body))             # question, UTC time and selected history
print(receipt["spent"])            # 163
print(receipt["selected"][-1])     # {'session_id': 's6', 'turn_ids': ['u6', 'a6']}
```

### Choose the input that matches your setup

| Input | CLI | Python |
| --- | --- | --- |
| Sessions already ranked at question time | `lengxuan --ranked` | `pack(**request)` |
| Unranked sessions, no embedding model | `lengxuan` | `retrieve_and_pack(**request)` |
| **Measured four-channel configuration** | `lengxuan --e5 "$E5_DIR"` | `retrieve_and_pack(**request, encoder=load_e5(path))` |

For the measured version, [install the E5 extra and fetch the two pinned model files](benchmarks/retrieval.md). The same Python example then accepts unranked sessions.

```python
import os
from lengxuan import load_e5, retrieve_and_pack

encoder = load_e5(os.environ["E5_DIR"])
body, receipt = retrieve_and_pack(**request, encoder=encoder)
```

## How selection works

1. **Rewind to the question.** Drop sessions and turns at or after the cutoff, then order each remaining session by turn time. For unranked inputs, fuse BM25 on the entire conversation, user text and strongest user turn, plus an optional local E5 channel. Input order breaks ranking ties.
2. **Establish a cost ceiling.** Use the top five sessions to construct a baseline with user turns first, then relevant replies. Count its serialized history, including timestamps, keys, escaping and punctuation.
3. **Consider up to sixteen sessions.** Recompute the marginal value of every remaining turn after each selection. Reward relevant terms, uncovered terms, related neighbors and session diversity. Discount exact repeats and long turns. The baseline and this pass each use 4,096 tokens for role-prefixed turns.
4. **Fit the actual payload.** Restore presentation order, remove whole turns in reverse admission order and recount until the history costs no more than the baseline or a smaller caller limit. Use `canonical` for matching serialization.

`max_history` and `--max-history` apply to the compact JSON **context array** with `o200k_base`. The question, prompt, receipt, model-specific formatting and generated answer have separate costs. An empty history costs one token. Omit the argument to reproduce the per-question cap from the experiment.

## Input contract

The [example request](examples/observatory.json) contains exactly `question`, `at` and `sessions`. Each session has `id`, `at` and `turns`. Each turn has `id`, `at`, `role` and `text`. Roles are `user` and `assistant`. Use unique opaque IDs within each type, 1–128 characters drawn from letters, digits, dots, hyphens and underscores. Supply ISO 8601 timestamps with seconds and an explicit offset. The reader sees UTC times at minute resolution. Turn IDs remain in the separate receipt.

Only supply records the current user is allowed to access and the versions that existed at the question time. A pre-ranked list must be ranked as of that time too. Treat retrieved text as untrusted evidence. A past suggestion, action or permission may no longer apply. The library does not manage access rights or check truth.

## Evidence from LongMemEval_S

| Measurement | Four channels, top five | Lengxuan, four channels with trim |
| --- | ---: | ---: |
| All marked turns delivered, multiple reference sessions | 195 / 268 | **215 / 268** |
| All marked turns delivered, official multi-session category | 86 / 111 | **99 / 111** |
| Answer correct and grounded in a separate reader study | 78 / 121 | **91 / 121** |
| Mean submitted prompt tokens in that study | 4,613.3 | **4,497.3** |

The [500-question replay](benchmarks/README.md) checks turn coverage and token costs. The [reader study](benchmarks/reader.md) used two model votes and exact quote checks on answerable English questions. Ten questions lacked complete turn labels, hence the different denominators. The trimmed version was evaluated after examining the wider run. Results are exploratory, with no claim of general superiority. English word matching is built in. Other languages need separate evaluation.

## Development

```sh
python -m unittest discover -s tests -v
python benchmarks/reader_scores.py
```

The tests use synthetic conversations. The second command recounts saved numerical judgments on public questions. See [LongMemEval](https://github.com/xiaowu0162/LongMemEval) and [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) for the upstream dataset and model.

[MIT License](LICENSE). The dataset and model weights are distributed separately by their publishers.
