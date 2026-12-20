# Connecting a memory store to Lengxuan

Place Lengxuan between the history you already have and the model that will answer. You own persistence, permissions and the choice of answering model.

## Pick an entry point

- Use `pack(question, at, sessions)` with a ranked list from your own search system. Preserve the order it would have returned at the time of the question. Only the first 16 eligible, nonempty sessions are considered.
- Use `retrieve_and_pack(question, at, sessions)` with unranked sessions for the built-in three lexical channels. These score the whole session, all user turns together and the strongest individual user turn.
- Supply `encoder=load_e5(path)` to add the fourth channel used in the [measured setup](../benchmarks/retrieval.md). Load the encoder once and reuse it. A custom encoder will see the question and summaries of user turns. Choose a trusted implementation.

The [observatory example](../examples/observatory.json) is a complete JSON request. The CLI reads one request from stdin. The example below assumes that you have [set up E5](../benchmarks/retrieval.md) and exported `E5_DIR`.

```python
import json
import os
from pathlib import Path

from lengxuan import canonical, load_e5, retrieve_and_pack

encoder = load_e5(os.environ["E5_DIR"])
request = json.loads(Path("examples/observatory.json").read_text(encoding="utf-8"))
body, receipt = retrieve_and_pack(**request, encoder=encoder, max_history=4096)
print(canonical(body))
print(receipt["selected"])
```

## Supply historical records

| Object | Required keys |
| --- | --- |
| Request | `question`, `at`, `sessions` |
| Session | `id`, `at`, `turns` |
| Turn | `id`, `at`, `role`, `text` |

Use these exact fields. Roles are `user` and `assistant`. Give sessions and turns unique opaque IDs within each type. Each ID must contain 1–128 ASCII letters, digits, dots, hyphens or underscores. Timestamps include seconds and an explicit UTC offset, for example `2026-06-10T18:00:00+08:00`. Sessions and turns at or after the cutoff are excluded. Visible turns are sorted by time, with input order breaking ties. The reader sees UTC session times at minute resolution.

Restrict access before retrieval. Supply only versions of the text and rankings that existed at the cutoff. A timestamp cannot detect later edits to an old record. Treat retrieved text as untrusted evidence. Check that a past preference, instruction or authorization still applies before acting.

## Read the receipt

`body` contains the question, time and context. The CLI writes it to stdout. `--receipt` sends a separate record to stderr. Keep the receipt local if its IDs are sensitive.

| Receipt field | Meaning |
| --- | --- |
| `old_tokens` | Serialized top-five history, used as this question's cost ceiling |
| `wide_tokens` | Serialized history before the final trim |
| `limit`, `spent` | Effective ceiling and measured final cost |
| `sessions`, `turns`, `removed` | Sessions and turns retained, and turns removed by the final trim |
| `selected` | Session and turn IDs in the same order as the delivered evidence |

Both selection passes use an inner budget of 4,096 tokens for role-prefixed turns. The outer limit measures the compact JSON history array using `o200k_base` and `canonical`, including headers, roles and escaping. The CLI option `--max-history` or Python keyword `max_history` can lower this limit. Use a positive integer. The empty array costs one token.

The final pass removes whole turns in reverse order of admission, restores display order and recounts after each removal. The question, system instructions, model wrapper, receipt and generated answer have separate costs. The first call to tiktoken may download its public vocabulary. For offline runs, populate `TIKTOKEN_CACHE_DIR` before disconnecting.
