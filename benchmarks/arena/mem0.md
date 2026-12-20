# Mem0 OSS with local Qdrant

We tested whether Mem0 can find the original turns that a reader needs under the [shared budget](protocol.md). The [adapter](mem0_rank.py) calls the Python SDK from [mem0ai 2.2.1](https://pypi.org/project/mem0ai/2.2.1/). This is a raw-turn retrieval experiment. It excludes automatic fact extraction and consolidation, hosted Mem0 and optional rerankers.

## What determined the order

- [Projection](project.py) enforces the question-time cutoff and removes evaluation fields upstream. The ranker receives no cutoff, answer key or later feedback. Each question gets a fresh `Memory.from_config`, SQLite history in RAM and a new `QdrantClient(":memory:")`. The same fixed user filter applies on insert and search. Every user and assistant message is stored separately with its original role and content formatted as `role: text`. The adapter maps SDK IDs back to turn IDs after insertion. Timestamps and IDs stay out of the text.
- `Memory.add(..., infer=False)` stores the turns verbatim. The adapter supplies 384-dimensional [multilingual-e5-small embeddings](../retrieval.md) in input order. It uses `passage: ` batches of eight and a separate `query: ` batch of one, truncated at 128 model tokens. This shares the E5 weights with Lengxuan. The units encoded differ because Lengxuan embeds user summaries by session.
- `Memory.search(..., top_k=128)` uses the SDK's hybrid search. It requests up to 512 cosine hits and 512 sparse hits through Qdrant, with FastEmbed's `Qdrant/bm25` and Qdrant's IDF modifier. Only dense hits at or above the default semantic threshold of 0.1 can survive. With keyword hits, Mem0 averages the cosine score and its query-dependent sigmoid-normalized BM25 score, using zero for a missing keyword score. Without keyword hits it uses cosine alone. A keyword-only match outside the dense pool cannot enter.
- The clean environment omits the optional spaCy models. Mem0 passes the original text to FastEmbed without spaCy lemmatization and applies no entity boost. FastEmbed still performs its own English text processing. The `rerank` flag stays false. We keep the exact returned order. [Assembly](assemble.py) handles the final 4,096-token cap and the separate Mem0 + Lengxuan arm.

## Reproduce

Use a fresh Python 3.13 environment from the repository root. The measured host used Python 3.13.12 on macOS arm64. Close scores can change on another platform. Fetch the [pinned E5 files](../retrieval.md) into `$E5_DIR`. Prepare the projected JSONL from [project.py](project.py) at `../inputs/rows.jsonl` and use a new output path for each run. Preparing the dependencies and models needs network access. It does not use the questions.

```sh
python3.13 -m venv ../mem0-env
../mem0-env/bin/python -m pip install '.[e5]' mem0ai==2.2.1 qdrant-client==1.20.1 fastembed==0.10.0 \
    numpy==2.5.5 onnxruntime==1.32.0 tokenizers==0.23.3 tiktoken==0.14.0 \
    huggingface-hub==2.8.0 openai==3.74.1
export FASTEMBED_CACHE_PATH="$(mktemp -d)" HF_HUB_DISABLE_TELEMETRY=1
../mem0-env/bin/python -IB - <<'PY'
import os
from pathlib import Path
from huggingface_hub import snapshot_download

commit = "22b8d2af71a76161e18dd432d2cee0eefa66e412"
snapshot = Path(snapshot_download(
    "Qdrant/bm25", revision=commit, cache_dir=os.environ["FASTEMBED_CACHE_PATH"],
    allow_patterns=["*.txt", "config.json"],
))
# The SDK resolves "main" offline. Point only this run's private cache at the commit.
ref = snapshot.parents[1] / "refs" / "main"
ref.parent.mkdir(exist_ok=True)
ref.write_text(commit)
PY
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
../mem0-env/bin/python -IB benchmarks/arena/mem0_rank.py \
  --rows ../inputs/rows.jsonl --e5 "$E5_DIR" --out ../inputs/mem0.jsonl
```

The ranker disables telemetry, selects offline mode and blocks Python socket connection, send-to and DNS events. The SDK initializes default provider objects with dummy strings. Before inserting data the adapter disconnects the LLM and installs the local E5 encoder. No API key or model service is required. Warnings about unsupported local payload indexes and missing optional spaCy models are expected. A missing BM25 encoder stops the run.

The output contains only a projected question index and its ordered turn IDs per line. To check repeatability, run the same command in another process with a new output path and compare the files with `cmp`. Use identical input order because the quantized E5 model can be sensitive to batching.

## Reference checks

The 121 projected questions covered 5,695 session instances and 59,109 turns, counted separately per question. There were 409–567 turns per question, with 25 histories longer than the 512-hit dense pool. Every question returned 128 distinct IDs from its eligible history. The 15,488 positions count candidates before applying the reader budget. They say nothing by themselves about relevance.

| File | SHA-256 |
| --- | --- |
| Projected input | `3e15c9dfa4ba41dfb58f4b4d13cb80e847da0d85a07565a16b5ddc91665f3c3e` |
| Ranked IDs | `2a0213bb499622175622770cf0748a317211239e5c0d4f36d606ce03220269eb` |
