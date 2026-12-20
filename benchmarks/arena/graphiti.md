# Graphiti episode search

This row measures how well [Graphiti](https://github.com/getzep/graphiti) retrieves original messages for a shared answer model. It covers **open-source episode full-text search**. Hosted Zep, entity and fact extraction, temporal graph traversal, embeddings and learned reranking are outside the scope of this run. The results cannot establish a lead over Zep's full memory system.

## Reproduce the ranking

Run from the repository root with the arena's filtered, question-time projection in `../inputs/rows.jsonl`. Use a new output path for each run. The reference environment used CPython 3.13.12 on macOS arm64, [graphiti-core 1.0.1](https://pypi.org/project/graphiti-core/1.0.1/) and the embedded Relate database.

```sh
python3.13 -m venv ../graphiti-env
../graphiti-env/bin/python -m pip install 'graphiti-core[relate]==1.0.1' 'relate-db==1.0.1'
../graphiti-env/bin/python -IB benchmarks/arena/graphiti_rank.py \
  --input ../inputs/rows.jsonl --output ../inputs/graphiti.jsonl
```

Each UTF-8 JSON line carries an integer question ID, the original question and its visible sessions. The upstream projection must enforce the time cutoff and withhold evaluation labels and later feedback. The ranker has no access to the cutoff itself. A minimal synthetic input looks like this.

```json
{"id":1,"question":"Which train did I book?","sessions":[{"id":"s0","at":"2023-06-01T09:00:00+00:00","turns":[{"id":"s0t0","at":"2023-06-01T09:00:00+00:00","role":"user","text":"I booked the train to York."}]}]}
```

## What the adapter does

1. Open a fresh in-memory `RelateDriver` per question and build Graphiti's indexes. Save one `EpisodicNode` per visible user or assistant turn through Graphiti's bulk episode operation. The content is `role: text`. The turn ID becomes the node UUID and its timestamp sets both `created_at` and `valid_at`. Time limits eligibility upstream and adds no recency boost here.
2. Check that the stored episode count matches the input. Pass the original question to Graphiti's `episode_search` with `SearchMethod.bm25`, `Reranker.rrf` and a limit of 128. In this version the SDK requests up to 256 candidates from its native full-text index. Reciprocal rank fusion preserves the order of this single list.
3. Verify the returned IDs are unique and the content and event time match the input. Write one line such as `{"id":1,"order":["s0t0"]}`, flush and close the database. Short result lists stay short. The shared downstream packer applies the answer model's context budget separately.

## Reference checks

The 121 questions contained 5,695 session instances and 59,109 turns, counting each question's history separately. Each returned 128 distinct, eligible turn IDs. These 15,488 positions measure candidate availability only. Relevance and answer quality require separate scoring.

Graphiti telemetry was disabled. Two fresh reruns, including one with network access blocked, produced byte-identical ranking files. The SHA-256 checks below depend on the exact input serialization, row order and anonymous IDs.

| File | SHA-256 |
| --- | --- |
| Projected input | `3e15c9dfa4ba41dfb58f4b4d13cb80e847da0d85a07565a16b5ddc91665f3c3e` |
| Ranked IDs | `71760c310fa5c248503e55b06a837cf21e5cb91e005e0e7ea50c438a3291473a` |
