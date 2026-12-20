# Which turns should a personal AI read?

[Project home](../../README.md) · [中文主页](../../README.zh-CN.md) · [Fixed protocol](protocol.md) · [Reader receipts](results.csv) · [Coverage receipts](stages.csv)

On [LongMemEval_S](../README.md), we replayed all 121 answerable questions in the official English multi-session category. The 12 questions designed for abstention are excluded. This comparison evaluates **retrieval and selection of original conversation turns** under one reader budget. It does not measure how well a service extracts, updates or reasons over facts.

## Findings

**Mem0 retrieved the relevant turns more often than its final prompt showed.** On 28 of the 29 questions where standalone Lengxuan delivered all the marked turns and Mem0’s hit-order prompt did not, the original Mem0 hits already contained every marked turn. On 17 of those 28, the answer also went from a strict miss to a pass.

| Input to GPT-6.3 Astra high | Correct / 121 | Strict / 121 | Unresolved strict | Refusals | Mean history tokens | Mean prompt tokens |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Graphiti Core 1.0.1 · episode BM25 | 69 | 64 (52.9%) | 5 | 33 | 4,085.4 | 4,381.3 |
| Mem0 OSS 2.2.1 · raw hybrid | 79 | 69 (57.0%) | 8 | 28 | 4,087.7 | 4,383.6 |
| Lengxuan 0.1.1 · standalone | 96 | 87 (71.9%) | 8 | 13 | 3,948.6 | 4,244.5 |
| Mem0 + parent lookup + Lengxuan | 97 | 90 (74.4%) | 8 | 13 | 3,947.4 | 4,243.3 |

The maximum serialized history was **4,096** in every arm. The 484 distinct reader prompts produced 398 unique grading packets. We used 68 anonymous grading calls across two ballots. All responses parsed. We checked all 484 body digests and lengths by independently rebuilding the inputs, then regenerated the reader and grader prompts and matched the votes.

[Graphiti](https://github.com/getzep/graphiti) powers Zep. The row here covers its original episode search with an embedded database. **Zep Cloud was not tested.** See the [Zep FAQ](https://help.getzep.com/faq) for the distinction. For [Mem0 OSS](https://docs.mem0.ai/open-source/overview) we used raw insertion with `infer=False`. Neither raw-search packing rule is a claim about the vendor’s recommended end-to-end configuration.

### Strict passes on the same questions

| First arm compared with second | First alone passed | Second alone passed | Difference in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Lengxuan vs Mem0 | 22 | 4 | +14.9 | +7.4 to +23.1 |
| Lengxuan vs Graphiti episodes | 27 | 4 | +19.0 | +10.7 to +27.3 |
| Mem0 + parent lookup + Lengxuan vs Mem0 | 22 | 1 | +17.4 | +10.7 to +24.8 |
| Mem0 + parent lookup + Lengxuan vs Lengxuan | 6 | 3 | +2.5 | −2.5 to +7.4 |

Differences use the unrounded counts. The combined setup led by three passes over standalone Lengxuan. Its interval includes zero. Intervals describe 20,000 paired bootstrap samples of whole questions with replacement (seed 20261221, sorted positions 500 and 19,500 starting at one). They do not capture model variation across runs, shared histories, grader bias, or tuning on this split. There is no multiple-comparison adjustment.

### Which histories benefited?

| Strict passes by reference group | Questions | Graphiti | Mem0 | Lengxuan | Mem0 + parents + Lengxuan |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference span under 24 hours | 40 | 19 | 23 | 31 | 30 |
| Reference span at least 24 hours | 81 | 45 | 46 | 56 | 60 |
| Two reference sessions | 75 | 50 | 52 | 57 | 58 |
| Three | 24 | 10 | 10 | 16 | 16 |
| Four | 16 | 2 | 5 | 11 | 12 |
| Five | 6 | 2 | 2 | 3 | 4 |

The time and session groups overlap. Pooling the last three rows for interpretation gives 30/46 for standalone Lengxuan and 17/46 for Mem0. This accounts for 13 of the 18 net gains. The five-session group is too small to support a reliable ranking.

### Where did the evidence go?

Mem0 had every marked turn in its 128 hits on **103 of 111** scorable questions. After fitting those hits in order, the reader had all the markers on **69**. That gap of **34 questions** is why we care about selection after retrieval. Standalone Lengxuan had complete candidates on 102 and preserved all markers on 98. Its advantage here appeared when deciding what fit.

| Configuration | Complete candidates / 111 | Missing from candidates | Lost full coverage while fitting | Delivered all / 111 | Mean sessions sent | Mean turns sent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Graphiti episodes | 82 | 29 | 19 | 63 | 9.3 | 19.0 |
| Mem0 raw turns | 103 | 8 | 34 | 69 | 6.3 | 15.7 |
| Lengxuan | 102 | 9 | 4 | **98** | 14.4 | 52.3 |
| Mem0 + parent lookup + Lengxuan | **104** | 7 | 7 | 97 | 14.6 | 52.3 |

Candidates are the 128 returned turns for raw search and all turns of up to 16 selected sessions for the Lengxuan arms. Candidate counts and work differ. Each of the 111 questions is counted once at the first loss or at delivery. All reference sessions were visible at question time. The ten questions with missing markers stay in the 121-question answer study and in the mean input sizes. A marker is one annotated location. Other turns may contain the same information.

On the 99 questions where **both** standalone Lengxuan and Mem0 had complete candidates, they delivered all markers on 97 and 69 questions respectively. Strict passes were 80 and 63. These are descriptive checks on a subset determined by retrieval. In the full sample, even the 98 complete Lengxuan histories yielded only 80 strict passes. A reader can overlook evidence, misinterpret it or fail to quote it.

### Three questions to inspect

- **103 · Two aquariums.** Both source turns were about aquatic plants. In the Mem0 hit list, positions 23 and 43 (one-based) correspond to `s35t0` and `s10t0`. Neither of these turns fit the hit-order prompt. Other turns mention the first fish. The second tank’s inventory was absent. The reader abstained. With the same Mem0 rankings and a parent lookup, Lengxuan delivered both original turns. The reader cited a single betta and the other tank’s 10 + 5 + 1 fish. **Both prompts used 4,082 history tokens.** Standalone Lengxuan also passed, using 3,653.
- **198 · Four road trips.** Every configuration delivered both markers. Each reader got the total of 3,000 miles right. Only one of standalone Lengxuan’s two proposed quotes matched exactly. Both raw configurations and the combined arm passed. This loss came after delivery.
- **207 · Arrival time.** All four answers gave the correct time. One of the two grounding votes was uncertain for each Lengxuan arm. Both raw configurations passed. This was the only strict loss for the combined setup against Mem0. It shows how grading uncertainty can shift a close comparison.

These paraphrases use public row indices. To inspect the actual selected turns locally, rebuild with `--bodies` below and open the four files for the relevant index. The coverage and ballot tables let you check the counts without sharing any transcripts.

## How we made the comparison

1. Project the question and all strictly earlier sessions into a fresh archive. Each question gets a new store. The benchmark provides wall times at session resolution. Treat them as UTC and preserve turn order. Across the 121 projections this gives 5,695 session instances with 59,109 turns. Retrieval receives opaque IDs, original text, roles and historical times. Only the preparation step sees the question category. The reader receives the question, time and selected history with no method name, annotations or reference answer.
2. Rank the same visible history in four ways. Neither index uses an LLM to summarize, extract or rewrite facts. The [Mem0 adapter](mem0.md) runs the actual OSS SDK and Qdrant in memory. The [Graphiti adapter](graphiti.md) uses the native Relate episode index. The two raw arms request 128 hits, admit whole turns in returned order, skip any that do not fit, group by first accepted session and restore chronological order inside a session.
3. In the standalone Lengxuan arm, [four-channel retrieval](../retrieval.md) ranks sessions before selecting turns across the top 16. In the combined arm, take the first 16 distinct parent sessions in Mem0 hit order and fetch their full visible text before calling `pack`. Both use the released v0.1.1 selector and retain its internal top-five cost ceiling. **Fetching parent sessions can introduce turns outside the original 128 hits.** This comparison tests that integration as a whole. It does not isolate the effect of reranking.
4. Rebuild every delivered turn from the source. Count the compact JSON history array with `o200k_base`, including timestamps, roles, quoting and punctuation. Reject any history above 4,096 tokens. Never pad. Instructions, question and question time are common within each question. Prompt counts include those fields and exclude service overhead. The experiment matches the history ceiling, with different indexing, candidate access, reasoning and output costs.
5. Start a separate GPT-6.3 Astra high call for each distinct prompt. Disable tools, external memory, apps and plugins. One answer per input. Freeze the responses and input digests before opening references for grading. Use [the exact prompts and parsers](ballot.py). The CLI version was `0.179.0-alpha.5.1`. All calls used the same model identifier and effort. The managed model can change and generation can vary.
6. Locate each cited substring exactly in the supplied turns. Show the grader up to two alternative matches with speaker, time and up to 190 characters on each side. Each anonymous packet includes question, time, public reference, response and these excerpts. Identical packets share votes. Shuffle twice in batches of at most 12, with at most one answer per question in each batch. Each grading call uses the same model and effort in a fresh context. The two votes can share biases.
7. Each vote scores correctness and grounding separately as 1, 0 or −1 (uncertain). A strict pass needs two yes votes on **both**, valid output, a substantive answer and at least one quote with **every** quote located. Disagreement on an axis makes it unresolved. A definite failure on either axis defeats a strict pass. Abstentions fail and incomplete turn markers do not remove a question from answer scoring. The [recount](score.py) also reports unresolved and invalid outputs separately.

The public split was used in development, including our [earlier reader study](../reader.md). That study compared internal variants under a different budget rule. Its 91/121 is not a row in this run. Here, every arm was answered and graded afresh. These are exploratory results under a custom citation rubric. They do not establish a market ranking, an official leaderboard score, performance in Chinese, or an effect on a person's actual choices.

## Recount without models

Run this command from the repository root with Python 3.10+ and the standard library.

```sh
python benchmarks/arena/score.py
```

The two CSVs carry counts, identifiers, digests and ballots only. `index` is the zero-based position in the pinned 500-question file. `graph`, `mem`, `lx` and `memlx` denote Graphiti, Mem0, standalone Lengxuan and Mem0 with parent lookup and Lengxuan. `day` means visible reference times span at least 24 hours. `required` counts distinct reference sessions. `marked`, `candidate_hits` and `hits` count annotated turns required, available to selection and delivered. All three are −1 if any reference lacks a positive marker. SHA-256 fields cover UTF-8 JSON with sorted keys, unescaped Unicode, no extra whitespace and no trailing newline. The packet digest excludes the temporary ballot row number.

## Rebuild the inputs locally

Use a clean environment. Get the [pinned dataset and E5 files](../README.md#run-locally). Keep all inputs and generated text outside the checkout. The reference used Python 3.13.12 on macOS arm64 with NumPy 2.5.5, ONNX Runtime 1.32.0, tokenizers 0.23.3 and tiktoken 0.14.0. The tokenizer may download a public vocabulary on first use.

```sh
python -m pip install '.[e5]'
export E5_DIR=../inputs/e5
export DATA=../inputs/longmemeval_s_cleaned.json
python benchmarks/arena/project.py --data "$DATA" --out ../inputs/rows.jsonl
```

Run [Mem0](mem0.md#reproduce) and [Graphiti](graphiti.md#reproduce-the-ranking) in their separate environments. Return to the original Lengxuan environment. Choose new output paths each time.

```sh
python benchmarks/arena/rebuild.py --data "$DATA" --e5 "$E5_DIR" \
  --mem ../inputs/mem0.jsonl --graph ../inputs/graphiti.jsonl \
  --out ../inputs/receipts.csv --bodies ../inputs/bodies --check
python benchmarks/arena/stages.py --data "$DATA" --e5 "$E5_DIR" \
  --mem ../inputs/mem0.jsonl --graph ../inputs/graphiti.jsonl \
  --out ../inputs/stages.csv --check
cmp ../inputs/stages.csv benchmarks/arena/stages.csv
```

The first command can also run a smoke test with `--limit 3`. Both scripts verify the history token counts and reader input digests after assembly. Small embedding differences across platforms may affect close ranks. A mismatch needs investigation before attributing an answer difference to a reader.

## Repeat the model experiment

[prompts.py](prompts.py) creates local text files and never calls a provider. Use **only the contents of each .txt file** for a fresh, tool-free model call. Store the plain response under the same filename in a new, empty reply directory for each run. Keep the keys file local. Run all reader calls before creating the grading inputs. Use one fixed model and setting across arms. New model calls may incur charges.

```sh
python benchmarks/arena/prompts.py readers --bodies ../inputs/bodies --out ../inputs/reader
# Answer the reader/*.txt files into ../inputs/answers.
python benchmarks/arena/prompts.py graders --bodies ../inputs/bodies --data "$DATA" \
  --reader-dir ../inputs/reader --replies ../inputs/answers --out ../inputs/grader
# Grade the grader/*.txt files into ../inputs/ballots.
python benchmarks/arena/prompts.py collect --grader-dir ../inputs/grader \
  --replies ../inputs/ballots --out ../inputs/new-votes.csv
python benchmarks/arena/score.py --votes ../inputs/new-votes.csv
```

Alternative votes must match every published input digest. The original raw chats, generations, hosted service logs, model files and data downloads are excluded from this repository. Recounting public votes checks the arithmetic. Independently assessing a new answer requires a fresh replay.
