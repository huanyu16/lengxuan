# Replaying LongMemEval_S

[replay.py](replay.py) runs retrieval and packing on the public [LongMemEval](https://github.com/xiaowu0162/LongMemEval) cleaned S split. It measures whether all annotated turns reach a reader and how many tokens the serialized history costs. It does not generate or grade answers.

[Mem0, Graphiti and Lengxuan at 4,096 history tokens](arena/README.md) · [Compare the two selectors](compare.md) · [Audit reader scores and citations](reader.md)

## Run locally

Install the E5 extra from the repository root. Obtain the files below from the original publishers and keep them outside the checkout. The dataset, model weights and tokenizer files are separate downloads subject to their own terms.

| Local file | Pinned source |
| --- | --- |
| `longmemeval_s_cleaned.json` | [LongMemEval cleaned S](https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json) |
| `e5/model.onnx` | [multilingual-e5-small quantized ONNX](https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/model_qint8_avx512_vnni.onnx) |
| `e5/tokenizer.json` | [multilingual-e5-small tokenizer](https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx/tokenizer.json) |

Save the quantized model as `model.onnx`. [Four-channel retrieval](retrieval.md) includes download commands and file hashes. The example places the files in a sibling directory called `inputs`. The first call to tiktoken may fetch its public `o200k_base` vocabulary. For offline runs, populate its cache first and point `TIKTOKEN_CACHE_DIR` to that directory. The script validates the dataset and E5 file hashes on every run.

```sh
python -m pip install '.[e5]'
python benchmarks/replay.py --data ../inputs/longmemeval_s_cleaned.json --e5 ../inputs/e5 --limit 5
python benchmarks/replay.py --data ../inputs/longmemeval_s_cleaned.json --e5 ../inputs/e5 --check
```

The first command after installation runs a smoke test on five questions. It still reads the full 277 MB JSON file. The second runs all 500 questions, emits a summary to stdout, and exits with a failure if it differs from [expected.json](expected.json). Progress goes to stderr every 25 questions. On the reference run the first five questions used 20,899 history tokens across 255 eligible sessions.

## What counts as complete

The dataset gives each session a wall time and no time zone. The replay interprets all times as UTC, ignores weekday annotations, assigns each turn the time of its session, and preserves input order. It skips sessions at or after the question time. The selector receives the question, timestamps, roles, text and position IDs. The session references, answer, markers and question category stay out of that input.

After selection, the script checks that the receipt identifies the exact turns in the returned JSON. Complete coverage requires **every** turn marked `has_answer: true` in **every** referenced session. A missing positive annotation in any reference makes a question unscorable. A marked turn excluded by the timestamp rule counts as missing. The 30 abstention questions contribute to the token totals only.

| Overlapping group | Questions | Scorable | Complete |
| --- | ---: | ---: | ---: |
| Answerable | 470 | 438 | 379 |
| At least two reference sessions | 300 | 268 | 215 |
| Visible references span at least 24 hours | 201 | 180 | 166 |
| Official `multi-session` category | 121 | 111 | 99 |

The official category uses the question type, while the other groups use information about the reference sessions. Each group uses its own denominator. No result here measures the causal effect of memory on a person's decision. The split was used during development.

## Reproducibility

Across 500 questions, the top-five baseline used 2,152,022 serialized history tokens. Removing 2,348 whole turns from the wider selection brought the total to 2,099,610. The script independently re-counts the compact JSON history array with `o200k_base` and checks each question's cap. These totals exclude the question, instructions and model output.

The receipt digest covers the ordered session and turn positions plus the baseline, pre-trim and final history charges for every question. It contains no source text. The reference used Python 3.13 on an Apple silicon CPU, NumPy 2.5.5, ONNX Runtime 1.32.0, tokenizers 0.23.3 and tiktoken 0.14.0. Floating-point or quantized kernels can vary by machine. If the digest differs, inspect the group totals and package versions before drawing conclusions about retrieval quality.
