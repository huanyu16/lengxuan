# Reproducing the four-channel ranking

The measured configuration uses the full question and a local [multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) encoder. The default three-channel option runs without the model and produces a different ranking.

## Install and fetch the pinned encoder

Run from the repository root. The commands download two files into a user cache outside the repository. The package does not fetch the E5 model automatically. The model and tokenizer remain subject to their upstream license.

```sh
python -m pip install '.[e5]'
export E5_DIR="$HOME/.cache/lengxuan/e5"
mkdir -p "$E5_DIR"
url="https://huggingface.co/intfloat/multilingual-e5-small/resolve/614241f622f53c4eeff9890bdc4f31cfecc418b3/onnx"
curl -fL "$url/tokenizer.json" -o "$E5_DIR/tokenizer.json"
curl -fL "$url/model_qint8_avx512_vnni.onnx" -o "$E5_DIR/model.onnx"
python -c 'import os, lengxuan; lengxuan.load_e5(os.environ["E5_DIR"])'
```

The last command checks the file contents and opens a CPU inference session. These are the expected SHA-256 digests.

| Local file | Digest |
| --- | --- |
| `model.onnx` | `dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88` |
| `tokenizer.json` | `0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39` |

Use the same encoder for multiple questions. The following function accepts the session format described in the [project guide](../README.md).

```python
import os
from lengxuan import load_e5, retrieve_and_pack

encoder = load_e5(os.environ["E5_DIR"])


def prepare(question, at, sessions):
    return retrieve_and_pack(question, at, sessions, encoder=encoder)
```

`retrieve_and_pack` removes future and simultaneous records before ranking. Callers must supply trustworthy timestamps and the versions of the messages available at that time. A custom encoder can be any callable accepting the question and an ordered list of user summaries, returning one finite similarity score per session. Only use an encoder you trust with that text.

## How a session earns a rank

1. Score each full conversation with BM25, including role labels and replies.
2. Score the concatenated user terms from each conversation with BM25.
3. Score every user turn against the collection of all visible user turns. Keep the best score per session, or zero if the session has no user turns.
4. For the four-channel configuration, compare the full question with one summary per session. Keep the first `max(1, 100 // n)` whitespace-separated words of each of the `n` user turns. Use an empty summary for a session with no user turns. Encode passages in groups of eight and the query separately, with E5 prefixes and a 128-token limit. Apply masked mean pooling, unit normalization and a dot product.

Each BM25 channel uses lowercase runs matching `[a-z0-9]+`, unique query terms, `k1 = 1.5` and `b = 0.75`. Questions without ASCII words or digits receive ties on every lexical channel. That limits applicability to other languages even with multilingual embeddings.

Round each score multiplied by one million to the nearest integer. For each session, sum `1 / (10 + rank)` across channels using one-based ranks. Both the channels and the final sort resolve ties by original input order. The packer considers up to the first sixteen sessions. Changing input order or batch boundaries can change the result.

The reference CPU run used NumPy 2.5.5, ONNX Runtime 1.32.0 and tokenizers 0.23.3 on macOS arm64. Floating-point and quantization differences can affect close rankings on other platforms.
