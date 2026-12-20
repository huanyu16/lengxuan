"""Optional E5 channel, using local files and CPU inference only."""

from hashlib import sha256
from pathlib import Path

_DIGESTS = {
    "model.onnx": "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}


def _check_files(directory: Path) -> None:
    for filename, expected in _DIGESTS.items():
        digest = sha256()
        with (directory / filename).open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected {filename}. Check the pinned E5 model revision.")


def _configure(tokenizer):
    """Match the reference encoder's input shape and padding."""
    tokenizer.enable_truncation(max_length=128)
    tokenizer.enable_padding(pad_id=1, pad_token="<pad>")


class LocalE5:
    """Compute cosine similarities with the pinned multilingual-e5-small model."""

    def __init__(self, path: str | Path):
        directory = Path(path)
        _check_files(directory)
        try:
            import numpy as np
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ImportError("Install the optional 'e5' dependencies.") from exc

        self._np = np
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        _configure(self._tokenizer)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 5
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        self._model = ort.InferenceSession(
            str(directory / "model.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._names = [field.name for field in self._model.get_inputs()]

    def _encode(self, texts: list[str], batch_size: int):
        np = self._np
        vectors = []
        for start in range(0, len(texts), batch_size):
            batch = self._tokenizer.encode_batch(texts[start : start + batch_size])
            ids = np.array([record.ids for record in batch], dtype=np.int64)
            mask = np.array([record.attention_mask for record in batch], dtype=np.int64)
            inputs = {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": np.zeros_like(ids),
            }
            output = self._model.run(None, {k: inputs[k] for k in self._names})[0]
            pooled = (output * mask[:, :, None].astype(np.float32)).sum(axis=1)
            means = pooled / mask.sum(axis=1, keepdims=True)
            vectors.append(means / np.linalg.norm(means, axis=1, keepdims=True))
        return np.concatenate(vectors).astype(np.float32)

    def __call__(self, question: str, summaries: list[str]) -> list[float]:
        if not summaries:
            return []
        # Keep batch boundaries fixed. Quantization can depend on other batch items.
        passages = self._encode(["passage: " + s for s in summaries], 8)
        query = self._encode(["query: " + question], 1)
        return (query @ passages.T)[0].tolist()
