"""Run the in-process Mem0 OSS turn retriever on projected, label-free questions."""

import argparse
import json
import os
import sys
import tempfile
import time
from collections import deque
from importlib.metadata import version
from pathlib import Path


def offline(event, args):
    if event in {"socket.connect", "socket.sendto", "socket.getaddrinfo"}:
        raise PermissionError("Networking is disabled for the retrieval run")


class Vectors:
    """Supply the shared encoder through Mem0's embed interface."""

    def __init__(self, encoder, texts):
        self.encoder = encoder
        batch = encoder._encode(["passage: " + t for t in texts], 8)
        self.pending = deque(zip(texts, batch, strict=True))

    def embed(self, text, memory_action=None):
        if memory_action == "add":
            expected, vector = self.pending.popleft()
            if text != expected:
                raise ValueError("Embedding request differs from the inserted turn")
            return vector.tolist()
        return self.encoder._encode(["query: " + text], 1)[0].tolist()


def rank(row, encoder):
    from mem0 import Memory
    from mem0.memory.telemetry import MEM0_TELEMETRY
    from qdrant_client import QdrantClient

    if MEM0_TELEMETRY or version("mem0ai") != "2.2.1":
        raise RuntimeError("Expected Mem0 OSS 2.2.1 with telemetry disabled")
    turns = [turn for s in row["sessions"] for turn in s["turns"]]
    if not turns:
        return []
    texts = [turn["role"] + ": " + turn["text"] for turn in turns]
    names = [turn["id"] for turn in turns]
    if len(names) != len(set(names)):
        raise ValueError("Repeated turn ID")
    vectors = Vectors(encoder, texts)
    client = QdrantClient(":memory:")
    config = {
        "history_db_path": ":memory:",
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": "visible",
                "client": client,
                "embedding_model_dims": 384,
            },
        },
        "llm": {"provider": "openai", "config": {"api_key": "unused"}},
        "embedder": {"provider": "openai", "config": {"api_key": "unused"}},
    }
    try:
        with Memory.from_config(config) as memory:
            memory.embedding_model = vectors
            memory.llm = None
            messages = [
                {"role": turn["role"], "content": text}
                for turn, text in zip(turns, texts, strict=True)
            ]
            added = memory.add(messages, user_id="reader", infer=False)["results"]
            if vectors.pending or [r["memory"] for r in added] != texts:
                raise RuntimeError("Turn insert failed")
            mapping = {r["id"]: name for r, name in zip(added, names, strict=True)}
            if len(mapping) != len(names):
                raise RuntimeError("Duplicate Mem0 IDs")
            if not memory.vector_store._get_bm25_encoder():
                raise RuntimeError("Qdrant/bm25 assets must be cached before the run")
            found = memory.search(row["question"], top_k=128, filters={"user_id": "reader"})
            ranked = [mapping[r["id"]] for r in found["results"]]
            if len(set(ranked)) != len(ranked) or len(ranked) > 128:
                raise RuntimeError("Invalid ranking")
            return ranked
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--e5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    os.environ.update(
        MEM0_TELEMETRY="false",
        HF_HUB_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
    )
    sys.addaudithook(offline)
    from lengxuan import load_e5

    encoder = load_e5(args.e5)
    with tempfile.TemporaryDirectory() as home:
        os.environ["MEM0_DIR"] = home
        with args.rows.open(encoding="utf-8") as source, args.out.open("x") as stream:
            for line in source:
                row = json.loads(line)
                if set(row) != {"id", "question", "sessions"}:
                    raise ValueError("Expected a projected question")
                start = time.monotonic()
                order = rank(row, encoder)
                print(json.dumps({"id": row["id"], "order": order}), file=stream, flush=True)
                print(row["id"], len(order), round(time.monotonic() - start, 3), flush=True)


if __name__ == "__main__":
    main()
