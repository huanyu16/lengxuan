"""Run the Graphiti episode retriever in a fresh embedded graph per question."""

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from importlib.metadata import version
from pathlib import Path

os.environ["GRAPHITI_TELEMETRY_ENABLED"] = "false"

from graphiti_core.driver.relate_driver import RelateDriver
from graphiti_core.nodes import EpisodeType, EpisodicNode
from graphiti_core.search.search import episode_search
from graphiti_core.search.search_config import EpisodeSearchConfig, Reranker, SearchMethod

LIMIT = 128


def episode(turn):
    when = datetime.fromisoformat(turn["at"])
    if when.tzinfo is None or turn["role"] not in ("user", "assistant"):
        raise ValueError("Invalid timestamp or role")
    return EpisodicNode(
        uuid=turn["id"],
        name="turn",
        group_id="q",
        source=EpisodeType.message,
        source_description="dialogue",
        content=f"{turn['role']}: {turn['text']}",
        created_at=when,
        valid_at=when,
    )


async def rank(row):
    if set(row) != {"id", "question", "sessions"}:
        raise ValueError("Expected the question and visible sessions only")
    nodes = [episode(t) for s in row["sessions"] for t in s["turns"]]
    source = {e.uuid: e for e in nodes}
    if len(source) != len(nodes):
        raise ValueError("Duplicate turn ID")
    driver = RelateDriver(":memory:")
    try:
        await driver.build_indices_and_constraints()
        await driver.episode_node_ops.save_bulk(driver, nodes)
        counts, _, _ = await driver.execute_query("MATCH (e:Episodic) RETURN count(e) AS n")
        if counts != [{"n": len(nodes)}]:
            raise RuntimeError("Incomplete episode index")
        config = EpisodeSearchConfig(search_methods=[SearchMethod.bm25], reranker=Reranker.rrf)
        # The episode scope reads one full-text list. Its RRF path does not consume
        # either a query vector or a cross-encoder.
        results, scores = await episode_search(
            driver, None, row["question"], [], None, config, limit=LIMIT
        )
        order = [hit.uuid for hit in results]
        if len(set(order)) != len(order) or not len(order) == len(scores) <= LIMIT:
            raise RuntimeError("Invalid result count")
        for hit in results:
            original = source[hit.uuid]
            if hit.content != original.content or hit.valid_at != original.valid_at:
                raise RuntimeError("Retrieved content or timestamp differs from source")
        return {"id": row["id"], "order": order}
    finally:
        await driver.close()


async def run(path, out):
    if version("graphiti-core") != "1.0.1" or version("relate-db") != "1.0.1":
        raise RuntimeError("Install graphiti-core[relate]==1.0.1")
    seen = set()
    with path.open(encoding="utf-8") as src, out.open("x", encoding="utf-8") as dst:
        for line in src:
            row = json.loads(line)
            if row["id"] in seen:
                raise ValueError("Duplicate question ID")
            seen.add(row["id"])
            result = await rank(row)
            print(json.dumps(result, separators=(",", ":")), file=dst, flush=True)
            print(len(seen), len(result["order"]), file=sys.stderr, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.input, args.output))
