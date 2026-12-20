"""Rebuild and verify the four reader inputs from the original data and SDK rankings."""

import argparse
import csv
import hashlib
import json
import sys
from itertools import islice
from pathlib import Path

import tiktoken

from lengxuan import canonical, load_e5

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assemble import METHODS, check, select
from project import indices, records, replay


def rankings(path, count):
    ranked = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            item = json.loads(line)
            label = item["id"]
            if type(label) is not int or not 0 <= label < count or label in ranked:
                raise ValueError(f"Invalid or repeated question ID in {path}")
            if not isinstance(item["order"], list):
                raise ValueError(f"Expected a list of turn IDs in {path}")
            ranked[label] = item["order"]
    return ranked


def rebuild(args):
    data = replay.read_rows(args.data)
    public = indices(data)
    mem = rankings(args.mem, len(public))
    graph = rankings(args.graph, len(public))
    if not set(range(args.limit)) <= mem.keys() & graph.keys():
        raise ValueError("Missing SDK ranking for one or more requested questions")
    encoder = load_e5(args.e5)
    encode = tiktoken.get_encoding("o200k_base").encode_ordinary
    receipts = {}
    if args.bodies:
        args.bodies.mkdir()
    for row in islice(records(data), args.limit):
        label = row["id"]
        index = public[label]
        at = replay.timestamp(data[index]["question_date"]).isoformat()
        orders = {"mem": mem[label], "memlx": mem[label], "graph": graph[label], "lx": []}
        for mode in METHODS:
            body, selected = select(row, at, mode, orders[mode], encoder, encode)
            spent = check(body, row, at, selected, encode)
            payload = canonical(body).encode("utf-8")
            receipts[index, mode] = spent, hashlib.sha256(payload).hexdigest()
            if args.bodies:
                with (args.bodies / f"{index:03d}-{mode}.json").open("xb") as out:
                    out.write(payload)
        if (label + 1) % 10 == 0:
            print(f"Rebuilt {label + 1}/{args.limit} questions", file=sys.stderr, flush=True)
    return receipts


def verify(receipts):
    expected = {}
    with Path(__file__).with_name("results.csv").open(encoding="utf-8", newline="") as stream:
        for item in csv.DictReader(stream):
            key = int(item["index"]), item["method"]
            if key in expected:
                raise ValueError(f"Repeated key in results.csv: {key}")
            expected[key] = int(item["history_tokens"]), item["body_sha256"]
    differences = [k for k, v in receipts.items() if expected.get(k) != v]
    if differences:
        raise SystemExit(f"{len(differences)} mismatched receipts. First five: {differences[:5]}")
    print(f"Matched {len(receipts)} reader inputs against results.csv", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original cleaned S JSON")
    parser.add_argument("--e5", type=Path, required=True, help="Local E5 model directory")
    parser.add_argument("--mem", type=Path, required=True, help="Output of mem0_rank.py")
    parser.add_argument("--graph", type=Path, required=True, help="Output of graphiti_rank.py")
    parser.add_argument(
        "--out", type=Path, required=True, help="New CSV for token counts and hashes"
    )
    parser.add_argument("--bodies", type=Path, help="New directory for local reader JSON files")
    parser.add_argument(
        "--limit", type=int, default=121, help="First N questions in shuffled order"
    )
    parser.add_argument("--check", action="store_true", help="Compare receipts against results.csv")
    args = parser.parse_args()
    if not 1 <= args.limit <= 121:
        parser.error("--limit must be between 1 and 121")
    if args.out.exists():
        parser.error("Choose a new output CSV")
    receipts = rebuild(args)
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("index", "method", "history_tokens", "body_sha256"))
        for key, values in sorted(receipts.items()):
            writer.writerow((*key, *values))
    if args.check:
        verify(receipts)


if __name__ == "__main__":
    main()
