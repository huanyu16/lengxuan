"""Locate the first loss of full marked-turn coverage for each reader input."""

import argparse
import csv
import hashlib
import sys
from collections import Counter
from pathlib import Path

import tiktoken

from lengxuan import canonical, load_e5, pack
from lengxuan.retrieval import rank_sessions

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assemble import LIMIT, METHODS, check, select
from project import indices, records, replay
from rebuild import rankings, verify

STAGES = ("candidate_miss", "selection_miss", "delivered", "unknown")


def pool(sessions):
    return {t["id"] for s in sessions for t in s["turns"]}


def assemble(row, at, mem, graph, encoder, encode):
    # records() already restricts the original turns to visible sessions.
    sessions = [s for s in row["sessions"] if s["turns"]]
    parents = {t["id"]: s["id"] for s in sessions for t in s["turns"]}
    expanded = list(dict.fromkeys(parents[key] for key in mem))[:16]
    ranked = rank_sessions(row["question"], sessions, encoder=encoder)[:16]
    candidates = {
        "mem": set(mem),
        "graph": set(graph),
        "memlx": pool(s for s in sessions if s["id"] in expanded),
        "lx": pool(ranked),
    }
    for mode in METHODS:
        if mode == "lx":
            # Expose the intermediate rank list without running E5 a second time.
            body, receipt = pack(row["question"], at, ranked, max_history=LIMIT)
            selected = receipt["selected"]
        else:
            order = graph if mode == "graph" else mem
            body, selected = select(row, at, mode, order, encoder, encode)
        spent = check(body, row, at, selected, encode)
        delivered = {tid for s in selected for tid in s["turn_ids"]}
        if not delivered <= candidates[mode]:
            raise ValueError(f"Turn outside candidate pool for {row['id']}, {mode}")
        digest = hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()
        yield mode, (spent, digest), (candidates[mode], delivered)


def collect(data, public, args):
    mem = rankings(args.mem, len(public))
    graph = rankings(args.graph, len(public))
    if len(mem) != len(public) or len(graph) != len(public):
        raise ValueError("Expected both SDK rankings for every question")
    encoder = load_e5(args.e5)
    encode = tiktoken.get_encoding("o200k_base").encode_ordinary
    receipts, positions = {}, {}
    for row in records(data):
        label = row["id"]
        index = public[label]
        at = replay.timestamp(data[index]["question_date"]).isoformat()
        for mode, receipt, pair in assemble(row, at, mem[label], graph[label], encoder, encode):
            receipts[index, mode] = receipt
            positions[index, mode] = pair
        if (label + 1) % 10 == 0:
            print(f"Rebuilt {label + 1}/{len(public)} questions", file=sys.stderr, flush=True)
    return receipts, positions


def measure(marks, candidates, delivered):
    if not marks:
        return "unknown", (-1, -1, -1)
    counts = len(marks), len(marks & candidates), len(marks & delivered)
    if not marks <= candidates:
        return "candidate_miss", counts
    if not marks <= delivered:
        return "selection_miss", counts
    return "delivered", counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Original cleaned S JSON")
    parser.add_argument("--e5", type=Path, required=True, help="Local E5 model directory")
    parser.add_argument("--mem", type=Path, required=True, help="Output of mem0_rank.py")
    parser.add_argument("--graph", type=Path, required=True, help="Output of graphiti_rank.py")
    parser.add_argument("--out", type=Path, required=True, help="New CSV for marked-turn counts")
    parser.add_argument("--check", action="store_true", help="Compare receipts against results.csv")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output CSV")

    data = replay.read_rows(args.data)
    public = indices(data)
    receipts, positions = collect(data, public, args)
    # Only now consult the reference receipts and the dataset's annotations.
    if args.check:
        verify(receipts)
    totals = {mode: Counter() for mode in METHODS}
    with args.out.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("index", "method", "marked", "candidate_hits", "hits"))
        for index in sorted(public):
            _, marks = replay.marked_turns(data[index])
            for mode in sorted(METHODS):
                stage, counts = measure(marks, *positions[index, mode])
                totals[mode][stage] += 1
                writer.writerow((index, mode, *counts))
    report = csv.writer(sys.stdout, lineterminator="\n")
    report.writerow(("method", *STAGES))
    for mode in METHODS:
        report.writerow((mode, *(totals[mode][stage] for stage in STAGES)))


if __name__ == "__main__":
    main()
