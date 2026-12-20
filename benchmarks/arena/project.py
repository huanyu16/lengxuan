"""Build a shuffled, timestamp-filtered public input file without reference fields."""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay


def indices(rows):
    selected = [
        i
        for i, row in enumerate(rows)
        if row["question_type"] == "multi-session" and not row["question_id"].endswith("_abs")
    ]
    if len(selected) != 121:
        raise ValueError("Unexpected benchmark split")
    random.Random(423091).shuffle(selected)
    return selected


def records(rows):
    for label, i in enumerate(indices(rows)):
        question, _, sessions = replay.project(rows[i])
        yield dict(id=label, question=question, sessions=sessions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8") as output:
        for record in records(replay.read_rows(args.data)):
            print(json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=output)
