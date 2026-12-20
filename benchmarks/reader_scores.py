"""Recount two historical votes per public answer. This script never runs a model."""

import csv
from pathlib import Path
from statistics import mean

ARMS = ("bm25", "old", "wide", "limited")


def verdict(row):
    correct = row["correct_1"] == row["correct_2"] == 1
    grounded = row["grounded_1"] == row["grounded_2"] == 1
    located = 0 < row["quotes"] == row["located"]
    correct = bool(row["valid"] and not row["refused"] and correct)
    strict = correct and grounded and located
    return correct, strict


def summarize():
    results = {name: {} for name in ARMS}
    days = {}
    with Path(__file__).with_name("reader_votes.csv").open(encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row.pop("arm")
            values = {key: int(value) for key, value in row.items()}
            i = values["index"]
            if i in results[arm] or days.setdefault(i, values["day"]) != values["day"]:
                raise ValueError("Inconsistent question or group")
            results[arm][i] = (*verdict(values), values["prompt_tokens"])
    if any(set(items) != set(days) for items in results.values()) or len(days) != 121:
        raise ValueError("Expected one result per arm for each of 121 questions")

    print("arm        correct  strict  strict/day  mean prompt tokens")
    for name, rows in results.items():
        correct = sum(r[0] for r in rows.values())
        strict = sum(r[1] for r in rows.values())
        across = sum(r[1] for i, r in rows.items() if days[i])
        tokens = mean(r[2] for r in rows.values())
        print(f"{name:10} {correct:7} {strict:7} {across:7}/{sum(days.values())} {tokens:18.1f}")
    old, new = results["old"], results["limited"]
    gains = sum(new[i][1] and not old[i][1] for i in days)
    losses = sum(old[i][1] and not new[i][1] for i in days)
    print(f"Limited vs old, strict gains {gains}, losses {losses}")
    if (gains, losses) != (15, 2) or any(new[i][2] >= old[i][2] for i in days):
        raise ValueError("Historical paired outcomes changed")


if __name__ == "__main__":
    summarize()
