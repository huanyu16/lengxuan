"""Recount the paired reader study from numeric receipts and two votes per response."""

import argparse
import csv
import random
import re
from functools import lru_cache
from pathlib import Path
from statistics import mean

METHODS = ("graph", "mem", "lx", "memlx")
PAIRS = (("lx", "mem"), ("lx", "graph"), ("memlx", "mem"), ("memlx", "lx"))
VOTES = ("correct_1", "grounded_1", "correct_2", "grounded_2")


def agreed(x, y):
    return x if x == y else -1


def resolve(row):
    """-2 invalid, -1 unresolved, 0 no, 1 yes. Only a 1 counts as a pass."""
    c = agreed(row["correct_1"], row["correct_2"])
    g = agreed(row["grounded_1"], row["grounded_2"])
    if not row["quotes"] or row["located"] != row["quotes"]:
        g = 0
    if row["refused"]:
        c = g = 0
    if not row["valid"]:
        c = g = -2
    return dict(correct=c, grounded=g, strict=0 if 0 in (c, g) else min(c, g))


def override_votes(path):
    replacements = {}
    fields = {
        "index",
        "method",
        "body_sha256",
        "packet_sha256",
        "valid",
        "refused",
        "quotes",
        "located",
        *VOTES,
    }
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            key = r["index"], r["method"]
            if key in replacements or set(r) != fields:
                raise ValueError("Invalid vote file")
            replacements[key] = r
    return replacements


def read(path, votes_path=None):
    replacements = override_votes(votes_path) if votes_path else None
    questions, ballots, prompts = {}, {}, {}
    with path.open(encoding="utf-8", newline="") as f:
        for data in csv.DictReader(f):
            if replacements is not None:
                other = replacements.pop((data["index"], data["method"]))
                if data["body_sha256"] != other["body_sha256"]:
                    raise ValueError("New votes require identical reader inputs")
                data.update(other)
            method = data.pop("method")
            body = data.pop("body_sha256")
            packet = data.pop("packet_sha256")
            r = {k: int(v) for k, v in data.items()}
            i = r["index"]
            q = questions.setdefault(i, {})
            if method not in METHODS or method in q or not 0 <= i < 500:
                raise ValueError("Unexpected or duplicate question/method")
            if not all(re.fullmatch("[0-9a-f]{64}", s) for s in (body, packet)):
                raise ValueError("Bad receipt")
            if not (
                1 <= r["history_tokens"] <= 4096
                and r["prompt_tokens"] > r["history_tokens"]
                and 0 <= r["located"] <= r["quotes"]
                and r["turns"] >= r["sessions"] >= 0
                and r["required"] > 0
                and (
                    r["hits"] == r["marked"] == -1
                    or (r["marked"] > 0 and 0 <= r["hits"] <= min(r["marked"], r["turns"]))
                )
            ):
                raise ValueError("Invalid lengths, hits or quote counts")
            if not all(r[k] in (0, 1) for k in ("day", "valid", "refused")) or not all(
                r[k] in (-1, 0, 1) for k in VOTES
            ):
                raise ValueError("Invalid ballot")
            votes = tuple(r[k] for k in VOTES)
            if ballots.setdefault(packet, (i, votes)) != (i, votes):
                raise ValueError("Inconsistent grades for the same packet")
            if prompts.setdefault(body, (i, packet)) != (i, packet):
                raise ValueError("Inconsistent responses for the same input")
            r.update(resolve(r))
            r["complete"] = int(r["hits"] == r["marked"]) if r["marked"] > 0 else -1
            q[method] = r
    if replacements:
        raise ValueError("Unexpected extra votes")
    if len(questions) != 121 or any(set(q) != set(METHODS) for q in questions.values()):
        raise ValueError("Expected all four arms for 121 questions")
    for q in questions.values():
        if len({(r["day"], r["required"], r["marked"]) for r in q.values()}) != 1:
            raise ValueError("Inconsistent reference metadata")
    print(
        f"{len(questions)} questions, {len(prompts)} distinct prompts, {len(ballots)} ballot items"
    )
    return questions


@lru_cache(None)
def interval(n, wins, losses):
    # Each observation is a whole question's paired binary difference.
    rng = random.Random(20261221)
    changes = [1] * wins + [-1] * losses + [0] * (n - wins - losses)
    sample = sorted(sum(rng.choices(changes, k=n)) for _ in range(20000))
    return tuple(round(100 * sample[k] / n, 1) for k in (499, 19499))


def pairs(questions, field):
    for a, b in PAIRS:
        values = [
            (q[a][field] == 1, q[b][field] == 1)
            for q in questions.values()
            if field != "complete" or q[a]["marked"] > 0
        ]
        n = len(values)
        wins = values.count((True, False))
        losses = values.count((False, True))
        lo, hi = interval(n, wins, losses)
        print(
            f"{field} {a} vs {b}   +{wins} -{losses}   "
            f"{100 * (wins - losses) / n:+.1f} pp   95% [{lo:+.1f}, {hi:+.1f}]"
        )


def report(questions):
    print(
        "method  correct  grounded  strict  uncertain  invalid  refused  complete  mean_hist  max_hist  mean_prompt"
    )
    for m in METHODS:
        rows = [q[m] for q in questions.values()]
        print(
            m,
            *(
                sum(r[k] == v for r in rows)
                for k, v in (
                    ("correct", 1),
                    ("grounded", 1),
                    ("strict", 1),
                    ("strict", -1),
                    ("strict", -2),
                    ("refused", 1),
                    ("complete", 1),
                )
            ),
            round(mean(r["history_tokens"] for r in rows), 1),
            max(r["history_tokens"] for r in rows),
            round(mean(r["prompt_tokens"] for r in rows), 1),
        )
    print("strict by group   n", *METHODS)
    for field in ("day", "required", "marked"):
        for value in sorted(
            {
                q["lx"][field] if field != "marked" else int(q["lx"][field] > 0)
                for q in questions.values()
            }
        ):
            subset = [
                q
                for q in questions.values()
                if (q["lx"][field] if field != "marked" else int(q["lx"][field] > 0)) == value
            ]
            print(
                f"{field}={value}",
                len(subset),
                *(sum(q[m]["strict"] == 1 for q in subset) for m in METHODS),
            )
    for field in ("strict", "complete"):
        pairs(questions, field)
    print(
        "method  strict with complete markers  strict with missed markers  strict without annotations"
    )
    for m in METHODS:
        rows = [q[m] for q in questions.values()]
        ratios = []
        for status in (1, 0, -1):
            group = [r for r in rows if r["complete"] == status]
            ratios.append(f"{sum(r['strict'] == 1 for r in group)}/{len(group)}")
        print(m, *ratios)


def stages(questions, path):
    counts = {m: [0, 0, 0, 0] for m in METHODS}
    available = {m: set() for m in METHODS}
    pending = {(i, m) for i in questions for m in METHODS}
    with path.open(encoding="utf-8", newline="") as stream:
        for r in csv.DictReader(stream):
            i, m = int(r["index"]), r["method"]
            pending.remove((i, m))
            q = questions[i][m]
            n, k, h = map(int, (r["marked"], r["candidate_hits"], r["hits"]))
            if (n, h) != (q["marked"], q["hits"]) or not h <= k <= n:
                raise ValueError("Conflicting coverage receipts")
            stage = 3 if n < 0 else 0 if k < n else 1 if h < n else 2
            counts[m][stage] += 1
            if stage in (1, 2):
                available[m].add(i)
    if pending:
        raise ValueError("Missing stage receipts")
    print("method  missing_from_candidates  missing_after_selection  delivered  unknown")
    for m in METHODS:
        print(m, *counts[m])
    print("method  mean_sessions  mean_turns")
    for m in METHODS:
        print(
            m,
            *(
                round(mean(q[m][field] for q in questions.values()), 1)
                for field in ("sessions", "turns")
            ),
        )
    joint = available["lx"] & available["mem"]
    print("Both candidate sets complete", len(joint))
    for m in ("lx", "mem"):
        print(
            m,
            "delivered and strict counts",
            *(sum(questions[i][m][field] == 1 for i in joint) for field in ("complete", "strict")),
        )
    for m in ("lx", "memlx"):
        gains = {
            i for i, q in questions.items() if q[m]["complete"] == 1 and q["mem"]["complete"] == 0
        }
        present = gains & available["mem"]
        recovered = {
            i
            for i in present
            if questions[i][m]["strict"] == 1 and questions[i]["mem"]["strict"] != 1
        }
        print(
            m,
            "vs mem, coverage gains / already in hits / also gained strict",
            len(gains),
            len(present),
            len(recovered),
        )
    large = [q for q in questions.values() if q["lx"]["required"] >= 3]
    print(
        "At least three references",
        len(large),
        *METHODS,
        *(sum(q[m]["strict"] == 1 for q in large) for m in METHODS),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--votes", type=Path, help="Alternative votes from prompts.py collect")
    args = parser.parse_args()
    base = Path(__file__).resolve().parent
    study = read(base / "results.csv", args.votes)
    report(study)
    stages(study, base / "stages.csv")
