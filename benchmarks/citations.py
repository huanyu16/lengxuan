"""Check that archived quote fingerprints map to newly delivered evidence."""
import argparse
import csv
import hashlib
from pathlib import Path

import tiktoken

from lengxuan import load_e5

if __package__:
    from . import compare, reader_scores, replay
else:
    import compare
    import reader_scores
    import replay

HERE = Path(__file__).resolve().parent


def strict_gains():
    outcomes = {"old": {}, "limited": {}}
    with (HERE / "reader_votes.csv").open(encoding="ascii", newline="") as stream:
        for row in csv.DictReader(stream):
            arm = row.pop("arm")
            if arm in outcomes:
                values = {k: int(v) for k, v in row.items()}
                outcomes[arm][values["index"]] = reader_scores.verdict(values)[1]
    old, new = outcomes["old"], outcomes["limited"]
    gains = [i for i in new if new[i] and not old[i]]
    if len(gains) != 15:
        raise ValueError("Expected 15 paired gains on the public reader evaluation")
    return sorted(gains)


def check(rows, encoder):
    with (HERE / "citations.csv").open(encoding="ascii", newline="") as stream:
        links = {int(link["index"]): link for link in csv.DictReader(stream)}
    encoding = tiktoken.get_encoding("o200k_base")
    verified = set()
    for i in strict_gains():
        question, at, sessions = replay.project(rows[i])
        old, new, ranks, _, _ = compare.choose(question, at, sessions, encoder, encoding)
        _, marks = replay.marked_turns(rows[i])
        if not marks or marks <= old or not marks <= new:
            continue
        link = links[i]
        turn = link["turn_id"]
        source = turn.split("t")[0]
        rank = ranks[source]
        if turn not in marks - old or rank <= 5 or rank != int(link["rank"]):
            raise ValueError(f"Invalid newly delivered evidence on question {i}")
        content = {t["id"]: t["text"] for s in sessions for t in s["turns"] if t["id"] in new}
        text = content[turn]
        start, end = int(link["start"]), int(link["end"])
        if not 0 <= start < end <= len(text):
            raise ValueError(f"Invalid quote offsets on question {i}")
        quote = text[start:end]
        if hashlib.sha256(quote.encode("utf-8")).hexdigest() != link["sha256"]:
            raise ValueError(f"Quote fingerprint changed on question {i}")
        if sum(quote in t for t in content.values()) != 1:
            raise ValueError(f"Ambiguous quotation on question {i}")
        verified.add(i)
        print(f'Question {i}, rank {rank}, {turn}, quote {link["quote_number"]} matched')
    if len(verified) != 8 or verified != links.keys():
        raise ValueError("The paired coverage gains differ from the archived citations")
    print("8 of 15 strict gains also gained complete coverage. All 8 quote spans matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Cleaned LongMemEval_S JSON")
    parser.add_argument("--e5", required=True, type=Path, help="Local E5 model directory")
    args = parser.parse_args()
    check(replay.read_rows(args.data), load_e5(args.e5))
