"""Measure marked-turn coverage and serialized history costs on LongMemEval_S."""

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import tiktoken

from lengxuan import canonical, load_e5, retrieve_and_pack

DATA_SHA256 = "d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442"


def read_rows(path):
    with path.open("rb") as data:
        digest = hashlib.sha256()
        for block in iter(lambda: data.read(1 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != DATA_SHA256:
            raise ValueError(
                "Dataset mismatch. Use the cleaned S snapshot in benchmarks/README.md."
            )
        data.seek(0)
        return json.load(data)


def timestamp(value):
    # The benchmark supplies wall times and a weekday but no time zone.
    wall = re.sub(r"\s*\([^)]*\)\s*", " ", value.strip())
    return datetime.strptime(wall, "%Y/%m/%d %H:%M").replace(tzinfo=timezone.utc)


def project(row):
    """Preserve input order, exposing only visible text and opaque position IDs."""
    cutoff = timestamp(row["question_date"])
    sessions = []
    for i, (date, turns) in enumerate(
        zip(row["haystack_dates"], row["haystack_sessions"], strict=True)
    ):
        at = timestamp(date)
        if at >= cutoff:
            continue
        sessions.append(
            {
                "id": f"s{i}",
                "at": at.isoformat(),
                "turns": [
                    {
                        "id": f"s{i}t{k}",
                        "at": at.isoformat(),
                        "role": t["role"],
                        "text": t["content"],
                    }
                    for k, t in enumerate(turns)
                ],
            }
        )
    return row["question"], cutoff.isoformat(), sessions


def verify_body(body, receipt, sessions, encoding):
    """Reconstruct every delivered turn from the receipt and reprice the exact JSON."""
    available = {s["id"]: s for s in sessions}
    history, delivered = [], set()
    for entry in receipt["selected"]:
        sid = entry["session_id"]
        session = available.pop(sid)
        turns = {t["id"]: [t["role"], t["text"]] for t in session["turns"]}
        ids = entry["turn_ids"]
        if not ids or [key for key in turns if key in ids] != ids:
            raise ValueError("Missing, duplicate or out-of-order turn in receipt")
        history.append(
            {
                "time": datetime.fromisoformat(session["at"]).strftime("%Y-%m-%d %H:%M"),
                "turns": [turns[key] for key in ids],
            }
        )
        delivered.update(ids)
    if history != body["context"]:
        raise ValueError("Selected text does not match the source")
    spent = len(encoding.encode_ordinary(canonical(history)))
    if spent != receipt["spent"] or spent > receipt["old_tokens"]:
        raise ValueError("History budget mismatch")
    return delivered


def marked_turns(row):
    """Consult annotations only after the selected positions have been fixed."""
    sources = set(row["answer_session_ids"])
    marks, visible_dates = set(), []
    for source in sources:
        if row["haystack_session_ids"].count(source) != 1:
            raise ValueError("Missing or ambiguous reference session")
        i = row["haystack_session_ids"].index(source)
        date = timestamp(row["haystack_dates"][i])
        if date < timestamp(row["question_date"]):
            visible_dates.append(date)
        marked = {
            f"s{i}t{k}"
            for k, t in enumerate(row["haystack_sessions"][i])
            if t.get("has_answer") is True
        }
        if not marked:
            marks = None
        elif marks is not None:
            marks.update(marked)
    groups = ["answerable"]
    if len(sources) > 1:
        groups.append("multiple_references")
        if visible_dates and (max(visible_dates) - min(visible_dates)).days >= 1:
            groups.append("spans_a_day")
    if row["question_type"] == "multi-session":
        groups.append("multi_session")
    return groups, marks


def evaluate(rows, pack):
    encoding = tiktoken.get_encoding("o200k_base")
    digest = hashlib.sha256()
    groups = {}
    totals = dict(
        questions=len(rows),
        abstentions=0,
        visible_sessions=0,
        removed_turns=0,
        old_history_tokens=0,
        history_tokens=0,
    )
    for n, row in enumerate(rows, 1):
        question, at, sessions = project(row)
        body, receipt = pack(question, at, sessions)
        delivered = verify_body(body, receipt, sessions, encoding)
        record = [receipt[k] for k in ("selected", "old_tokens", "wide_tokens", "spent")]
        digest.update((canonical(record) + "\n").encode())
        totals["visible_sessions"] += len(sessions)
        totals["old_history_tokens"] += receipt["old_tokens"]
        totals["history_tokens"] += receipt["spent"]
        totals["removed_turns"] += receipt["removed"]
        if row["question_id"].endswith("_abs"):
            totals["abstentions"] += 1
        else:
            labels, marks = marked_turns(row)
            for label in labels:
                group = groups.setdefault(
                    label,
                    dict(questions=0, scorable=0, complete=0, marked_turns=0, delivered_marks=0),
                )
                group["questions"] += 1
                if marks:
                    group["scorable"] += 1
                    group["complete"] += int(marks <= delivered)
                    group["marked_turns"] += len(marks)
                    group["delivered_marks"] += len(marks & delivered)
        if n % 25 == 0:
            print(f"Processed {n}/{len(rows)}", file=sys.stderr, flush=True)
    return {"totals": totals, "groups": groups, "receipt_sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Local longmemeval_s_cleaned.json")
    parser.add_argument("--e5", required=True, type=Path, help="Local E5 model directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, help="Run only the first N questions")
    mode.add_argument("--check", action="store_true", help="Require an exact reference match")
    args = parser.parse_args()
    if args.limit is not None and not 1 <= args.limit <= 500:
        parser.error("--limit must be between 1 and 500")
    rows = read_rows(args.data)[: args.limit]
    encoder = load_e5(args.e5)

    def run(question, at, sessions):
        return retrieve_and_pack(question, at, sessions, encoder=encoder)

    result = evaluate(rows, run)
    print(json.dumps(result, sort_keys=True, indent=2))
    if args.check:
        expected = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))
        if result != expected:
            raise SystemExit(
                "Output differs from the reference. Compare metrics and receipt digest."
            )


if __name__ == "__main__":
    main()
