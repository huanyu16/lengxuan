"""Compare two turn selectors on the same four-channel LongMemEval_S ranking."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import tiktoken

from lengxuan import canonical, load_e5, pack
from lengxuan.retrieval import rank_sessions
from lengxuan.selection import select

if __package__:
    from . import replay
else:
    import replay


def choose(question, at, sessions, encoder, encoding):
    """Both methods see only the visible question and history. Rank once."""
    ranked = rank_sessions(question, sessions, encoder=encoder)
    body, receipt = pack(question, at, ranked)
    current = replay.verify_body(body, receipt, ranked, encoding)

    # The receipt gives us the cost ceiling, but we also need the exact baseline
    # positions. Reconstruct just the top-five panel with the original selector.
    panel = [[[t["role"], t["text"]] for t in s["turns"]] for s in ranked[:5]]
    previous, _, _ = select(question, panel, lambda text: len(encoding.encode_ordinary(text)))
    history = []
    baseline = set()
    for i, indices, _ in previous:
        session = ranked[i]
        history.append(
            {
                "time": datetime.fromisoformat(session["at"]).strftime("%Y-%m-%d %H:%M"),
                "turns": [panel[i][j] for j in indices],
            }
        )
        baseline.update(session["turns"][j]["id"] for j in indices)
    before = len(encoding.encode_ordinary(canonical(history)))
    if before != receipt["old_tokens"]:
        raise ValueError("Reconstructed top-five history differs from the cost ceiling")
    ranks = {session["id"]: rank for rank, session in enumerate(ranked, 1)}
    return baseline, current, ranks, before, receipt["spent"]


def positions(marks, ranks, baseline, current):
    """Return only public position numbers and coverage flags."""
    result = []
    for key in marks:
        sid, turn = key.split("t")
        result.append(
            {
                "session": int(sid[1:]),
                "turn": int(turn),
                "rank": ranks.get(sid),
                "top5": key in baseline,
                "lengxuan": key in current,
            }
        )
    return sorted(result, key=lambda p: (p["rank"] or float("inf"), p["session"], p["turn"]))


def selected_turns(marks, baseline, current):
    """Include unmarked turns, which can contain useful evidence too."""

    def indices(sid, selected):
        prefix = sid + "t"
        return sorted(int(k[len(prefix) :]) for k in selected if k.startswith(prefix))

    sources = {k.split("t")[0] for k in marks}
    return {
        sid: {"top5": indices(sid, baseline), "lengxuan": indices(sid, current)}
        for sid in sorted(sources, key=lambda s: int(s[1:]))
    }


def evaluate(rows, encoder, index=None):
    encoding = tiktoken.get_encoding("o200k_base")
    groups = {}
    totals = {"questions": 0, "top5_tokens": 0, "lengxuan_tokens": 0, "shorter": 0, "equal": 0}
    for i in [index] if index is not None else range(len(rows)):
        row = rows[i]
        baseline, current, ranks, before, after = choose(*replay.project(row), encoder, encoding)
        # Reference annotations are opened only after both selections are final.
        abstention = row["question_id"].endswith("_abs")
        labels, marks = ([], None) if abstention else replay.marked_turns(row)
        if index is not None:
            return {
                "index": i,
                "visible_sessions": len(ranks),
                "top5_tokens": before,
                "lengxuan_tokens": after,
                "abstention": abstention,
                "selected_turns": selected_turns(marks, baseline, current) if marks else None,
                "marked_turns": positions(marks, ranks, baseline, current) if marks else None,
            }
        totals["questions"] += 1
        totals["top5_tokens"] += before
        totals["lengxuan_tokens"] += after
        totals["shorter"] += after < before
        totals["equal"] += after == before
        if marks:
            old, new = marks <= baseline, marks <= current
            for label in labels:
                group = groups.setdefault(
                    label, {"scorable": 0, "top5": 0, "lengxuan": 0, "gains": 0, "losses": 0}
                )
                group["scorable"] += 1
                group["top5"] += old
                group["lengxuan"] += new
                group["gains"] += new and not old
                group["losses"] += old and not new
        if (i + 1) % 25 == 0:
            print(f"Processed {i + 1}/{len(rows)}", file=sys.stderr, flush=True)
    return {"groups": groups, "totals": totals}


def check(result):
    expected = json.loads(Path(__file__).with_name("expected.json").read_text(encoding="utf-8"))
    totals = expected["totals"]
    if result["totals"] != {
        "questions": totals["questions"],
        "top5_tokens": totals["old_history_tokens"],
        "lengxuan_tokens": totals["history_tokens"],
        "shorter": 486,
        "equal": 14,
    }:
        raise SystemExit("History costs differ from the reference")
    for key, (baseline, gains, losses) in {
        "answerable": (353, 27, 1),
        "multiple_references": (195, 21, 1),
        "multi_session": (86, 13, 0),
        "spans_a_day": (154, 13, 1),
    }.items():
        reference = expected["groups"][key]
        if result["groups"][key] != {
            "scorable": reference["scorable"],
            "top5": baseline,
            "lengxuan": reference["complete"],
            "gains": gains,
            "losses": losses,
        }:
            raise SystemExit(f"Coverage differs from the reference for {key}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path, help="Local longmemeval_s_cleaned.json")
    parser.add_argument("--e5", required=True, type=Path, help="Local E5 model directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--index", type=int, help="Inspect one zero-based question index")
    mode.add_argument(
        "--check", action="store_true", help="Check paired totals for all 500 questions"
    )
    args = parser.parse_args()
    if args.index is not None and not 0 <= args.index < 500:
        parser.error("--index must be between 0 and 499")
    rows = replay.read_rows(args.data)
    result = evaluate(rows, load_e5(args.e5), args.index)
    print(json.dumps(result, indent=2))
    if args.check:
        check(result)


if __name__ == "__main__":
    main()
