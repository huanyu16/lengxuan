"""Shared, time-aware rendering of original turns. No scoring annotations."""

from datetime import datetime, timezone

from lengxuan import canonical, pack, retrieve_and_pack

LIMIT = 4096
METHODS = ("mem", "graph", "lx", "memlx")


def stamp(at):
    return datetime.fromisoformat(at.replace("Z", "+00:00")).astimezone(timezone.utc)


def select(row, at, mode, order, encoder, encode):
    q = row["question"]
    sessions = row["sessions"]
    index = {s["id"]: s for s in sessions}
    positions = {turn["id"]: (s["id"], k) for s in sessions for k, turn in enumerate(s["turns"])}
    if len(positions) != sum(len(s["turns"]) for s in sessions):
        raise ValueError("Duplicate turn")
    if any(
        stamp(s["at"]) >= stamp(at) or any(stamp(t["at"]) >= stamp(at) for t in s["turns"])
        for s in sessions
    ):
        raise ValueError("Non-historical input")
    if (
        mode not in METHODS
        or not set(order) <= positions.keys()
        or len(set(order)) != len(order)
        or len(order) > 128
    ):
        raise ValueError("Invalid search result")
    if mode == "lx":
        body, receipt = retrieve_and_pack(q, at, sessions, encoder=encoder, max_history=LIMIT)
        return body, receipt["selected"]
    if mode == "memlx":
        ids = list(dict.fromkeys(positions[key][0] for key in order))[:16]
        body, receipt = pack(q, at, [index[k] for k in ids], max_history=LIMIT)
        return body, receipt["selected"]
    admitted = {}
    rendered = {}
    for key in order:
        sid, k = positions[key]
        session = index[sid]
        take = sorted(admitted.get(sid, []) + [k])
        turns = [session["turns"][p] for p in take]
        piece = dict(
            time=stamp(session["at"]).strftime("%Y-%m-%d %H:%M"),
            turns=[[t["role"], t["text"]] for t in turns],
        )
        proposal = {**rendered, sid: piece}
        if len(encode(canonical(list(proposal.values())))) <= LIMIT:
            admitted[sid] = take
            rendered = proposal
    selected = [
        dict(session_id=sid, turn_ids=[index[sid]["turns"][p]["id"] for p in take])
        for sid, take in admitted.items()
    ]
    return dict(
        question=q, time=stamp(at).strftime("%Y-%m-%d %H:%M"), context=list(rendered.values())
    ), selected


def check(body, row, at, selected, encode):
    sessions = {s["id"]: s for s in row["sessions"]}
    turns = {t["id"]: (s["id"], j, t) for s in row["sessions"] for j, t in enumerate(s["turns"])}
    rebuilt = []
    ids = []
    for s in selected:
        sid = s["session_id"]
        orig = sessions[sid]
        ids.append(sid)
        indices = []
        pairs = []
        for key in s["turn_ids"]:
            parent, k, t = turns[key]
            if parent != sid or stamp(t["at"]) >= stamp(at):
                raise ValueError("Invalid original source")
            indices.append(k)
            pairs.append([t["role"], t["text"]])
        if not indices or indices != sorted(set(indices)):
            raise ValueError("Wrong order")
        rebuilt.append(dict(time=stamp(orig["at"]).strftime("%Y-%m-%d %H:%M"), turns=pairs))
    expected = dict(
        question=row["question"], time=stamp(at).strftime("%Y-%m-%d %H:%M"), context=rebuilt
    )
    tokens = len(encode(canonical(rebuilt)))
    if len(set(ids)) != len(ids) or body != expected or tokens > LIMIT:
        raise ValueError("Mismatched projection or over budget")
    return tokens
