"""Validate the time boundary before ranking. Meter the exact serialized history."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import tiktoken

from .retrieval import rank_sessions
from .selection import select

_ID = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_STAMP = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:(?:0[0-9]|1[0-3]):[0-5][0-9]|14:00))"
)
_WIDTH = 16


def canonical(value: Any) -> str:
    """Serialize using the exact layout used to charge for the history."""
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def _moment(value: str) -> datetime:
    if not isinstance(value, str) or not _STAMP.fullmatch(value) or value.endswith("-00:00"):
        raise ValueError("Use an ISO 8601 timestamp with seconds and an explicit timezone")
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)
    except (ValueError, OverflowError):
        raise ValueError("Invalid date or offset") from None


def _fields(obj, fields):
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ValueError("Expected exactly these fields: " + ", ".join(fields))


def _text(value):
    # Empty turns occur in the benchmark. Preserve their original positions.
    if not isinstance(value, str) or "\x00" in value:
        raise ValueError("Expected text without null bytes")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise ValueError("Text must be valid UTF-8") from None


def _register(value, seen):
    if not isinstance(value, str) or not _ID.fullmatch(value) or value in seen:
        raise ValueError("Invalid or duplicate source ID")
    seen.add(value)


def _visible(sessions, cutoff, *, ranked):
    if not isinstance(sessions, list):
        raise ValueError("sessions must be an array")
    kept = []
    session_ids, turn_ids = set(), set()
    for session in sessions:
        _fields(session, ("id", "at", "turns"))
        start = _moment(session["at"])
        if start >= cutoff:
            continue
        if not isinstance(session["turns"], list):
            raise ValueError("turns must be an array")
        turns = []
        for turn in session["turns"]:
            _fields(turn, ("id", "at", "role", "text"))
            when = _moment(turn["at"])
            if when >= cutoff:
                continue
            if when < start:
                raise ValueError("A turn predates its session")
            _register(turn["id"], turn_ids)
            if turn["role"] not in ("user", "assistant"):
                raise ValueError("Expected a user or assistant role")
            _text(turn["text"])
            turns.append((when, turn))
        if not turns:
            continue
        _register(session["id"], session_ids)
        turns.sort(key=lambda item: item[0])
        kept.append({**session, "turns": [turn for _, turn in turns]})
        if ranked and len(kept) == _WIDTH:
            break
    return kept


def _run(question, at, sessions, max_history, *, ranked, encoder):
    _text(question)
    if not question.strip():
        raise ValueError("A question is required")
    if max_history is not None and (type(max_history) is not int or max_history < 1):
        raise ValueError("max_history must be a positive integer")
    cutoff = _moment(at)
    visible = _visible(sessions, cutoff, ranked=ranked)
    if not ranked:
        visible = rank_sessions(question, visible, encoder=encoder)[:_WIDTH]
    dates = [_moment(s["at"]).strftime("%Y-%m-%d %H:%M") for s in visible]
    panel = [[[t["role"], t["text"]] for t in s["turns"]] for s in visible]
    encoding = tiktoken.get_encoding("o200k_base")

    @lru_cache(maxsize=32000)
    def count(text):
        return len(encoding.encode_ordinary(text))

    def render(packet):
        return [
            {"time": dates[i], "turns": [panel[i][k] for k in indices]} for i, indices, _ in packet
        ]

    try:
        previous, wide, order = select(question, panel, count)
        old_tokens = count(canonical(render(previous)))
        limit = old_tokens if max_history is None else min(old_tokens, max_history)
        packet = wide
        history = render(packet)
        wide_tokens = spent = count(canonical(history))
        keep = len(order)
        # Undo whole turns in reverse admission order. Recount punctuation,
        # boundaries and dates after each removal, including any empty sessions.
        while spent > limit:
            if not keep:
                raise RuntimeError("Budget does not cover an empty JSON array")
            keep -= 1
            indices = [[] for _ in panel]
            for i, k in order[:keep]:
                indices[i].append(k)
            packet = [(i, sorted(ks), 0) for i, ks in enumerate(indices) if ks]
            history = render(packet)
            spent = count(canonical(history))
        selected = [
            {
                "session_id": visible[i]["id"],
                "turn_ids": [visible[i]["turns"][k]["id"] for k in ks],
            }
            for i, ks, _ in packet
        ]
        body = {
            "question": question,
            "time": cutoff.strftime("%Y-%m-%d %H:%M"),
            "context": history,
        }
        receipt = dict(
            old_tokens=old_tokens,
            wide_tokens=wide_tokens,
            limit=limit,
            spent=spent,
            sessions=len(history),
            turns=keep,
            removed=len(order) - keep,
            selected=selected,
        )
        return body, receipt
    finally:
        count.cache_clear()


def pack(question: str, at: str, sessions: list[dict], *, max_history: int | None = None):
    """Pack sessions ranked by the caller using only information available before at."""
    return _run(question, at, sessions, max_history, ranked=True, encoder=None)


def retrieve_and_pack(
    question: str, at: str, sessions: list[dict], *, encoder=None, max_history: int | None = None
):
    """Filter by time, rank all surviving sessions, then pack the top sixteen.

    Pass the result of load_e5() for the four-channel benchmark configuration.
    Without an encoder this uses only the three lexical channels.
    """
    return _run(question, at, sessions, max_history, ranked=False, encoder=encoder)
