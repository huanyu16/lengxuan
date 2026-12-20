"""Rank a list of already-visible sessions by the original full question."""

import math
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from .e5 import LocalE5

Encoder = Callable[[str, list[str]], Iterable[float]]
_WORD = re.compile("[a-z0-9]+")


def load_e5(path: str | Path) -> LocalE5:
    """Open a local, checksum-verified ONNX model. See benchmarks/retrieval.md."""
    return LocalE5(path)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _bm25(question: str, documents: list[Counter]) -> list[float]:
    """One query, raw document term counts, k1 = 1.5 and b = 0.75."""
    count = len(documents)
    if not count:
        return []
    frequency = Counter(word for doc in documents for word in doc)
    lengths = [sum(doc.values()) for doc in documents]
    average = max(1.0, sum(lengths) / count)
    terms = [
        (word, math.log1p((count - frequency[word] + 0.5) / (frequency[word] + 0.5)))
        for word in dict.fromkeys(_words(question))
        if frequency[word]
    ]
    result = []
    for doc, length in zip(documents, lengths, strict=True):
        norm = 1.5 * (0.25 + 0.75 * length / average)
        result.append(sum(idf * doc[w] * 2.5 / (doc[w] + norm) for w, idf in terms if w in doc))
    return result


def _summary(texts: list[str]) -> str:
    # Preserve the start of every user turn, including in long sessions.
    take = max(1, 100 // max(1, len(texts)))
    return " ".join(" ".join(text.split()[:take]) for text in texts)


def _channels(question: str, sessions: Sequence[dict], encoder: Encoder | None):
    bodies, users, turns, lengths, summaries = [], [], [], [], []
    for session in sessions:
        lines, texts = [], []
        for turn in session["turns"]:
            role, text = turn["role"], turn["text"]
            if role not in ("user", "assistant") or not isinstance(text, str):
                raise ValueError("Expected a user or assistant turn with string text")
            lines.append(f"{role}: {text}")
            if role == "user":
                texts.append(text)
        bodies.append(Counter(_words("\n".join(lines))))
        counts = [Counter(_words(text)) for text in texts]
        all_user_terms = Counter()
        for terms in counts:
            all_user_terms.update(terms)
        users.append(all_user_terms)
        turns.extend(counts)
        lengths.append(len(counts))
        if encoder is not None:
            summaries.append(_summary(texts))

    # Compute IDF over all user turns before grouping by session.
    per_turn = _bm25(question, turns)
    peaks = []
    start = 0
    for length in lengths:
        peaks.append(max(per_turn[start : start + length], default=0.0))
        start += length

    raw = [_bm25(question, bodies), _bm25(question, users), peaks]
    if encoder is not None:
        dense = [float(s) for s in encoder(question, summaries)]
        if len(dense) != len(sessions) or not all(map(math.isfinite, dense)):
            raise ValueError("Encoder must return one finite score per session")
        raw.append(dense)
    return [[round(score * 1_000_000) for score in channel] for channel in raw]


def _fusion(channels: list[list[int]]) -> list[int]:
    """Use reciprocal ranks with one-based positions and input-order ties."""
    scores = [[] for _ in channels[0]]
    for channel in channels:
        order = sorted(range(len(channel)), key=lambda i: -channel[i])
        for rank, index in enumerate(order, 1):
            scores[index].append(1 / (10 + rank))
    return sorted(range(len(scores)), key=lambda i: -math.fsum(scores[i]))


def rank_sessions(
    question: str, sessions: Sequence[dict], *, encoder: Encoder | None = None
) -> list[dict]:
    """Return original session objects ordered by fused relevance, without mutation.

    The caller must first remove every unavailable session and turn. This low-level
    function has no cutoff argument. It uses three lexical channels by default.
    Pass load_e5(path) to reproduce the four-channel experimental configuration.
    A custom encoder receives the question and user summaries in input order.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("A nonempty question is required")
    if not sessions:
        return []
    order = _fusion(_channels(question, sessions, encoder))
    return [sessions[index] for index in order]
