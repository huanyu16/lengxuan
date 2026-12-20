"""Select whole turns from ranked sessions under a shared token budget."""

import math
import re
from collections import Counter
from collections.abc import Callable
from functools import lru_cache

_CAP = 4096
_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    """a an the i me my mine our we you your it its this that these those they them he his she her
    and or of on at in by with is are was were do does did have has had be to as if so how when where
    what which who why from would could can will should many much some then than all also there for""".split()
)


def _words(text, stem):
    for word in _WORD.findall(text.lower()):
        if word in _STOP:
            continue
        if stem and len(word) > 4:
            if word.endswith("ies"):
                word = word[:-3] + "y"
            elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
                word = word[:-1]
        yield word


def _scores(question, panel, *, wide):
    """BM25 over turns. The wider search normalizes length separately for each role."""
    terms = set(_words(question, wide))
    freq, length, group = {}, {}, {}
    groups = {}
    for i, doc in enumerate(panel):
        for k, (role, text) in enumerate(doc):
            words = list(_words(text, wide))
            freq[i, k] = Counter(w for w in words if w in terms)
            length[i, k] = len(words)
            group[i, k] = role if wide else "all"
            groups.setdefault(group[i, k], []).append(len(words))

    mean = {g: max(1.0, sum(sizes) / len(sizes)) for g, sizes in groups.items()}
    df = Counter(w for counts in freq.values() for w in counts)
    idf = {w: math.log1p((len(freq) - n + 0.5) / (n + 0.5)) for w, n in df.items()}
    scores = {}
    for key, counts in freq.items():
        shift = 1.5 * (0.25 + 0.75 * length[key] / mean[group[key]])
        scores[key] = sum(idf[w] * counts[w] * 2.5 / (counts[w] + shift) for w in sorted(counts))
    return scores, freq, idf


class _Budget:
    """Retokenize each changed session in display order, including its separators."""

    def __init__(self, panel, count):
        self.bodies = [[role + ": " + text for role, text in doc] for doc in panel]
        self.count = count
        self.picked = [[] for _ in panel]
        self.costs = [0] * len(panel)
        self.order = []

    def add(self, key):
        i, k = key
        indices = sorted(self.picked[i] + [k])
        charge = self.count("\n".join(self.bodies[i][j] for j in indices))
        if sum(self.costs) - self.costs[i] + charge > _CAP:
            return False
        self.picked[i] = indices
        self.costs[i] = charge
        self.order.append(key)
        return True

    def result(self):
        return [[i, ks, self.costs[i]] for i, ks in enumerate(self.picked) if ks]


def _baseline(question, panel, count):
    """Select user turns round-robin, then spend the balance on ranked replies."""
    budget = _Budget(panel, count)
    scores, _, _ = _scores(question, panel, wide=False)

    def reply_priority(key):
        i, k = key
        value = scores[key] + 0.3 * scores.get((i, k - 1), 0) + 1 / (i + 1) ** 0.5
        size = count(budget.bodies[i][k])
        return -value / (1 + size / 320) ** 0.25, i, k

    replies = []
    for i, k in sorted(scores, key=lambda key: (key[1], key[0])):
        if panel[i][k][0] == "user":
            budget.add((i, k))
        else:
            replies.append((i, k))
    for key in sorted(replies, key=reply_priority):
        budget.add(key)
    return budget.result()


def _wide(question, panel, count):
    budget = _Budget(panel, count)
    scores, freq, idf = _scores(question, panel, wide=True)
    if not scores:
        return [], []

    # Mix global and session-local relevance so a strong session cannot
    # completely drown out the best matching turn of another session.
    peak = max(1.0, max(scores.values()))
    relevance = {}
    for i, doc in enumerate(panel):
        best = max([0.4 * peak] + [scores[i, k] for k in range(len(doc))])
        for k in range(len(doc)):
            relevance[i, k] = scores[i, k] * (0.66 / peak + 0.34 / best)

    setup = {}
    for i, k in scores:
        rank = (4 / (4 + i)) ** 0.72
        neighbor = max(relevance.get((i, k - 1), 0), relevance.get((i, k + 1), 0))
        role, text = panel[i][k]
        bonus = 0.16 + 0.42 * rank if role == "user" else 0.0
        fixed = 0.44 * rank + bonus + 0.98 * relevance[i, k] + 0.33 * neighbor
        price = count(budget.bodies[i][k])
        factor = (0.47 + 0.53 * rank) / (1 + price / 80) ** 0.55
        setup[i, k] = fixed, factor, " ".join(text.casefold().split())

    total = max(1, sum(idf[w] for w in sorted(idf)))
    coverage = Counter()
    repeats = Counter()
    included = set()

    def utility(key):
        i, k = key
        fixed, factor, signature = setup[key]
        new = sum(idf[w] / (1 + coverage[w]) for w in freq[key]) / total
        linked = (i, k - 1) in included or (i, k + 1) in included
        breadth = 0.30 / (1 + len(budget.picked[i]))
        value = fixed + 0.23 * new + breadth + 0.12 * linked
        return value * factor / (1 + repeats[signature])

    # A stable scan breaks ties by session rank, then by original turn index.
    remaining = list(scores)
    while remaining:
        key = max(remaining, key=utility)
        remaining.remove(key)
        if budget.add(key):
            coverage.update(freq[key].keys())
            repeats[setup[key][2]] += 1
            included.add(key)
    return budget.result(), budget.order


def select(question: str, panel, count_tokens: Callable[[str], int]):
    """Select from sessions of [role, text] turns, ranked best first.

    Return the five-session baseline, the sixteen-session selection, and the
    latter's acceptance order as (session, turn) pairs. Both selections use
    [session, sorted turn indices, token cost] rows and zero-based indices.
    The caller can trim from the tail of the acceptance order to cover JSON
    overhead while preserving the most useful turns.
    """
    count = lru_cache(maxsize=32000)(count_tokens)
    try:
        previous = _baseline(question, panel[:5], count)
        wide, order = _wide(question, panel[:16], count)
        return previous, wide, order
    finally:
        count.cache_clear()
