"""Small synthetic regressions for the public paired comparison."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks" / "arena"))
from assemble import check, select
from ballot import batches, marks, packet
from score import resolve


class ArenaTest(unittest.TestCase):
    def test_strict(self):
        good = dict(
            valid=1,
            refused=0,
            quotes=2,
            located=2,
            correct_1=1,
            correct_2=1,
            grounded_1=1,
            grounded_2=1,
        )
        for changes, expected in [
            ({}, 1),
            ({"located": 1}, 0),
            ({"correct_2": 0}, -1),
            ({"grounded_2": -1}, -1),
            ({"refused": 1}, 0),
            ({"valid": 0}, -2),
            ({"quotes": 0, "located": 0}, 0),
            ({"correct_1": -1, "grounded_1": 0, "grounded_2": 0}, 0),
        ]:
            with self.subTest(changes=changes):
                self.assertEqual(resolve({**good, **changes})["strict"], expected)

    def test_quotes(self):
        body = dict(
            question="Which city?",
            time="now",
            context=[dict(time="earlier", turns=[["user", "I visited Leeds."]])],
        )
        reply = dict(text='{"answer":"Leeds","quotes":["visited Leeds","leeds"]}')
        pkt, info = packet(body, reply, "Leeds")
        self.assertEqual((info["quotes"], info["located"]), (2, 1))
        self.assertEqual(pkt["citations"][0][0][3], "visited Leeds")
        self.assertNotIn("method", pkt)

    def test_anonymous_ballots(self):
        groups = {i: [(i, j) for j in range(1 + i % 4)] for i in range(121)}
        for vote in range(2):
            ballot = batches(groups, vote)
            self.assertCountEqual(
                [k for b in ballot for k in b], [k for g in groups.values() for k in g]
            )
            for b in ballot:
                self.assertEqual(len(b), len({i for i, j in b}))
                self.assertLessEqual(len(b), 12)
        self.assertIsNone(marks({"text": "[[1,1,1],[1,0,0]]"}, 2))
        self.assertIsNone(marks({"text": "[[1,true,1]]"}, 1))

    def test_whole_turns_and_cutoff(self):
        then, now = "2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z"
        turns = [
            dict(id=str(i), role="user", text=t, at=then)
            for i, t in enumerate(["Leeds", "x" * 4096, "tickets"])
        ]
        row = dict(question="City?", sessions=[dict(id="s", at=then, turns=turns)])
        for m in ("mem", "graph"):
            body, receipt = select(row, now, m, ["2", "1", "0"], None, str.encode)
            self.assertLessEqual(check(body, row, now, receipt, str.encode), 4096)
            self.assertEqual(receipt[0]["turn_ids"], ["0", "2"])
            with self.assertRaises(ValueError):
                select(row, then, m, ["0"], None, str.encode)
