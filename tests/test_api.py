"""Integration tests on synthetic, time-stamped conversations."""

import json
import subprocess
import sys
import unittest
from copy import deepcopy
from pathlib import Path

import tiktoken

from lengxuan import canonical, pack, retrieve_and_pack

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "observatory.json"


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.example = json.loads(EXAMPLE.read_text(encoding="utf-8"))

    def test_two_distant_clues(self):
        body, receipt = pack(**self.example)
        self.assertEqual(set(body), {"question", "time", "context"})
        self.assertEqual(body["time"], "2026-06-10 10:00")
        material = canonical(body["context"])
        self.assertIn("north terrace", material)
        self.assertIn("June 19", material)
        self.assertNotIn("Later revision", material)
        self.assertEqual(receipt["selected"][-1], {"session_id": "s6", "turn_ids": ["u6", "a6"]})
        self.assertEqual(
            (receipt["old_tokens"], receipt["wide_tokens"], receipt["spent"]), (186, 227, 163)
        )
        self.assertEqual(receipt["removed"], 5)

    def test_no_future_or_concurrent_information_reaches_encoder(self):
        original = deepcopy(self.example)
        calls = []

        def spy(query, summaries):
            calls.append((query, summaries))
            return [0] * len(summaries)

        expected = retrieve_and_pack(**self.example, encoder=spy)
        self.assertEqual(self.example, original)
        turns = self.example["sessions"][0]["turns"]
        turns.append(
            {
                "id": "now",
                "at": "2026-06-10T10:00:00Z",
                "role": "user",
                "text": "Not available at that instant",
            }
        )
        turns.reverse()
        self.example["sessions"].insert(
            0, {"id": "future", "at": "2026-06-11T06:00:00Z", "turns": []}
        )
        self.assertEqual(expected, retrieve_and_pack(**self.example, encoder=spy))
        self.assertEqual(calls[0], calls[1])
        self.assertNotIn("Later revision", canonical(calls))

    def test_serialized_cost_includes_headers_and_escaping(self):
        self.example["sessions"][0]["turns"][0]["text"] = '北侧\n"terrace" 🎵 <|endoftext|>'
        encoding = tiktoken.get_encoding("o200k_base")
        for budget in (1, 2, 19, 50, 92, 200, 4096):
            with self.subTest(budget=budget):
                body, r = pack(**self.example, max_history=budget)
                self.assertEqual(
                    r["spent"], len(encoding.encode_ordinary(canonical(body["context"])))
                )
                self.assertLessEqual(r["spent"], min(budget, r["old_tokens"]))
                self.assertEqual(sum(len(x["turn_ids"]) for x in r["selected"]), r["turns"])

    def test_empty_archive_and_tiny_budget(self):
        for change in (dict(sessions=[]), dict(max_history=1), dict(at="2025-01-01T12:00:00Z")):
            body, r = retrieve_and_pack(**{**self.example, **change})
            self.assertEqual(body["context"], [])
            self.assertEqual(r["spent"], 1)

    def test_reject_ambiguous_offsets_and_bad_inputs(self):
        for change in (
            dict(at="2026-06-01"),
            dict(at="2026-06-01T09:00:00-00:00"),
            dict(at="2026-06-01T09:00:00+15:00"),
            dict(question=" "),
            dict(max_history=0),
            dict(max_history=True),
            dict(max_history=1.1),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                pack(**{**self.example, **change})

    def test_reject_extra_fields_or_ambiguous_source_ids(self):
        for changes in (
            {"has_answer": True},
            {"id": "u2"},
            {"role": "system"},
            {"at": "2026-05-31T03:00:00Z"},
        ):
            doc = deepcopy(self.example)
            doc["sessions"][0]["turns"][0].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                pack(**doc)

    def test_cli_separates_receipt_and_body(self):
        result = subprocess.run(
            [sys.executable, "-m", "lengxuan", "--ranked", "--receipt"],
            input=canonical(self.example),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            (json.loads(result.stdout), json.loads(result.stderr)), pack(**self.example)
        )

    def test_duplicate_keys(self):
        result = subprocess.run(
            [sys.executable, "-m", "lengxuan"],
            input='{"at":"x","at":"y"}',
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("Duplicate JSON key", result.stderr)


if __name__ == "__main__":
    unittest.main()
