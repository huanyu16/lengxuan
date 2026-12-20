"""Synthetic turn-selection tests using character count as the token meter."""

import unittest

from lengxuan.selection import select


class SelectionTests(unittest.TestCase):
    def test_empty_inputs(self):
        for panel in ([], [[], []]):
            self.assertEqual(select("Question", panel, len), ([], [], []))

    def test_exact_limit_and_skip(self):
        # Each role prefix costs six characters.
        exact = ["user", "a" * 4090]
        oversized = ["user", "a" * 4091]
        row = [[0, [1], 4096]]
        self.assertEqual(select("a", [[oversized, exact]], len), (row, row, [(0, 1)]))

    def test_acceptance_order_is_separate_from_display_order(self):
        panel = [[["user", "tiny"], ["assistant", "cherry"]]]
        baseline, wide, order = select("cherries", panel, len)
        self.assertEqual(order, [(0, 1), (0, 0)])
        packet = [[0, [0, 1], len("user: tiny\nassistant: cherry")]]
        self.assertEqual(baseline, packet)
        self.assertEqual(wide, packet)

    def test_duplicate_penalty_and_stable_ties(self):
        panel = [[["user", text] for text in ("Alpha", "ALPHA", "gamma")]]
        _, _, order = select("fruit", panel, len)
        self.assertEqual(order, [(0, 0), (0, 2), (0, 1)])

    def test_distinct_session_windows(self):
        panel = [[["user", f"Topic {i}"]] for i in range(17)]
        baseline, wide, order = select("Topic", panel, len)
        self.assertEqual([i for i, _, _ in baseline], list(range(5)))
        self.assertEqual([i for i, _, _ in wide], list(range(16)))
        self.assertEqual(sorted(order), [(i, 0) for i in range(16)])

    def test_charge_depends_on_whole_rendered_session(self):
        panel = [[["user", "x"], ["user", "y"]], [["user", "z"]]]

        def meter(text):
            return 3100 if "\n" in text else 2000

        baseline, wide, _ = select("x", panel, meter)
        # The baseline admits one user turn per session before a second round.
        self.assertEqual(baseline, [[0, [0], 2000], [1, [0], 2000]])
        self.assertEqual(wide, [[0, [0, 1], 3100]])
        self.assertEqual(select("x", panel, len)[1], [[0, [0, 1], 15], [1, [0], 7]])


if __name__ == "__main__":
    unittest.main()
