"""Synthetic checks that need no downloaded model or data."""

import unittest
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from lengxuan.e5 import _configure
from lengxuan.retrieval import _channels, _fusion, load_e5, rank_sessions


def card(*turns):
    return {"turns": [{"role": role, "text": text} for role, text in turns]}


class RetrievalTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("tokenizers"), "Optional E5 dependencies are absent")
    def test_e5_tokenizer_contract(self):
        from tokenizers import Tokenizer, models, pre_tokenizers

        tokenizer = Tokenizer(models.WordLevel({"x": 0, "<pad>": 1, "?": 2}, unk_token="?"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
        _configure(tokenizer)
        short, long = tokenizer.encode_batch(["x", "x " * 140])
        self.assertEqual(short.ids, [0] + [1] * 127)
        self.assertEqual(short.attention_mask, [1] + [0] * 127)
        self.assertEqual(long.ids, [0] * 128)

    def test_session_objects_and_input_order_are_preserved(self):
        first = card(("user", "Almonds"))
        second = card(("user", "Apricots"))
        sessions = [first, second]
        before = deepcopy(sessions)
        self.assertIs(rank_sessions("apricots", sessions)[0], second)
        self.assertEqual(rank_sessions("cinnamon", sessions), sessions)
        self.assertEqual(sessions, before)

    def test_roles_and_user_turn_peak(self):
        rows = [
            card(("assistant", "lime")),
            card(("user", "lime"), ("user", "stir the mixture")),
            card(("user", "lime")),
        ]
        body, users, peak = _channels("lime", rows, None)
        self.assertGreater(body[0], 0)
        self.assertEqual(users[0], 0)
        self.assertEqual(peak[0], 0)
        self.assertEqual(peak[1], peak[2])
        self.assertLess(users[1], users[2])

    def test_summary_preserves_empty_turns_and_skips_assistant(self):
        first = card(("assistant", "never send this text to the encoder"))
        second = card(("user", "word " * 70), ("user", "finish"))
        third = card(("user", ""), ("user", "speech"))

        def encoder(question, summaries):
            self.assertEqual(question, "Example?")
            self.assertEqual(summaries, ["", "word " * 50 + "finish", " speech"])
            return [0.0, 0.6200001, -0.2]

        scores = _channels("Example?", [first, second, third], encoder)
        self.assertEqual(scores[-1], [0, 620000, -200000])

    def test_rank_fusion_and_input_ties(self):
        # With opposite orders the reciprocal sums tie, regardless of scale.
        self.assertEqual(_fusion([[0, 1], [99000, 3]]), [0, 1])
        self.assertEqual(_fusion([[0, 1], [99000, 3], [0, 1]]), [1, 0])

    def test_fourth_channel_changes_the_outcome(self):
        rows = [
            card(("assistant", "coffee")),
            card(("user", "coffee")),
            card(("user", "fruit")),
        ]
        self.assertIs(rank_sessions("coffee", rows)[0], rows[1])
        ranked = rank_sessions("coffee", rows, encoder=lambda q, x: [1.0, 0.5, 0.0])
        self.assertIs(ranked[0], rows[0])

    def test_invalid_encoder_scores_are_rejected(self):
        rows = [card(("user", "Hello"))]
        for scores in ([], [0.0, 0.0], [float("nan")], [float("inf")]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                rank_sessions("hello", rows, encoder=lambda q, x, values=scores: values)

    def test_empty_history_skips_encoder(self):
        self.assertEqual(rank_sessions("Empty?", [], encoder=self.fail), [])

    def test_model_hash_check_precedes_inference(self):
        with TemporaryDirectory() as path:
            (Path(path) / "model.onnx").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "Unexpected model"):
                load_e5(path)


if __name__ == "__main__":
    unittest.main()
