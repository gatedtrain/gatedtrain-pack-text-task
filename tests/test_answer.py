"""The answer protocol: extraction of the last well-formed <answer> block, label checks, reward comparisons."""

import time
import unittest

from gatedtrain_pack_text_task import answer
from gatedtrain_pack_text_task.answer import ANSWER_CLOSE, ANSWER_OPEN, extract, label_ok, reward


class ExtractTest(unittest.TestCase):
    def test_table(self) -> None:
        cases = [
            ("<answer>billing</answer>", "billing"),
            ("reasoning <answer> login </answer> done", "login"),
            ("<answer>a</answer> then <answer>b</answer>", "b"),                    # the last block wins
            ("<think>x <answer>1</answer></think> <answer>2</answer>", "2"),
            ("<answer>a</answer> <answer>b", "a"),                                    # an unterminated tail is no block
            ("<answer>a<answer>b</answer>", "b"),                                     # nested open: the innermost
            ("<answer>a</answer> junk </answer>", "a"),                               # a stray close is ignored
            ("no tag at all", None),
            ("<answer>never closed", None),
            ("only close</answer>", None),
            ("", None),
            ("<answer></answer>", ""),
            ("<answer>multi\nline</answer>", "multi\nline"),
            ("<ANSWER>x</ANSWER>", None),                                             # tags are case sensitive
        ]
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(extract(text), want)

    def test_literals(self) -> None:
        self.assertEqual((ANSWER_OPEN, ANSWER_CLOSE), ("<answer>", "</answer>"))

    def test_non_string_is_none(self) -> None:
        for value in (None, 3, b"<answer>x</answer>", ["<answer>x</answer>"]):
            with self.subTest(value=value):
                self.assertIsNone(extract(value))

    def test_huge_input_is_linear(self) -> None:
        for text in ("</answer>" * 200_000, "<answer>" * 200_000, ("<answer>x" * 100_000) + "</answer>",
                     "a" * 1_000_000 + "<answer>z</answer>"):
            start = time.monotonic()
            extract(text)
            self.assertLess(time.monotonic() - start, 2.0)
        self.assertEqual(extract("a" * 1_000_000 + "<answer>z</answer>"), "z")

    def test_lone_surrogates_do_not_raise(self) -> None:
        self.assertEqual(extract("<answer>\ud800</answer>"), "\ud800")


class LabelOkTest(unittest.TestCase):
    def test_string_scorers(self) -> None:
        for scorer in ("exact_match", "normalised_match"):
            for label in ("billing", "Network issue", "a b", "ünï"):
                with self.subTest(scorer=scorer, label=label):
                    self.assertTrue(label_ok(scorer, label))
            for label in ("", " ", "a\nb", "a\rb", "x<answer>y", "x</answer>", 3, None, 1.5, ["a"], "x" * 513,
                          "a b", "\ud800"):
                with self.subTest(scorer=scorer, label=label):
                    self.assertFalse(label_ok(scorer, label))

    def test_numeric(self) -> None:
        for label in (0, 12, -3, 2.5, 1e9):
            self.assertTrue(label_ok("numeric_match", label))
        for label in ("12", True, False, float("nan"), float("inf"), None, [1], ""):
            with self.subTest(label=label):
                self.assertFalse(label_ok("numeric_match", label))

    def test_a_huge_number_label_is_no_crash_and_edge_whitespace_is_refused(self) -> None:
        self.assertFalse(label_ok("numeric_match", 10 ** 400))
        for scorer in ("exact_match", "normalised_match"):
            for label in (" 5", "5 ", "\t5", "5\u00a0"):
                with self.subTest(scorer=scorer, label=label):
                    self.assertFalse(label_ok(scorer, label))

    def test_unknown_scorer_is_refused(self) -> None:
        for scorer in ("set_f1", "field_f1", "gsm8k_answer", "", None, 3):
            with self.subTest(scorer=scorer):
                self.assertFalse(label_ok(scorer, "x"))

    def test_supported_scorers_constant(self) -> None:
        self.assertEqual(answer.SCORERS, ("exact_match", "normalised_match", "numeric_match"))


class RewardTest(unittest.TestCase):
    def test_basic(self) -> None:
        self.assertEqual(reward("normalised_match", {}, "so <answer> Billing </answer>", "billing"), 1.0)
        self.assertEqual(reward("exact_match", {}, "so <answer>Billing</answer>", "billing"), 0.0)
        self.assertEqual(reward("numeric_match", {"abs_tol": 0.005}, "<answer>37.499</answer>", 37.5), 1.0)
        self.assertEqual(reward("numeric_match", {}, "<answer>37.499</answer>", 37.5), 0.0)

    def test_never_raises_and_scores_zero(self) -> None:
        bad = [(None, "x"), (3, "x"), ("<answer>x</answer>", None), ("no tag", "x"), ("<answer>x</answer>", ""),
               ("<answer>nan</answer>", 1.0), ("<answer>inf</answer>", 1.0), ("<answer>\ud800</answer>", "x")]
        for scorer in answer.SCORERS:
            for response, label in bad:
                with self.subTest(scorer=scorer, response=response, label=label):
                    self.assertEqual(reward(scorer, {}, response, label), 0.0)

    def test_unknown_scorer_and_params(self) -> None:
        self.assertEqual(reward("set_f1", {}, "<answer>x</answer>", "x"), 0.0)
        self.assertEqual(reward("numeric_match", {"bogus": 1.0}, "<answer>1</answer>", 1), 0.0)
        self.assertEqual(reward("numeric_match", {"abs_tol": -1.0}, "<answer>1</answer>", 1), 0.0)
        self.assertEqual(reward("numeric_match", {"abs_tol": True}, "<answer>1</answer>", 1), 0.0)


if __name__ == "__main__":
    unittest.main()
