"""The training reward is a re-implementation of three library comparisons; it must agree with the library scorers on
every prediction (the registered scorer decides the gate, the reward only trains)."""

import itertools
import unittest

from gatedtrain.ainative import scorers

from gatedtrain_pack_text_task import answer

PREDICTIONS = ["billing", "Billing", " billing ", "BILLING\n", "bill ing", "Ｂilling", "ß", "SS", "", " ",
               "12", "12.0", "1e3", "1_000", "0x10", "nan", "inf", "-inf", " 7 ", "7,5", "٧", "12abc",
               "9" * 400, "\ud800", "a b", "é", "é", "37.499", "37.5", "-0.0", "0"]
STRING_LABELS = ["billing", "Billing", "bill ing", "12", "ß", "ss", "é", "é"]
NUMBER_LABELS = [0, 12, -3, 2.5, 37.5, 1000, 1e9, 0.0]
PARAMS = [{}, {"abs_tol": 0.005}, {"rel_tol": 0.01}, {"rel_tol": 0.1, "abs_tol": 0.5}]


def library_score(scorer: str, params: dict, prediction: str, label) -> float:
    spec = scorers.library()[scorer]
    return scorers.bind(spec, params)(prediction, label)


class DifferentialTest(unittest.TestCase):
    def check(self, scorer: str, params: dict, labels: list) -> None:
        for prediction, label in itertools.product(PREDICTIONS, labels):
            response = f"thinking <answer>{prediction}</answer>"
            # the extraction strips the block, the generator emits the stripped text: compare on that text
            extracted = answer.extract(response)
            with self.subTest(scorer=scorer, params=params, prediction=prediction, label=label):
                self.assertEqual(answer.reward(scorer, params, response, label),
                                 library_score(scorer, params, extracted, label))

    def test_exact(self) -> None:
        self.check("exact_match", {}, STRING_LABELS)

    def test_normalised(self) -> None:
        self.check("normalised_match", {}, STRING_LABELS)

    def test_numeric(self) -> None:
        for params in PARAMS:
            self.check("numeric_match", params, NUMBER_LABELS)

    def test_missing_tag_scores_like_an_empty_prediction(self) -> None:
        for scorer, labels in (("exact_match", STRING_LABELS), ("normalised_match", STRING_LABELS),
                               ("numeric_match", NUMBER_LABELS)):
            for label in labels:
                self.assertEqual(answer.reward(scorer, {}, "no tag", label), library_score(scorer, {}, "", label))

    def test_label_ok_agrees_with_the_library_where_it_is_stricter(self) -> None:
        """The pack refuses more labels than the library accepts (empty, multi-line, tag text), never fewer."""
        lib = scorers.library()
        probes = STRING_LABELS + NUMBER_LABELS + ["", "a\nb", "x<answer>", True, None, float("nan")]
        for scorer in answer.SCORERS:
            for label in probes:
                if answer.label_ok(scorer, label):
                    self.assertTrue(lib[scorer].label_ok(label), (scorer, label))


if __name__ == "__main__":
    unittest.main()
