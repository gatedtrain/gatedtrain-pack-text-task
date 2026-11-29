"""One name, one place: values the pack's container scripts copy from the pack (they cannot import it)."""

import importlib.util
import unittest
from pathlib import Path

from gatedtrain_pack_text_task import answer

PACKAGE = Path(answer.__file__).resolve().parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location("pack_script_" + name, PACKAGE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)             # the scripts import only the standard library at module level
    return mod


class AnswerProtocolCopies(unittest.TestCase):
    def test_generator_literals_and_extraction_equal_answer_py(self) -> None:
        gen = _load("generate_vllm")
        self.assertEqual((gen.ANSWER_OPEN, gen.ANSWER_CLOSE), (answer.ANSWER_OPEN, answer.ANSWER_CLOSE))
        cases = ["<answer>a</answer> then <answer>b</answer>", "<answer>a</answer> <answer>b", "", "none",
                 "<answer>x<answer>y</answer>", "</answer><answer>", "<answer> pad </answer>", "x</answer>",
                 "<answer></answer>", "<answer>a</answer> junk </answer>", "é<answer>é</answer>é", 3, None]
        for text in cases:
            with self.subTest(text=text):
                self.assertEqual(gen._extract(text), answer.extract(text) or "")

    def test_the_prompt_file_is_the_generators_prompt(self) -> None:
        gen = _load("generate_vllm")
        self.assertEqual((PACKAGE / "prompt.txt").read_text(encoding="utf-8"), gen.PROMPT)
        self.assertEqual(gen.PROMPT.count("{}"), 1)
        self.assertIn(answer.ANSWER_OPEN + answer.ANSWER_CLOSE, gen.PROMPT)


if __name__ == "__main__":
    unittest.main()
