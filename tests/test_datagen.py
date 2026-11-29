"""The procedural ticket-routing dataset: deterministic, distinct, balanced, disjoint across named draws."""

import json
import os
import tempfile
import unittest
from pathlib import Path

from gatedtrain.ainative.limits import MAX_DATA_BYTES

from gatedtrain_pack_text_task import answer, datagen


class GenerateTest(unittest.TestCase):
    def test_same_seed_same_rows(self) -> None:
        self.assertEqual(datagen.generate(300, seed=7, offset=1), datagen.generate(300, seed=7, offset=1))
        self.assertNotEqual(datagen.generate(300, seed=7, offset=1), datagen.generate(300, seed=8, offset=1))

    def test_rows_are_valid_and_distinct(self) -> None:
        rows = datagen.generate(1600, seed=3, offset=datagen.GRPO_BLOCK)
        self.assertEqual(len(rows), 1600)
        self.assertEqual(len({r["input"] for r in rows}), 1600)
        for r in rows:
            self.assertEqual(set(r), {"input", "label"})
            self.assertIn(r["label"], datagen.AREAS)
            self.assertTrue(answer.label_ok("normalised_match", r["label"]))
            self.assertTrue(answer.label_ok("exact_match", r["label"]))
            self.assertLess(len(r["input"]), 600)
            self.assertTrue(r["input"].startswith(datagen.INSTRUCTION))       # the task travels in the input
            self.assertNotIn(answer.ANSWER_OPEN, r["input"])

    def test_labels_are_balanced(self) -> None:
        rows = datagen.generate(1600, seed=3, offset=datagen.GRPO_BLOCK)
        counts = {a: 0 for a in datagen.AREAS}
        for r in rows:
            counts[r["label"]] += 1
        expected = 1600 / len(datagen.AREAS)
        for area, n in counts.items():
            self.assertLessEqual(abs(n - expected) / expected, 0.15, (area, n))

    def test_named_draws_never_share_a_row(self) -> None:
        """The pilot (base measurement), the GRPO run and the SFT run draw from disjoint blocks, whatever the seeds."""
        names = {"pilot": datagen.PILOT_BLOCK, "grpo": datagen.GRPO_BLOCK, "sft": datagen.SFT_BLOCK}
        self.assertEqual(len(set(names.values())), 3)
        inputs = {name: {r["input"] for r in datagen.generate(1600, seed=11, offset=block)}
                  for name, block in names.items()}
        for a in names:
            for b in names:
                if a < b:
                    self.assertFalse(inputs[a] & inputs[b], (a, b))
        same_seed = {name: {r["input"] for r in datagen.generate(200, seed=1, offset=block)}
                     for name, block in names.items()}
        self.assertFalse(same_seed["pilot"] & same_seed["grpo"])

    def test_pool_limits(self) -> None:
        self.assertGreaterEqual(datagen.POOL_PER_BLOCK, 20 * 1600)
        with self.assertRaises(ValueError):
            datagen.generate(datagen.POOL_PER_BLOCK // 20 + 1, seed=1, offset=0)
        for bad in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                datagen.generate(bad, seed=1, offset=0)
        for bad in (-1, datagen.BLOCKS, True):
            with self.assertRaises(ValueError):
                datagen.generate(10, seed=1, offset=bad)


class MainTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="tmp-datagen-", dir=Path(__file__).resolve().parent))
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)

    def test_writes_canonical_lines_once(self) -> None:
        out = self.tmp / "d.jsonl"
        self.assertEqual(datagen.main(["--rows", "50", "--seed", "5", "--offset", "1", "--out", str(out)]), 0)
        raw = out.read_bytes()
        self.assertLess(len(raw), MAX_DATA_BYTES)
        self.assertTrue(raw.endswith(b"\n"))
        lines = raw.split(b"\n")[:-1]
        self.assertEqual(len(lines), 50)
        for line in lines:
            doc = json.loads(line)
            self.assertEqual(line, json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode())
        self.assertEqual(os.stat(out).st_mode & 0o777, 0o600)
        self.assertEqual(datagen.main(["--rows", "50", "--seed", "5", "--offset", "1", "--out", str(out)]), 2)
        self.assertEqual(out.read_bytes(), raw)                      # an existing file is never overwritten

    def test_bad_arguments_exit_2_and_write_nothing(self) -> None:
        out = self.tmp / "e.jsonl"
        self.assertEqual(datagen.main(["--rows", "0", "--seed", "5", "--offset", "1", "--out", str(out)]), 2)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
