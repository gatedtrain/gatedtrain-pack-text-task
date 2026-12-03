"""The harder generated task `mixed`: four skills in one file, every label checked by an independent solver."""

import json
import re
import shutil
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from gatedtrain_pack_text_task import answer, datagen

WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
PRIORITY = ("hardware", "shipping", "billing", "login", "network", "other")


def solve(text: str) -> str:
    """The gold answer of a generated input, computed from its own text (not from the generator's internals)."""
    if text.startswith("Task: add up an order"):
        lines = re.search(r"Order: (.*)\.\nTicket", text).group(1)
        return str(sum(int(q) * int(p) for q, p in re.findall(r"(\d+) x (\d+)", lines)))
    if text.startswith("Task: find a due date"):
        day, k = re.search(r"opened on (\w+) is due in (\d+) days", text).groups()
        return WEEKDAYS[(WEEKDAYS.index(day) + int(k)) % 7]
    if text.startswith("Task: count items"):
        items, target = re.search(r"Shipment list: (.*)\. How many times does '(\w+)' appear", text).groups()
        return str(items.split(", ").count(target))
    if text.startswith("Task: route by priority"):
        body = re.search(r"Ticket text: (.*) Ticket #", text, re.S).group(1)
        found = [a for a in PRIORITY if any(f"{s} {p}" in body for s in datagen._CUES[a][0] for p in datagen._CUES[a][1])]
        return found[0]
    raise AssertionError("unknown skill text")


class MixedTest(unittest.TestCase):
    def test_every_label_is_what_an_independent_solver_gets(self) -> None:
        for r in datagen.generate(800, seed=4, offset=1, task="mixed"):
            self.assertEqual(r["label"], solve(r["input"]), r["input"])

    def test_rows_are_valid_distinct_and_in_the_ticket_number_range(self) -> None:
        rows = datagen.generate(1600, seed=3, offset=datagen.GRPO_BLOCK, task="mixed")
        self.assertEqual(len({r["input"] for r in rows}), 1600)
        numbers = [int(re.search(r"Ticket #(\d{5})\.$", r["input"]).group(1)) for r in rows]
        self.assertEqual(len(set(numbers)), 1600)
        lo = datagen.GRPO_BLOCK * datagen.IDS_PER_BLOCK
        self.assertTrue(all(lo <= n < lo + datagen.IDS_PER_BLOCK for n in numbers))
        for r in rows:
            self.assertEqual(set(r), {"input", "label"})
            self.assertTrue(answer.label_ok("normalised_match", r["label"]), r["label"])
            self.assertLess(len(r["input"]), 900)

    def test_the_four_skills_are_balanced_and_no_answer_dominates(self) -> None:
        rows = datagen.generate(1600, seed=3, offset=1, task="mixed")
        skills = Counter(r["input"].split("\n", 1)[0] for r in rows)
        self.assertEqual(len(skills), 4)
        for n in skills.values():
            self.assertEqual(n, 400)
        top = Counter(r["label"] for r in rows).most_common(1)[0][1]
        self.assertLess(top / len(rows), 0.15, "a constant answer must stay below the intended base band (0.15 and up)")

    def test_each_skill_has_variety(self) -> None:
        rows = datagen.generate(1600, seed=3, offset=1, task="mixed")
        by_skill: dict[str, set] = {}
        for r in rows:
            by_skill.setdefault(r["input"].split("\n", 1)[0], set()).add(r["label"])
        totals = [v for k, v in by_skill.items() if "add up" in k][0]
        self.assertGreater(len(totals), 100)                       # arithmetic answers are many
        weekdays = [v for k, v in by_skill.items() if "due date" in k][0]
        self.assertEqual(weekdays, set(WEEKDAYS))
        counts = [v for k, v in by_skill.items() if "count items" in k][0]
        self.assertGreaterEqual(len(counts), 5)

    def test_deterministic_and_seed_sensitive(self) -> None:
        a = datagen.generate(300, seed=7, offset=2, task="mixed")
        self.assertEqual(a, datagen.generate(300, seed=7, offset=2, task="mixed"))
        self.assertNotEqual(a, datagen.generate(300, seed=8, offset=2, task="mixed"))

    def test_named_blocks_never_share_a_row(self) -> None:
        names = {"pilot_eval": datagen.PILOT_BLOCK, "grpo": datagen.GRPO_BLOCK, "sft": datagen.SFT_BLOCK,
                 "pilot_train": datagen.PILOT_TRAIN_BLOCK}
        self.assertEqual(len(set(names.values())), 4)
        inputs = {n: {r["input"] for r in datagen.generate(1600, seed=11, offset=b, task="mixed")}
                  for n, b in names.items()}
        for a in names:
            for b in names:
                if a < b:
                    self.assertFalse(inputs[a] & inputs[b], (a, b))

    def test_the_default_task_is_unchanged(self) -> None:
        self.assertEqual(datagen.generate(50, seed=5, offset=1), datagen.generate(50, seed=5, offset=1, task="tickets"))
        self.assertTrue(all(r["label"] in datagen.AREAS for r in datagen.generate(50, seed=5, offset=1)))

    def test_limits_and_bad_arguments(self) -> None:
        with self.assertRaises(ValueError):
            datagen.generate(10, seed=1, offset=0, task="nope")
        with self.assertRaises(ValueError):
            datagen.generate(datagen.IDS_PER_BLOCK + 1, seed=1, offset=0, task="mixed")
        datagen.generate(datagen.IDS_PER_BLOCK, seed=1, offset=0, task="mixed")

    def test_tasks_constant(self) -> None:
        self.assertEqual(datagen.TASKS, ("tickets", "mixed"))
        self.assertEqual(datagen.SKILLS, ("total", "weekday", "count", "priority"))

    def test_command_line_task_option(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="tmp-mixed-", dir=Path(__file__).resolve().parent))
        self.addCleanup(shutil.rmtree, tmp, True)
        out = tmp / "m.jsonl"
        self.assertEqual(datagen.main(["--rows", "40", "--seed", "2", "--offset", "3", "--task", "mixed",
                                       "--out", str(out)]), 0)
        rows = [json.loads(x) for x in out.read_text().split("\n") if x]
        self.assertEqual(len(rows), 40)
        self.assertTrue(all(r["label"] == solve(r["input"]) for r in rows))
        self.assertEqual(datagen.main(["--rows", "40", "--seed", "2", "--offset", "3", "--task", "bogus",
                                       "--out", str(tmp / "x.jsonl")]), 2)


if __name__ == "__main__":
    unittest.main()
