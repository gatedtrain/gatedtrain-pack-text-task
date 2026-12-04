"""The README and the shipped text say what the pack does and does not do, and carry no machine facts."""

import re
import tomllib
import unittest
from pathlib import Path

from gatedtrain_pack_text_task import answer, decisions, job, stages

REPO = Path(__file__).resolve().parent.parent
TEXT = (REPO / "README.md").read_text(encoding="utf-8")
FLAT = " ".join(TEXT.split())


class ReadmeTest(unittest.TestCase):
    def test_names_the_entry_points_scripts_and_params(self) -> None:
        proj = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
        for name in list(proj["scripts"]) + list(proj["entry-points"]["gatedtrain.stages"]):
            self.assertIn(name, TEXT)
        self.assertIn("text-task", TEXT)
        for adapter in ("text-task-grpo", "text-task-sft"):
            self.assertIn(adapter, TEXT)
        self.assertIn("[packs.text-task] runtime_dir", TEXT)

    def test_lists_exactly_the_scorers_the_pack_offers(self) -> None:
        for name in answer.SCORERS:
            self.assertIn(f"`{name}`", TEXT)
        self.assertIn("`set_f1` and `field_f1`", TEXT)
        self.assertIn("not offered", TEXT)

    def test_states_the_choices_and_the_grids(self) -> None:
        for lr in (v for grid in job.LEARNING_RATES.values() for v in grid):
            self.assertIn(f"{lr:g}".replace("e-0", "e-"), TEXT.replace("e-06", "e-6").replace("e-05", "e-5"), lr)
        for budget in job.BUDGET_NAMES:
            self.assertIn(f"`{budget}`", TEXT)
        self.assertIn("**required**", TEXT)                           # no default method in development
        self.assertEqual(decisions.enabled_base_ids(), ("qwen3-0.6b",))
        self.assertIn("`qwen3-0.6b`", TEXT)
        self.assertIs(stages.DEFAULT_METHOD, decisions.REQUIRED)

    def test_no_default_method_and_the_comparison_with_its_caveats(self) -> None:
        """The README states the deliberate decision, the measured table and every caveat; no stronger claim."""
        self.assertIn("no default method", TEXT)
        self.assertNotIn("chosen only after both end-to-end runs", TEXT)
        for number in ("0.2206", "0.9123", "+0.6917", "0.2055", "0.5288", "+0.3233"):
            self.assertIn(number, TEXT)
        low = FLAT.lower()
        for caveat in ("one run per method", "different draws", "trains the final answer directly", "in-distribution",
                       "same-user keeper", "about 8 times", "100 optimizer steps"):
            self.assertIn(caveat, low)

    def test_the_metric_is_not_the_agents(self) -> None:
        self.assertIn("**not** the agent's", TEXT)
        self.assertIn("--scorer NAME", TEXT)

    def test_keeper_modes_and_the_in_distribution_claim(self) -> None:
        self.assertIn("**separate-user**", TEXT)
        self.assertIn("consistency result", FLAT)
        self.assertIn("in-distribution generalisation", FLAT)

    def test_states_what_was_run_on_a_gpu_and_what_was_not(self) -> None:
        """The status says what the GPU runs were (one per method and task, same-user keeper), not more."""
        self.assertIn("in development", TEXT)
        self.assertRegex(FLAT, r"run end to end on one\s+GPU")
        self.assertNotIn("not been run on a GPU", FLAT)
        self.assertIn("one run per method and task", FLAT)

    def test_states_the_known_limits(self) -> None:
        for needle in ("extracted answer, not the model's full output", "math-verify", "AN-26"):
            self.assertIn(needle, FLAT)

    def test_no_machine_facts_in_shipped_text(self) -> None:
        """Standards rules 1 and 12: no home paths, e-mail addresses or references to private documents in docs, code or tests."""
        pattern = re.compile(r"/home/|/Users/|/root/|@[A-Za-z0-9-]+\.(com|net|org)\b|decisions/")
        offenders = []
        for path in list(REPO.rglob("*")):
            if path.suffix in (".py", ".md", ".yaml", ".yml", ".toml", ".txt", ".json") and path.is_file() \
                    and ".venv" not in path.parts and "_deps" not in path.parts and "tmp-" not in path.name and "eval-requirements" not in path.name \
                    and "uv.lock" not in path.name and ".git" not in path.parts and "__pycache__" not in path.parts \
                    and "egg-info" not in str(path):
                for i, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if pattern.search(line) and path.name != "test_readme.py":
                        offenders.append(f"{path.relative_to(REPO)}:{i}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
