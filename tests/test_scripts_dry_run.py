"""The training scripts' `--dry-run` under the real runtime (trl, transformers): config and dataset are built, nothing
is trained. Skipped unless `GATEDTRAIN_PACK_TEST_RUNTIME_PYTHON` names the python of a built runtime venv (the one the
GPU jobs use; `job.py` says how to build it) and `GATEDTRAIN_PACK_TEST_BASE_DIR` a model directory. Fakes cannot catch
a configuration the installed library refuses; this does."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from gatedtrain_pack_text_task import datagen, job

PY = os.environ.get("GATEDTRAIN_PACK_TEST_RUNTIME_PYTHON")
BASE = os.environ.get("GATEDTRAIN_PACK_TEST_BASE_DIR")


@unittest.skipUnless(PY and BASE, "set GATEDTRAIN_PACK_TEST_RUNTIME_PYTHON and GATEDTRAIN_PACK_TEST_BASE_DIR")
class DryRunTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="tmp-dry-", dir=Path(__file__).resolve().parent))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for src in (job.SCRIPTS["grpo"], job.SCRIPTS["sft"], job.ANSWER_FILE, job.PROMPT_FILE):
            shutil.copyfile(src, self.tmp / src.name)
        rows = datagen.generate(64, seed=1, offset=datagen.GRPO_BLOCK)
        (self.tmp / "train.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
        (self.tmp / "recipe.json").write_text(json.dumps({"scorer": "normalised_match", "scorer_params": {}}))

    def run_script(self, script: str, *args: str) -> dict:
        out = self.tmp / f"out-{script}-{'-'.join(args).replace('--', '')}"
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1",
               "TRANSFORMERS_OFFLINE": "1", "HOME": str(self.tmp)}
        proc = subprocess.run([PY, "-B", str(self.tmp / script), "--out", str(out), "--dry-run", "--model", BASE,
                               "--train-file", str(self.tmp / "train.jsonl"), "--prompt-file", str(self.tmp / "prompt.txt"),
                               "--recipe", str(self.tmp / "recipe.json"), *args], capture_output=True, text=True,
                              timeout=600, env=env, cwd=self.tmp)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        return json.loads((out / "run_args.json").read_text())

    def test_grpo_smoke_and_full(self) -> None:
        for budget, steps in (("small", 50), ("standard", 100)):
            doc = self.run_script("train_grpo.py", "--profile", "full", "--budget", budget,
                                  "--answer-file", str(self.tmp / "answer.py"))
            self.assertEqual(doc["settings"]["max_steps"], steps)
        doc = self.run_script("train_grpo.py", "--profile", "smoke", "--answer-file", str(self.tmp / "answer.py"))
        self.assertEqual((doc["scorer"], doc["settings"]["max_steps"]), ("normalised_match", 10))

    def test_sft_smoke_and_both_budgets(self) -> None:
        doc = self.run_script("train_sft.py", "--profile", "smoke")
        self.assertEqual(doc["settings"]["total_steps"], 20)
        self.assertEqual(doc["sft_config"]["max_steps"], 20)
        for budget, epochs in (("small", 1), ("standard", 3)):
            doc = self.run_script("train_sft.py", "--profile", "full", "--budget", budget)
            self.assertEqual(doc["sft_config"]["num_train_epochs"], epochs)
            self.assertTrue(doc["sft_config"]["completion_only_loss"])
            self.assertEqual(doc["sft_config"]["max_length"], 512)

    def test_every_grid_learning_rate_builds_a_config(self) -> None:
        for lr in job.LEARNING_RATES["sft"]:
            doc = self.run_script("train_sft.py", "--profile", "smoke", "--learning-rate", repr(lr))
            self.assertEqual(doc["sft_config"]["learning_rate"], lr)
        for lr in job.LEARNING_RATES["grpo"]:
            doc = self.run_script("train_grpo.py", "--profile", "smoke", "--learning-rate", repr(lr),
                                  "--answer-file", str(self.tmp / "answer.py"))
            self.assertEqual(doc["grpo_config"]["learning_rate"], lr)


if __name__ == "__main__":
    unittest.main()
