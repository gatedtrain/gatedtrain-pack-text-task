import ast
import hashlib
import importlib.util
import os
import shutil
import sys
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gatedtrain import spec
from gatedtrain.ext import conformance, launch, registry
from gatedtrain.ext.rowkit import CONTAINER_PATHS

import gatedtrain_pack_text_task
from gatedtrain_pack_text_task import adapter

PACKAGE = Path(gatedtrain_pack_text_task.__file__).resolve().parent
SCRIPT = PACKAGE / "train_grpo.py"
SFT_SCRIPT = PACKAGE / "train_sft.py"
LOCK_SHA256 = "392e60284236dd963a52a15bcd684fc225e5b7492f5c482108f64f7328cd68e7"
PROMPT = "{}\n\nGive your final answer inside <answer></answer> tags, for example <answer>VALUE</answer>."
RECIPE_ENV_NAMES = ("DO_NOT_TRACK", "FLASHINFER_WORKSPACE_BASE", "HF_HOME", "HF_HUB_OFFLINE", "HOME", "MASTER_ADDR",
                    "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED", "TOKENIZERS_PARALLELISM", "TORCHINDUCTOR_CACHE_DIR",
                    "TORCH_CUDA_ARCH_LIST", "TRANSFORMERS_OFFLINE", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT",
                    "VLLM_CONFIG_ROOT", "VLLM_NO_USAGE_STATS", "VLLM_USE_FLASHINFER_SAMPLER", "XDG_CACHE_HOME")

_PATCHES = []


def setUpModule():
    """Register the pack's plugin for this module only (the way gatedtrain's tests install the stand-in)."""
    for table in (registry.ADAPTERS, registry.TRAINER_ROWS, registry.EVALUATOR_ROWS, spec.TRAINER_BACKENDS,
                  spec.EVALUATOR_BACKENDS):
        _PATCHES.append(mock.patch.dict(table))
        _PATCHES[-1].start()
    adapter.install()


def tearDownModule():
    while _PATCHES:
        _PATCHES.pop().stop()


def load_script():
    """Import the pack's train_grpo.py by path (its module level imports the standard library only)."""
    spec_ = importlib.util.spec_from_file_location("pack_train_grpo", SCRIPT)
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    return mod


class AdapterRowTests(unittest.TestCase):
    def test_conforms(self):
        for name in adapter.NAMES.values():
            with self.subTest(name):
                self.assertEqual(conformance.adapter_problems(name), [])

    def test_install_is_idempotent(self):
        adapter.install()
        for name in adapter.NAMES.values():
            self.assertEqual(registry.ADAPTERS[name], adapter.PLUGIN["adapters"][name])

    def test_rows(self):
        self.assertEqual(adapter.NAMES, {"grpo": "text-task-grpo", "sft": "text-task-sft"})
        for method, uses in (("grpo", "rl.trl_grpo@0.1"), ("sft", "sft.trl_sft@0.1")):
            row = registry.TRAINER_ROWS[adapter.NAMES[method]]
            self.assertEqual(row["uses"], (uses,))
            self.assertIs(row["spec_binding"], False)
            self.assertEqual(row["env_names"], RECIPE_ENV_NAMES)
            self.assertEqual(row["container_paths"], CONTAINER_PATHS)
            self.assertIn("{output_root}", row["input_roots"])
            self.assertIn(adapter.RUNTIME, row["input_roots"])
            self.assertEqual(row["interpreter"], f"{adapter.RUNTIME}/.venv/bin/python")
            self.assertEqual(row["gpu_h_estimate"], adapter.GPU_H_ESTIMATE[method]["full"])
            self.assertIs(registry.adapter(adapter.NAMES[method]).binds_spec, False)
            self.assertEqual(registry.adapter(adapter.NAMES[method]).trainer_id, uses)

    def test_the_evaluator_row_describes_the_training_reward(self):
        row = registry.EVALUATOR_ROWS[adapter.EVALUATOR_ID]
        self.assertEqual(row["scorer"]["code_sha256"], "sha256:" + hashlib.sha256((PACKAGE / "answer.py").read_bytes()).hexdigest())

    def test_output_root_is_an_input_root(self):
        for name in adapter.NAMES.values():
            cfg = launch.adapter_config(launch.HostConfig(host_work="/fake/work",
                                                          output_root="/fake/out"), name)
            self.assertIn("/fake/out", cfg.input_roots)
            self.assertNotIn("{output_root}", cfg.input_roots)

    def test_collect_interface_refuses(self):
        from gatedtrain.errors import Refused

        for name in adapter.NAMES.values():
            with self.assertRaises(Refused):
                registry.adapter(name).find_cuts(Path("/nonexistent"))

    def test_no_framework_imports(self):
        for name in ("adapter.py", "job.py", "answer.py", "decisions.py"):
            tree = ast.parse((PACKAGE / name).read_text(encoding="utf-8"))
            mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
            mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
            self.assertFalse(mods & {"torch", "trl", "vllm", "transformers", "datasets"}, name)


class RuntimeFilesTests(unittest.TestCase):
    def test_lock_is_the_gsm8k_packs_verbatim(self):
        """The runtime lock is the text pack's (trl 1.16.0, vllm 0.31.0 ...); it still lists math-verify, which this
        pack's scripts do not import: pruning it needs `uv lock` (network), a recorded owner step."""
        self.assertEqual(hashlib.sha256((PACKAGE / "runtime" / "uv.lock").read_bytes()).hexdigest(), LOCK_SHA256)

    def test_prompt_file(self):
        # The scripts read the prompt file whole (`read_text`, no strip), so the file has no trailing newline.
        self.assertEqual((PACKAGE / "prompt.txt").read_bytes(), PROMPT.encode("utf-8"))


class TrainScriptTests(unittest.TestCase):
    def test_inputs_and_profiles(self):
        mod = load_script()
        self.assertEqual((mod.DEFAULT_MODEL, mod.DEFAULT_TRAIN, mod.DEFAULT_PROMPT, mod.DEFAULT_RECIPE, mod.DEFAULT_ANSWER),
                         ("/inputs/base-model", "/inputs/train.jsonl", "/inputs/prompt.txt", "/inputs/recipe.json",
                          "/inputs/answer.py"))
        self.assertEqual(mod.PROFILES["smoke"]["max_steps"], 10)
        self.assertEqual(mod.BUDGET_STEPS, {"small": 50, "standard": 100})
        c = mod.COMMON
        self.assertEqual((c["prompts_per_step"], c["num_generations"], c["per_device_train_batch_size"],
                          c["learning_rate"], c["beta"], c["max_completion_length"]), (32, 8, 8, 5e-6, 0.0, 512))
        for profile, steps in (("smoke", 10), ("full", 100)):
            s = mod.resolve_settings(mod.parse_args(["--profile", profile, "--out", "/out"]))
            self.assertEqual((s["gradient_accumulation_steps"], s["max_steps"]), (32, steps))
        s = mod.resolve_settings(mod.parse_args(["--profile", "full", "--budget", "small", "--out", "/out"]))
        self.assertEqual((s["max_steps"], s["warmup_steps"]), (50, 25))
        self.assertEqual(mod.resolve_settings(mod.parse_args(["--profile", "full", "--out", "/out"]))["warmup_steps"], 50)

    def test_learning_rate_must_be_on_the_grid(self):
        mod = load_script()
        for lr in mod.LEARNING_RATES:
            mod.resolve_settings(mod.parse_args(["--profile", "smoke", "--out", "/out", "--learning-rate", repr(lr)]))
        with self.assertRaises(SystemExit):
            mod.resolve_settings(mod.parse_args(["--profile", "smoke", "--out", "/out", "--learning-rate", "0.5"]))

    def test_dropped_rows_are_refused_not_silently_trained_without(self):
        sft = importlib.util.spec_from_file_location("pack_train_sft2", SFT_SCRIPT)
        mod = importlib.util.module_from_spec(sft)
        sys.path.insert(0, str(PACKAGE))
        self.addCleanup(sys.path.remove, str(PACKAGE))
        sft.loader.exec_module(mod)
        mod.check_no_rows_dropped(10, 10)
        for kept in (9, 0):
            with self.assertRaises(SystemExit) as ctx:
                mod.check_no_rows_dropped(10, kept)
            self.assertIn("max_length", str(ctx.exception))

    def test_load_rows_uses_prompt_and_keeps_labels_as_json(self):
        mod = load_script()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "train.jsonl").write_text('{"input": "Which {area}?", "label": "login"}\n{"input": "n", "label": 2.5}\n',
                                         encoding="utf-8")
        shutil.copyfile(PACKAGE / "prompt.txt", tmp / "prompt.txt")
        rows = mod.load_rows(tmp / "train.jsonl", tmp / "prompt.txt")
        self.assertEqual(rows[0], {"prompt": [{"role": "user", "content": PROMPT.format("Which {area}?")}],
                                   "label_json": '"login"', "row": 0})
        self.assertEqual(rows[1]["label_json"], "2.5")

    def test_too_few_rows_for_one_step_is_refused_before_anything_is_built(self):
        mod = load_script()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "t.jsonl").write_text("".join(f'{{"input": "q{i}", "label": "a"}}\n' for i in range(31)), encoding="utf-8")
        shutil.copyfile(PACKAGE / "prompt.txt", tmp / "p.txt")
        (tmp / "r.json").write_text('{"scorer": "exact_match", "scorer_params": {}}')
        with self.assertRaises(SystemExit) as ctx:
            mod.main(["--profile", "smoke", "--out", str(tmp / "out"), "--train-file", str(tmp / "t.jsonl"),
                      "--prompt-file", str(tmp / "p.txt"), "--recipe", str(tmp / "r.json"),
                      "--answer-file", str(PACKAGE / "answer.py"), "--dry-run"])
        self.assertIn("fewer than the 32 prompts", str(ctx.exception))

    def test_reward_uses_the_recipe_scorer(self):
        mod = load_script()
        answer = mod.load_answer_module(PACKAGE / "answer.py")
        reward = mod.TaskReward(None, 2, "normalised_match", {}, answer)
        got = reward(["p", "p"], [[{"role": "assistant", "content": "x <answer> Login </answer>"}],
                                  [{"role": "assistant", "content": "no tag"}]], ['"login"', '"login"'], [0, 0])
        self.assertEqual(got, [1.0, 0.0])

    def test_chmod_checkpoint(self):
        mod = load_script()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        cut = tmp / "checkpoint-5"
        (cut / "nested").mkdir(parents=True)
        for p in (cut / "model.safetensors", cut / "nested" / "x.json"):
            p.write_text("x")
            p.chmod(0o600)
        (cut / "nested").chmod(0o700)
        cut.chmod(0o700)
        mod.chmod_checkpoint(cut)
        for p in (cut, cut / "nested"):
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o755, p)
        for p in (cut / "model.safetensors", cut / "nested" / "x.json"):
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o644, p)

    def test_chmod_callback_wired(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("def on_save(self, args, state, control, **kwargs):", text)
        self.assertIn("make_chmod_callback()]", text)


class SftScriptTests(unittest.TestCase):
    def load(self):
        spec_ = importlib.util.spec_from_file_location("pack_train_sft", SFT_SCRIPT)
        mod = importlib.util.module_from_spec(spec_)
        sys.path.insert(0, str(PACKAGE))
        self.addCleanup(sys.path.remove, str(PACKAGE))
        spec_.loader.exec_module(mod)
        return mod

    def test_profiles_and_grids(self):
        mod = self.load()
        self.assertEqual(mod.PROFILES, {"smoke": {"max_steps": 20, "save_steps": 10}, "full": {}})
        self.assertEqual(mod.BUDGET_EPOCHS, {"small": 1, "standard": 3})
        s = mod.resolve_settings(mod.parse_args(["--profile", "full", "--out", "/o"]), 1200)
        self.assertEqual((s["num_train_epochs"], s["steps_per_epoch"], s["total_steps"]), (3, 75, 225))
        s = mod.resolve_settings(mod.parse_args(["--profile", "smoke", "--out", "/o"]), 1200)
        self.assertEqual(s["total_steps"], 20)
        with self.assertRaises(SystemExit):
            mod.resolve_settings(mod.parse_args(["--profile", "smoke", "--out", "/o", "--learning-rate", "0.1"]), 10)
        s = mod.resolve_settings(mod.parse_args(["--profile", "full", "--out", "/o"]), 10)      # fewer rows than a batch
        self.assertEqual(s["steps_per_epoch"], 1)

    def test_rows_are_prompt_completion_with_the_template_switch(self):
        mod = self.load()
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        (tmp / "t.jsonl").write_text('{"input": "q", "label": "login"}\n{"input": "n", "label": 2.5}\n', encoding="utf-8")
        shutil.copyfile(PACKAGE / "prompt.txt", tmp / "p.txt")
        rows = mod.load_rows(tmp / "t.jsonl", tmp / "p.txt")
        self.assertEqual(rows[0], {"prompt": [{"role": "user", "content": PROMPT.format("q")}],
                                   "completion": [{"role": "assistant", "content": "<answer>login</answer>"}],
                                   "chat_template_kwargs": {"enable_thinking": False}})
        self.assertEqual(rows[1]["completion"][0]["content"], "<answer>2.5</answer>")


if __name__ == "__main__":
    unittest.main()
