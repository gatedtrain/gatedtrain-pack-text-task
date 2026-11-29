"""The batch generator in the keeper's container, run as a subprocess against a stand-in `vllm`."""

import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gatedtrain.ainative.batch import read_predictions

import gatedtrain_pack_text_task

SCRIPT = Path(gatedtrain_pack_text_task.__file__).parent / "generate_vllm.py"
FAKE = Path(__file__).parent / "fakevllm"
SAMPLER = {"name": "vllm", "temperature": 0.7, "top_p": 1.0, "max_new_tokens": 1024, "enable_thinking": False}
GREEDY = {"name": "vllm", "decoding": "greedy", "temperature": 0, "top_p": 1.0, "max_new_tokens": 1024,
          "enable_thinking": False}
INPUTS = ["Which area? Ticket one", "Which area? {braces} and %s", "Héllo – a café: which area?"]
PROMPT = "{}\n\nGive your final answer inside <answer></answer> tags, for example <answer>VALUE</answer>."


def _canonical(doc):
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n"


class GenerateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.out = self.tmp / "out"
        self.out.mkdir()
        self.model = self.tmp / "model"
        self.model.mkdir()
        self.record = self.tmp / "record.jsonl"
        (self.tmp / "items.jsonl").write_text(
            "".join(_canonical({"item_id": i, "input": q}) for i, q in enumerate(INPUTS)), encoding="utf-8")

    def canned(self, completions) -> dict:
        """The stand-in's environment for a list of canned completions (a file: a long one does not fit an env var)."""
        path = self.tmp / "completions.json"
        path.write_text(json.dumps(completions), encoding="utf-8")
        return {"FAKEVLLM_COMPLETIONS": str(path)}

    def run_script(self, sampler=SAMPLER, seeds=(11, 12), extra_env=None, timeout=60):
        (self.tmp / "sampler.json").write_text(json.dumps({"sampler": sampler, "seeds": list(seeds)}),
                                               encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(FAKE), "FAKEVLLM_RECORD": str(self.record),
               "HOME": str(self.tmp), **(extra_env or {})}
        argv = [sys.executable, str(SCRIPT), "--items", str(self.tmp / "items.jsonl"),
                "--sampler", str(self.tmp / "sampler.json"), "--model", str(self.model), "--out", str(self.out)]
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, env=env, cwd=self.tmp)

    def events(self, kind):
        if not self.record.exists():
            return []
        docs = [json.loads(x) for x in self.record.read_text(encoding="utf-8").split("\n") if x]
        return [d for d in docs if d["event"] == kind]

    def predictions(self):
        raw = (self.out / "predictions.jsonl").read_text(encoding="utf-8")
        return [json.loads(x) for x in raw.split("\n")[:-1]]

    def test_predictions_contract_and_extraction(self):
        res = self.run_script()
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(os.listdir(self.out), ["predictions.jsonl"])
        raw = (self.out / "predictions.jsonl").read_text(encoding="utf-8")
        docs = self.predictions()
        self.assertEqual([(d["seed"], d["item_id"]) for d in docs],
                         [(11, 0), (11, 1), (11, 2), (12, 0), (12, 1), (12, 2)])
        self.assertTrue(all(_canonical(d) == x + "\n" for d, x in zip(docs, raw.split("\n"))))
        prompts = [e["messages"][0]["content"] for e in self.events("chat_template")]
        for d in docs:
            templated = "<|user|>" + prompts[d["item_id"]] + "<|assistant|>"
            self.assertEqual(d["prediction"], f"ans{len(templated) % 7}")          # the text in the tag, no more
        self.assertNotIn("thinking", raw)
        self.assertEqual(len(read_predictions(self.out, 3, [11, 12])), 6)

    def test_extraction_table(self):
        """Review focus: several blocks, none, unterminated, nested, huge, lone surrogate."""
        cases = ["a <answer>x</answer> b <answer> y </answer>", "no tag at all", "<answer>never closed",
                 "<answer>a<answer>b</answer>", "<answer>" + "z" * 200_000 + "</answer>", "<answer>\ud800</answer>",
                 "<think><answer>t</answer></think>"]
        want = ["y", "", "", "b", "z" * 200_000, "", "t"]
        self.run_script(seeds=(11,), extra_env=self.canned(cases))
        # three items only: run the table through three calls so every case is exercised
        got = [d["prediction"] for d in self.predictions()]
        self.assertEqual(got, want[:3])
        for lo in (3, 6):
            for f in self.out.iterdir():
                f.unlink()
            self.run_script(seeds=(11,), extra_env=self.canned(cases[lo:] + cases[:lo]))
            self.assertEqual([d["prediction"] for d in self.predictions()], (want[lo:] + want[:lo])[:3])

    def test_the_raw_completion_is_never_written(self):
        secret = "SECRET-REASONING-0xBEEF"
        res = self.run_script(extra_env=self.canned([f"{secret} <answer>ok</answer>"]))
        self.assertEqual(res.returncode, 0, res.stderr)
        for path in self.tmp.rglob("*"):
            if path.is_file() and path not in (self.record, self.tmp / "completions.json"):
                self.assertNotIn(secret, path.read_text(encoding="utf-8", errors="replace"), str(path))
        self.assertNotIn(secret, res.stdout + res.stderr)

    def test_engine_and_sampling_args(self):
        res = self.run_script()
        self.assertEqual(res.returncode, 0, res.stderr)
        [llm] = self.events("llm")
        self.assertEqual(llm["model"], str(self.model))
        self.assertEqual(llm["kwargs"], {"dtype": "bfloat16", "generation_config": "vllm", "max_model_len": 2048,
                                         "gpu_memory_utilization": 0.85, "enforce_eager": True, "seed": 0})
        gens = self.events("generate")
        self.assertEqual([g["n"] for g in gens], [3, 3])
        self.assertEqual([g["sampling"] for g in gens],
                         [{"temperature": 0.7, "top_p": 1.0, "max_tokens": 1024, "seed": s} for s in (11, 12)])

    def test_thinking_off_and_prompt(self):
        res = self.run_script()
        self.assertEqual(res.returncode, 0, res.stderr)
        calls = self.events("chat_template")
        self.assertEqual(len(calls), 3)
        for call, text in zip(calls, INPUTS):
            self.assertEqual(call["kwargs"], {"tokenize": False, "add_generation_prompt": True,
                                              "enable_thinking": False})
            [msg] = call["messages"]
            self.assertEqual((msg["role"], msg["content"]), ("user", PROMPT.format(text)))

    def test_env_set_before_import(self):
        res = self.run_script()
        self.assertEqual(res.returncode, 0, res.stderr)
        [imp] = self.events("import")
        self.assertEqual(imp["env"], {
            "VLLM_CACHE_ROOT": "/tmp/cache/vllm", "TRITON_CACHE_DIR": "/tmp/cache/triton",
            "TORCHINDUCTOR_CACHE_DIR": "/tmp/cache/inductor", "XDG_CACHE_HOME": "/tmp/cache",
            "HF_HOME": "/tmp/cache/hf", "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_WORKER_MULTIPROC_METHOD": "spawn"})

    def test_greedy_ignores_the_seed_and_decodes_one_request_at_a_time(self):
        res = self.run_script(sampler=GREEDY, seeds=(11, 987654))
        self.assertEqual(res.returncode, 0, res.stderr)
        [llm] = self.events("llm")
        self.assertEqual(llm["kwargs"]["enable_prefix_caching"], False)
        self.assertEqual(llm["kwargs"]["max_num_seqs"], 1)
        for gen in self.events("generate"):
            self.assertEqual(gen["sampling"], {"temperature": 0.0, "top_p": 1.0, "max_tokens": 1024, "seed": None})
        self.assertEqual([d["seed"] for d in self.predictions()], [11] * 3 + [987654] * 3)

    def test_sampled_engine_args_have_no_greedy_extras(self):
        self.run_script()
        [llm] = self.events("llm")
        self.assertNotIn("enable_prefix_caching", llm["kwargs"])
        self.assertNotIn("max_num_seqs", llm["kwargs"])

    def test_bad_samplers_refused_before_vllm_is_imported(self):
        bad = [dict(GREEDY, temperature=0.3), dict(GREEDY, top_p=0.9), dict(GREEDY, decoding="beam"),
               dict(SAMPLER, decoding="greedy"), dict(GREEDY, temperature=True), dict(SAMPLER, temperature=0),
               dict(SAMPLER, top_k=20), dict(SAMPLER, enable_thinking=True),
               {k: v for k, v in SAMPLER.items() if k != "enable_thinking"},
               {k: v for k, v in SAMPLER.items() if k != "temperature"}, dict(SAMPLER, max_new_tokens="1024"), "vllm"]
        for sampler in bad:
            with self.subTest(sampler=sampler):
                self.record.unlink(missing_ok=True)
                res = self.run_script(sampler=sampler)
                self.assertEqual(res.returncode, 2)
                self.assertIn("sampler", res.stderr)
                self.assertEqual(os.listdir(self.out), [])
                self.assertEqual(self.events("import"), [])
        for seeds in ([True], ["11"], [1.5]):
            with self.subTest(seeds=seeds):
                res = self.run_script(seeds=seeds)
                self.assertEqual(res.returncode, 2)
                self.assertIn("seed", res.stderr)
                self.assertEqual(os.listdir(self.out), [])

    def test_exits_without_engine_teardown(self):
        res = self.run_script(extra_env={"FAKEVLLM_EXIT_HANG_S": "600"}, timeout=30)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(self.events("atexit"), [])
        self.assertTrue((self.out / "predictions.jsonl").read_bytes().endswith(b"\n"))

    def test_error_exit_codes_kept(self):
        res = self.run_script(extra_env={"FAKEVLLM_SHORT": "1"})
        self.assertEqual(res.returncode, 1)
        self.assertIn("vLLM returned 2 outputs for 3 prompts", res.stderr)
        self.assertEqual(os.listdir(self.out), [])

    def test_stdlib_only(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                self.assertEqual(n.level, 0)
                mods.add(n.module.split(".")[0])
        self.assertIn("vllm", mods)
        self.assertLessEqual(mods - {"__future__", "vllm"}, set(sys.stdlib_module_names))


if __name__ == "__main__":
    unittest.main()
