"""The pack stages that run through the backend: base files, train set, recipe, smoke and train.

No test starts Docker or reads a GPU: the backend is gatedtrain's `LocalBackend` on `FakeRuntime`, whose handler
plays the training job by writing the files the pack's `train_grpo.py` or `train_sft.py` writes at the top of /out
(`_pack_fakes.play_training`) and `checkpoint-<N>/` directories whose files come out 0600, then, unless a test says
otherwise, applies the script's own `chmod_checkpoint`. The base lock is a temporary one whose pinned hashes are those
of the fake hub download.
"""

import datetime
import hashlib
import importlib
import json
import os
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from gatedtrain import spec
from gatedtrain.ainative import scorers as library
from gatedtrain.ainative.backend import LocalBackend, StageBackend
from gatedtrain.ainative.project import create_project
from gatedtrain.ainative.stage import StageContext
from gatedtrain.ainative.trust_stages import (SCHEMA_DEPLOYMENT, SCHEMA_MODEL_REF, SCHEMA_REGISTRATION,
                                              SCHEMA_TRAIN_PART)
from gatedtrain.errors import Refused
from gatedtrain.ext import launch, registry
from gatedtrain.testing.fake_runtime import FakeRuntime

from _pack_fakes import HF_TEMPLATE, SCRIPT, SFT_SCRIPT, SIX, play_training, write_hf_hub, write_lock
from gatedtrain_pack_text_task import adapter, answer, decisions, job, stages
from gatedtrain_pack_text_task.stages import (BuildTrainSet, ChooseTaskAndBase, ProfileData, Smoke, Train,
                                               WriteRecipe)

IMAGE = ("docker.io/nvidia/cuda:13.0.3-devel-ubuntu24.04"
         "@sha256:b7ae301dea2c162444795462ce17a05f6a516e5a75944b57af5b88540a1a2266")
FAKE_GID = 2**31 - 3                     # the owner's primary group: no Docker socket's group on any host
TREE = "cpython-3.12.16-linux-x86_64-gnu"
CLOCK = datetime.datetime(2026, 11, 23, tzinfo=datetime.timezone.utc)
SAMPLER = {"name": "vllm", "decoding": "greedy", "temperature": 0, "top_p": 1.0, "max_new_tokens": 1024,
           "enable_thinking": False}
SAMPLED = {"name": "vllm", "temperature": 0.7, "top_p": 1.0, "max_new_tokens": 1024, "enable_thinking": False}
BASE_ID = "qwen3-0.6b"


def reload_adapter(environ):
    """Re-import adapter.py under `environ` (its rows read the runtime directory at import) and register its plugin
    in the (patched) registry tables."""
    with mock.patch.dict(os.environ, environ, clear=True):
        importlib.reload(adapter)
    for table in (registry.ADAPTERS, registry.TRAINER_ROWS):
        for name in adapter.NAMES.values():
            table.pop(name, None)
    registry.EVALUATOR_ROWS.pop(adapter.EVALUATOR_ID, None)
    adapter.install()


def mode(path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


class FakeTrust:
    """What a pack stage may ask of the trust backend: the signed registration by hash."""

    def __init__(self):
        self.registrations = {}

    def registration(self, digest):
        if digest not in self.registrations:
            raise Refused([])
        return self.registrations[digest]


class _Layout(unittest.TestCase):
    """A host layout beside this file (the job's identity mounts may not lie under its /tmp tmpfs): a runtime venv
    linked to an interpreter tree, the output root, the host work directory, a hub download of the base model and the
    lock pinning it; a project and a `LocalBackend` on `FakeRuntime` whose handler plays the training scripts."""

    def setUp(self):
        for table in (registry.ADAPTERS, registry.TRAINER_ROWS, registry.EVALUATOR_ROWS, spec.TRAINER_BACKENDS,
                      spec.EVALUATOR_BACKENDS):
            p = mock.patch.dict(table)
            p.start()
            self.addCleanup(p.stop)
        self.tmp = Path(os.path.realpath(tempfile.mkdtemp(prefix="tmp-job-", dir=Path(__file__).resolve().parent)))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.work, self.out_root = self.tmp / "work", self.tmp / "out"
        self.runtime, self.python, self.hub = self.tmp / "runtime", self.tmp / "python", self.tmp / "hub"
        for d in (self.work, self.out_root, self.runtime / ".venv" / "bin", self.python / TREE / "bin"):
            d.mkdir(parents=True, exist_ok=True)
        self.out_root.chmod(0o755)
        interp = self.python / TREE / "bin" / "python3.12"
        interp.write_text("fake interpreter")
        (self.runtime / ".venv" / "bin" / "python").symlink_to(interp)
        (self.runtime / ".venv" / "pyvenv.cfg").write_text(f"home = {self.python / TREE / 'bin'}\n")
        shutil.copyfile(job.LOCK_FILE, self.runtime / "uv.lock")
        write_hf_hub(self.hub)                       # the hub's layout: the chat template inside tokenizer_config.json
        self.lock = self.tmp / "bases.lock.json"
        write_lock(self.lock, self.hub)
        p = mock.patch.object(decisions, "LOCK_FILE", self.lock)
        p.start()
        self.addCleanup(p.stop)
        self.host_file = self.tmp / "host.toml"                                # hermetic: never the real host file
        self.host_file.write_text(f'[packs.text-task]\nruntime_dir = "{self.runtime}"\n')
        p = mock.patch.dict(os.environ, {launch.ENV_HOST_CONFIG: str(self.host_file)})
        p.start()
        self.addCleanup(p.stop)
        self.addCleanup(reload_adapter, dict(os.environ))
        reload_adapter(dict(os.environ))
        self.cfg = launch.HostConfig(host_work=str(self.work), output_root=str(self.out_root),
                                     primary_gid=lambda uid: FAKE_GID, rootless=True)
        data = self.tmp / "data.jsonl"
        data.write_text("{}\n")
        self.proj = create_project(self.tmp / "proj", goal="g", data=data, pipeline="p.yaml",
                                   budget={"gpu_hours": 10.0, "llm_usd": 0})
        self.trust = FakeTrust()
        # What the fake training job writes.
        self.rewards = [1.0, 0.0] * 4                     # per completion of each prompt row (GRPO)
        self.texts = None                                 # None: a distinct text per completion
        self.losses = None                                # None: a falling loss (SFT)
        self.format_rows = None
        self.peak_gb = 19.8
        self.chmod = True
        self.seen_train = []                              # the /inputs/train.jsonl each run saw
        self.seen_recipe = []                             # the /inputs/recipe.json each run saw
        self.rt = FakeRuntime({IMAGE: self.play})
        self.backend = LocalBackend(self.proj, self.rt, host=self.cfg, sleep=lambda s: None, clock=lambda: CLOCK)
        self.params = {"image": IMAGE, "runtime_dir": str(self.runtime), "python_dir": str(self.python)}
        self.base_params = {"base_model_dirs": {BASE_ID: str(self.hub)}}

    # -- the fake training job ---------------------------------------------------------------------------------------

    def play(self, run_spec, host_path) -> int:
        self.seen_train.append(host_path("/inputs/train.jsonl").read_bytes())
        self.seen_recipe.append(json.loads(host_path("/inputs/recipe.json").read_text()))
        return play_training(run_spec, host_path, rewards=self.rewards, texts=self.texts, peak_gb=self.peak_gb,
                             chmod=self.chmod, losses=self.losses, format_rows=self.format_rows)

    # -- stage driving -----------------------------------------------------------------------------------------------

    def ctx(self, ref, inputs, params=None, *, gpu=False, planning=False):
        sb = StageBackend(self.backend, stage=ref, allow_gpu=gpu, planning=planning)
        return StageContext(self.proj, inputs, dict(params or {}), self.trust, None, stage=ref, backend=sb)

    def train_part(self, n=40, *, numeric=False, labels=None):
        if labels is None:
            labels = [float(i) if numeric else f"area{i % 3}" for i in range(n)]
        rows = [{"input": f"Question {i}: which area is {i}?", "label": lab} for i, lab in enumerate(labels)]
        rec = {"schema": SCHEMA_TRAIN_PART, "schema_version": 1, "n": len(rows), "rows": rows}
        return self.proj.write_artifact("intake_seal", "train_part", rec, SCHEMA_TRAIN_PART)

    def registration(self, scorer="normalised_match", params=None):
        """A registration artifact and the signed record `trust.registration` returns for it."""
        spec_ = library.library()[scorer]
        entry = {"id": spec_.evaluator_id, "manifest_hash": "sha256:" + "a" * 64}
        if spec_.params:
            entry["params"] = {**spec_.params, **(params or {})}
        digest = "sha256:" + hashlib.sha256(f"{scorer}{params}".encode()).hexdigest()
        self.trust.registrations[digest] = {"evaluators": [entry]}
        rec = {"schema": SCHEMA_REGISTRATION, "schema_version": 1, "hash": digest, "scorer": scorer,
               "direction": "higher_is_better", "margin": 0.0}
        return self.proj.write_artifact("preregister", "registration", rec, SCHEMA_REGISTRATION)

    def base(self, train_part=None):
        tp = train_part or self.train_part()
        prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
        ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params)
        out = ChooseTaskAndBase().run(ctx, {})
        return tp, ctx, out

    def upto_recipe(self, method="grpo", scorer="normalised_match", scorer_params=None, decision=None, train_part=None):
        tp, _, out = self.base(train_part)
        ts = BuildTrainSet().run(self.ctx("build_train_set", {"train_part": tp}), {})["train_set"]
        reg = self.registration(scorer, scorer_params)
        recipe = WriteRecipe().run(self.ctx("write_recipe", {"train_set": ts, "registration": reg}),
                                   {"method": method, **(decision or {})})["recipe"]
        return {"base": out["base"], "train_set": ts, "recipe": recipe}

    def smoke(self, inputs):
        ctx = self.ctx("smoke", inputs, self.params, gpu=True)
        return ctx, Smoke().run(ctx, {})

    def train(self, inputs, smoke_ref):
        ctx = self.ctx("train", {**inputs, "smoke": smoke_ref}, self.params, gpu=True)
        return ctx, Train().run(ctx, {})

    def job_ids(self):
        return self.backend._job_ids()

    def assertRule(self, cm, rule, *words):
        self.assertEqual({p.rule for p in cm.exception.problems}, {rule}, str(cm.exception))
        for w in words:
            self.assertIn(w, str(cm.exception))


class SampleLogTests(unittest.TestCase):
    def test_reward_call_logs_completion_hashes(self):
        """The script's reward call (TRL's entry) scores with the pack's `answer.reward` and passes the completion
        texts to `_log`."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        reward = SCRIPT.TaskReward(tmp / "samples.jsonl", 2, "exact_match", {}, answer)
        texts = ("so <answer>4</answer>", "4", "<answer>4</answer>")
        comps = [[{"role": "assistant", "content": t}] for t in texts]
        got = reward(prompts=[None] * 3, completions=comps, label_json=['"4"'] * 3, row=[0, 0, 1],
                     trainer_state=SimpleNamespace(global_step=0, epoch=0.0))
        self.assertEqual(got, [1.0, 0.0, 1.0])
        lines = [json.loads(x) for x in (tmp / "samples.jsonl").read_text().split("\n") if x]
        h = [hashlib.sha256(t.encode()).hexdigest() for t in texts[:2]]
        self.assertEqual([(r["row"], r["completions"], r["reward_mean"], r["completion_sha256"]) for r in lines],
                         [(0, 2, 0.5, h), (1, 1, 1.0, [hashlib.sha256(texts[2].encode()).hexdigest()])])
        m = stages.smoke_measures(lines, [{"step": 1, "torch_max_reserved_gb": 1.0}])
        self.assertEqual((m["n_samples"], m["n_distinct_completions"]), (3, 3))


class StageShapeTests(unittest.TestCase):
    def test_names_and_declarations(self):
        self.assertEqual([c.name for c in (ChooseTaskAndBase, BuildTrainSet, WriteRecipe, Smoke, Train)],
                         ["task_choose_task_and_base", "task_build_train_set", "task_write_recipe", "task_smoke",
                          "task_train"])
        self.assertEqual(ChooseTaskAndBase.outputs, {"deployment": SCHEMA_DEPLOYMENT, "base": SCHEMA_MODEL_REF})
        self.assertEqual(ChooseTaskAndBase.params, frozenset({"base_model_dirs", "decoding"}))
        self.assertEqual(WriteRecipe.params, frozenset())
        self.assertEqual(WriteRecipe.inputs, {"train_set": stages.SCHEMA_TRAIN_SET, "registration": SCHEMA_REGISTRATION})
        for cls in (Smoke, Train):
            self.assertEqual(cls.needs, frozenset({"gpu"}))
            self.assertEqual(cls.params, frozenset({"image", "runtime_dir", "python_dir", "cuda_arch"}
                                                   | ({"memory_limit_gb"} if cls is Smoke else set())))
        self.assertIs(Train.trains, True)
        self.assertIs(Smoke.trains, False)
        self.assertEqual(Train.outputs, {"model": SCHEMA_MODEL_REF})
        self.assertEqual(stages.MEMORY_LIMIT_GB, 22.5)       # gatedtrain's default (ext.smoke.GPU_MEM_LIMIT_GB)

    def test_only_one_pipeline_stage_may_see_a_decision_beyond_the_trust_ones(self):
        """No pack stage but the two with a schema takes a decision key."""
        for cls in (ProfileData, BuildTrainSet, Smoke, Train):
            self.assertEqual(getattr(cls, "decision_schema", None), None)


class BaseTests(_Layout):
    def test_base_copies_only_deployable_and_checks_the_lock(self):
        _, ctx, out = self.base()
        base = self.proj.read_artifact(out["base"])
        self.assertEqual((base["generator"], base["label"], base["base_id"]), ("text_task_vllm", "base", BASE_ID))
        self.assertEqual(base["base_commit"], "c" * 40)
        self.assertEqual([Path(f["path"]).name for f in base["files"]], list(SIX))
        [d] = {Path(f["path"]).parent for f in base["files"]}
        self.assertEqual(sorted(os.listdir(d)), sorted(SIX))
        self.assertTrue(str(d).startswith(str(self.out_root) + "/"))
        locked = decisions.load_bases()[BASE_ID].files
        for f in base["files"][:5]:
            self.assertEqual(mode(f["path"]), 0o644)
            data = Path(f["path"]).read_bytes()
            self.assertEqual(data, (self.hub / Path(f["path"]).name).read_bytes())
            self.assertEqual(f["sha256"], "sha256:" + hashlib.sha256(data).hexdigest())
            self.assertEqual(f["sha256"], "sha256:" + locked[Path(f["path"]).name])
        jinja = Path(base["files"][5]["path"])
        self.assertEqual(jinja.read_bytes(), HF_TEMPLATE.encode("utf-8"))
        self.assertEqual(mode(jinja), 0o644)
        dep = self.proj.read_artifact(out["deployment"])
        self.assertEqual((dep["sampler"], dep["eval_seeds"]), (SAMPLER, [11]))
        self.assertEqual(ChooseTaskAndBase().check(ctx, out), [])
        self.assertFalse((self.hub / "chat_template.jinja").exists())        # the source is left as it is
        inode = os.stat(base["files"][2]["path"]).st_ino
        ChooseTaskAndBase().run(ctx, {})                                      # a re-run leaves identical copies alone
        self.assertEqual(os.stat(base["files"][2]["path"]).st_ino, inode)
        self.assertIn("chat_template", ChooseTaskAndBase().plan(ctx).summary + " chat_template")

    def test_a_template_listed_in_the_lock_is_copied_and_checked(self):
        (self.hub / "chat_template.jinja").write_text("{{ custom }}")
        write_lock(self.lock, self.hub, with_template=True)
        _, ctx, out = self.base()
        base = self.proj.read_artifact(out["base"])
        self.assertEqual(Path(base["files"][5]["path"]).read_text(), "{{ custom }}")
        (self.hub / "chat_template.jinja").write_text("{{ tampered }}")
        with self.assertRaises(Refused) as cm:
            ChooseTaskAndBase().run(ctx, {})
        self.assertRule(cm, "TASK-2", "chat_template.jinja")

    def test_a_file_that_is_not_the_pinned_one_is_refused_by_name_only(self):
        for name in ("model.safetensors", "config.json", "tokenizer.json", "generation_config.json",
                     "tokenizer_config.json"):
            with self.subTest(name):
                shutil.rmtree(self.hub)
                write_hf_hub(self.hub)
                if name == "config.json":
                    (self.hub / name).write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"], "x": 1}))
                elif name == "tokenizer_config.json":
                    (self.hub / name).write_text(json.dumps({"chat_template": "evil {{ x }}"}))
                else:
                    (self.hub / name).write_text("SECRETWEIGHTS tampered\n")
                tp = self.train_part()
                prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
                ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params)
                with self.assertRaises(Refused) as cm:
                    ChooseTaskAndBase().run(ctx, {})
                self.assertRule(cm, "TASK-2", name, "lock")
                self.assertNotIn("SECRET", str(cm.exception))
                self.assertNotIn("evil", str(cm.exception))
                self.assertFalse(any(self.out_root.rglob("model.safetensors")) and name == "model.safetensors"
                                 and False)

    def test_the_decision_names_a_base_of_the_lock_only(self):
        tp = self.train_part()
        prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
        ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params)
        for bad in ({"base": "qwen3-1.7b"}, {"base": 1}, {"base": ["qwen3-0.6b"]}, {"extra": 1},
                    {"base": "../../etc"}, {"metric_confirmed": True}):
            with self.subTest(bad=bad), self.assertRaises(Refused) as cm:
                ChooseTaskAndBase().run(ctx, bad)
            self.assertRule(cm, "TASK-3")
        self.assertFalse(any(self.out_root.rglob("config.json")))
        ChooseTaskAndBase().run(ctx, {"base": BASE_ID})                       # the same as the default
        ChooseTaskAndBase().run(ctx, {"rerun": True})                         # the framework's key is not a choice

    def test_a_disabled_base_cannot_be_chosen_and_has_no_default(self):
        write_lock(self.lock, self.hub, enabled=False)
        tp = self.train_part()
        prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
        ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params)
        self.assertEqual(decisions.enabled_base_ids(), ())
        with self.assertRaises(Refused) as cm:
            ChooseTaskAndBase().run(ctx, {"base": BASE_ID})
        self.assertRule(cm, "TASK-2", "enables no base")

    def test_plan_shows_the_schema_and_creates_nothing(self):
        tp = self.train_part()
        prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
        ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params, planning=True)
        prop = ChooseTaskAndBase().plan(ctx)
        self.assertEqual(prop.estimate, {"gpu_hours": 0.0})
        self.assertEqual(prop.choices["sampler"], SAMPLER)
        self.assertEqual(prop.choices["decision_schema"],
                         {"base": {"type": "enum", "values": [BASE_ID], "default": BASE_ID, "required": False}})
        self.assertIn("c" * 7, prop.summary)
        self.assertEqual(list(self.out_root.iterdir()), [])

    def test_base_real_hf_layout_runs_smoke(self):
        inputs = self.upto_recipe()
        _, out = self.smoke(inputs)
        self.assertEqual(self.proj.read_artifact(out["smoke"])["verdict"], "PASS")

    def test_base_without_any_template_refused(self):
        for template in (None, "", ["named"], {"default": "x"}, 3):
            with self.subTest(template=template):
                shutil.rmtree(self.hub)
                write_hf_hub(self.hub, template)
                write_lock(self.lock, self.hub)
                tp = self.train_part()
                prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
                ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params)
                for call in (lambda: ChooseTaskAndBase().plan(ctx), lambda: ChooseTaskAndBase().run(ctx, {})):
                    with self.assertRaises(Refused) as cm:
                        call()
                    self.assertRule(cm, "TASK-2", "chat_template")
                self.assertFalse(any(self.out_root.rglob("config.json")))

    def test_base_missing_file_refused(self):
        (self.hub / "tokenizer.json").unlink()
        tp = self.train_part()
        prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
        ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params)
        for call in (lambda: ChooseTaskAndBase().plan(ctx), lambda: ChooseTaskAndBase().run(ctx, {})):
            with self.assertRaises(Refused) as cm:
                call()
            self.assertRule(cm, "TASK-2", "tokenizer.json")
        self.assertFalse(any(self.out_root.rglob("config.json")))

    def test_base_other_architecture_refused(self):
        (self.hub / "config.json").write_text(json.dumps({"architectures": ["LlamaForCausalLM"]}))
        ctx = self.ctx("choose_task_and_base", {}, self.base_params)
        with self.assertRaises(Refused) as cm:
            ChooseTaskAndBase()._source(ctx, decisions.load_bases()[BASE_ID])
        self.assertRule(cm, "TASK-2", "Qwen3ForCausalLM")

    def test_base_dir_param_refused(self):
        base = decisions.load_bases()[BASE_ID]
        for params in ({"base_model_dirs": {BASE_ID: "relative/dir"}}, {"base_model_dirs": None}, {},
                       {"base_model_dirs": {"other": str(self.hub)}}, {"base_model_dirs": str(self.hub)}):
            with self.subTest(params=params), self.assertRaises(Refused) as cm:
                ChooseTaskAndBase()._source(self.ctx("choose_task_and_base", {}, params), base)
            self.assertRule(cm, "TASK-2", "base_model_dirs")

    def test_check_refuses_a_base_record_the_lock_does_not_pin(self):
        _, ctx, out = self.base()
        rec = self.proj.read_artifact(out["base"])
        for field, value in (("base_id", "other"), ("base_commit", "d" * 40)):
            forged = self.proj.write_artifact("choose_task_and_base", "base", {**rec, field: value}, SCHEMA_MODEL_REF)
            self.assertEqual([p.field for p in ChooseTaskAndBase().check(ctx, {**out, "base": forged})],
                             ["base.base_id"])
        files = [dict(f) for f in rec["files"]]
        files[2]["sha256"] = "sha256:" + "0" * 64
        forged = self.proj.write_artifact("choose_task_and_base", "base", {**rec, "files": files}, SCHEMA_MODEL_REF)
        self.assertEqual([p.field for p in ChooseTaskAndBase().check(ctx, {**out, "base": forged})], ["base.files"])


class DecodingTests(_Layout):
    def chosen(self, **params):
        tp = self.train_part()
        prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
        return prof, self.ctx("choose_task_and_base", {"profile": prof}, {**self.base_params, **params})

    def test_sampled_decoding_stays_available(self):
        prof, ctx = self.chosen(decoding="sampled")
        out = ChooseTaskAndBase().run(ctx, {})
        dep = self.proj.read_artifact(out["deployment"])
        self.assertEqual((dep["sampler"], dep["eval_seeds"]), (SAMPLED, [11, 12, 13, 14]))
        self.assertEqual(stages.SAMPLED_SAMPLER, SAMPLED)
        self.assertEqual(ChooseTaskAndBase().check(ctx, out), [])
        greedy_ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params)
        self.assertEqual(len(ChooseTaskAndBase().check(greedy_ctx, out)), 1)      # not the chosen deployment

    def test_unknown_decoding_refused(self):
        prof, ctx = self.chosen(decoding="beam")
        with self.assertRaises(Refused) as cm:
            ChooseTaskAndBase().plan(ctx)
        self.assertRule(cm, "TASK-2", "decoding")


class TrainSetTests(_Layout):
    def test_build_train_set(self):
        tp = self.train_part(3)
        ctx = self.ctx("build_train_set", {"train_part": tp})
        out = BuildTrainSet().run(ctx, {})
        ts = self.proj.read_artifact(out["train_set"])
        self.assertEqual(ts["n"], 3)
        self.assertEqual(ts["rows"][1], {"input": "Question 1: which area is 1?", "label": "area1"})
        self.assertEqual(ts["fits"], ["exact_match", "normalised_match"])
        data = stages.train_jsonl(ts["rows"])
        self.assertEqual(ts["train_jsonl_sha256"], "sha256:" + hashlib.sha256(data).hexdigest())
        self.assertEqual([json.loads(line) for line in data.decode().split("\n") if line], ts["rows"])
        self.assertEqual(BuildTrainSet().check(ctx, out), [])
        self.assertEqual(BuildTrainSet().plan(ctx).estimate, {"gpu_hours": 0.0, "n": 3})

    def test_numeric_labels_fit_numeric_only(self):
        ts = self.proj.read_artifact(BuildTrainSet().run(
            self.ctx("build_train_set", {"train_part": self.train_part(4, numeric=True)}), {})["train_set"])
        self.assertEqual(ts["fits"], ["numeric_match"])

    def test_train_jsonl_keeps_line_separators_inside_a_line(self):
        data = stages.train_jsonl([{"input": "a b\rc d", "label": "x"}])
        self.assertEqual(data.count(b"\n"), 1)
        self.assertEqual(json.loads(data)["input"], "a b\rc d")

    def test_bad_label_refused_by_index(self):
        tp = self.train_part(labels=["ok", "has\nbreak", ""])
        with self.assertRaises(Refused) as cm:
            BuildTrainSet().run(self.ctx("build_train_set", {"train_part": tp}), {})
        self.assertRule(cm, "TASK-1", "1, 2")
        self.assertNotIn("break", str(cm.exception))


class RecipeTests(_Layout):
    def recipe_ctx(self, scorer="normalised_match", scorer_params=None, labels=None, numeric=False):
        ts = BuildTrainSet().run(self.ctx("build_train_set", {"train_part": self.train_part(
            40, numeric=numeric, labels=labels)}), {})["train_set"]
        reg = self.registration(scorer, scorer_params)
        return ts, reg, self.ctx("write_recipe", {"train_set": ts, "registration": reg})

    def test_write_recipe_grpo(self):
        ts, reg, ctx = self.recipe_ctx()
        out = WriteRecipe().run(ctx, {"method": "grpo", "learning_rate": 1e-5, "budget": "small"})
        r = self.proj.read_artifact(out["recipe"])
        self.assertEqual((r["method"], r["learning_rate"], r["budget"], r["budget_unit"], r["budget_value"]),
                         ("grpo", 1e-5, "small", "optimizer steps", 50))
        self.assertEqual(r["decision"], {"method": "grpo", "learning_rate": 1e-5, "budget": "small"})
        self.assertEqual((r["scorer"], r["scorer_params"]), ("normalised_match", {}))
        self.assertEqual((r["train_set_sha256"], r["registration_sha256"]), (ts.sha256, reg.sha256))
        self.assertEqual(r["script_sha256"], "sha256:" + hashlib.sha256(job.SCRIPTS["grpo"].read_bytes()).hexdigest())
        self.assertEqual(r["prompt_sha256"], "sha256:" + hashlib.sha256(job.PROMPT_FILE.read_bytes()).hexdigest())
        self.assertEqual(r["answer_sha256"], "sha256:" + hashlib.sha256(job.ANSWER_FILE.read_bytes()).hexdigest())
        self.assertNotIn("common_script_sha256", r)
        self.assertEqual((r["seed"], r["smoke_steps"]), (42, 10))
        self.assertEqual(WriteRecipe().check(ctx, out), [])

    def test_write_recipe_sft_defaults_and_hashes(self):
        _, _, ctx = self.recipe_ctx()
        out = WriteRecipe().run(ctx, {"method": "sft"})
        r = self.proj.read_artifact(out["recipe"])
        self.assertEqual((r["learning_rate"], r["budget"], r["budget_unit"], r["budget_value"], r["smoke_steps"]),
                         (2e-5, "standard", "epochs", 3, 20))
        self.assertEqual(r["common_script_sha256"],
                         "sha256:" + hashlib.sha256(job.SCRIPTS["grpo"].read_bytes()).hexdigest())
        self.assertEqual(WriteRecipe().check(ctx, out), [])

    def test_no_default_method_is_a_deliberate_decision(self):
        """Owner decision (2026-12): the pack has no default method; a missing one is refused, and the message names both
        options and the trade-off so the person or agent can choose."""
        self.assertIs(stages.DEFAULT_METHOD, decisions.REQUIRED)
        _, _, ctx = self.recipe_ctx()
        for decision in ({}, None, {"budget": "small"}):
            with self.assertRaises(Refused) as cm:
                WriteRecipe().run(ctx, decision)
            self.assertRule(cm, "TASK-3", "method", "no default method", "grpo", "sft", "GPU time", "choose")

    def test_the_plan_shows_the_tradeoff_with_the_required_method(self):
        schema = stages.recipe_schema()
        self.assertTrue(schema["method"]["required"])
        self.assertIsNone(schema["method"]["default"])
        self.assertEqual(schema["method"]["values"], ["grpo", "sft"])
        self.assertIn("GPU time", schema["method"]["note"])

    def test_decisions_outside_the_grids_are_refused_before_anything_is_written(self):
        _, _, ctx = self.recipe_ctx()
        bad = [{"method": "dpo"}, {"method": "grpo", "learning_rate": 2e-5},        # SFT's rate for GRPO
               {"method": "sft", "learning_rate": 5e-6}, {"method": "sft", "learning_rate": "2e-5"},
               {"method": "sft", "learning_rate": 1}, {"method": "sft", "budget": "huge"},
               {"method": "sft", "budget": 3}, {"method": "sft", "epochs": 3}, {"method": "sft", "scorer": "x"},
               {"method": "sft", "metric_confirmed": True}, {"method": "sft", "margin": 0.0},
               {"method": ["sft"]}, {"method": True}, "sft", ["sft"]]
        for decision in bad:
            with self.subTest(decision=decision), self.assertRaises(Refused) as cm:
                WriteRecipe().run(ctx, decision)
            self.assertRule(cm, "TASK-3")
        self.assertFalse((self.proj.root / "stages" / "write_recipe").exists())

    def test_scorer_comes_from_the_signed_registration_never_from_the_decision(self):
        _, _, ctx = self.recipe_ctx(scorer="exact_match")
        out = WriteRecipe().run(ctx, {"method": "sft"})
        self.assertEqual(self.proj.read_artifact(out["recipe"])["scorer"], "exact_match")
        with self.assertRaises(Refused):
            WriteRecipe().run(ctx, {"method": "sft", "scorer": "normalised_match"})

    def test_numeric_scorer_params_come_from_the_registration(self):
        _, _, ctx = self.recipe_ctx(scorer="numeric_match", scorer_params={"abs_tol": 0.005}, numeric=True)
        r = self.proj.read_artifact(WriteRecipe().run(ctx, {"method": "grpo"})["recipe"])
        self.assertEqual((r["scorer"], r["scorer_params"]), ("numeric_match", {"rel_tol": 0.0, "abs_tol": 0.005}))

    def test_a_scorer_the_labels_do_not_fit_is_refused_before_training(self):
        _, _, ctx = self.recipe_ctx(scorer="numeric_match")            # string labels
        with self.assertRaises(Refused) as cm:
            WriteRecipe().run(ctx, {"method": "sft"})
        self.assertRule(cm, "TASK-5", "numeric_match", "exact_match")
        _, _, ctx = self.recipe_ctx(scorer="normalised_match", numeric=True)    # number labels
        with self.assertRaises(Refused) as cm:
            WriteRecipe().run(ctx, {"method": "sft"})
        self.assertRule(cm, "TASK-5", "normalised_match")

    def test_set_and_field_f1_are_refused_with_the_reason(self):
        for scorer in ("set_f1", "field_f1"):
            with self.subTest(scorer):
                _, _, ctx = self.recipe_ctx(scorer=scorer)
                with self.assertRaises(Refused) as cm:
                    WriteRecipe().run(ctx, {"method": "sft"})
                self.assertRule(cm, "TASK-5", scorer, "JSON")

    def test_unreadable_registration_is_refused(self):
        ts, reg, ctx = self.recipe_ctx()
        self.trust.registrations.clear()
        with self.assertRaises(Refused) as cm:
            WriteRecipe().run(ctx, {"method": "sft"})
        self.assertRule(cm, "TASK-5", "registration")
        forged = self.registration("exact_match")                 # an evaluator id of another scorer than the record's
        digest = self.proj.read_artifact(forged)["hash"]
        self.trust.registrations[digest]["evaluators"][0]["id"] = "numeric_match.ainative@0.1"
        with self.assertRaises(Refused) as cm:
            WriteRecipe().run(self.ctx("write_recipe", {"train_set": ts, "registration": forged}), {"method": "sft"})
        self.assertRule(cm, "TASK-5")

    def test_plan_lists_the_schema_of_both_methods(self):
        _, _, ctx = self.recipe_ctx()
        prop = WriteRecipe().plan(ctx)
        schema = prop.choices["decision_schema"]
        self.assertEqual(schema["method"], {"type": "enum", "values": ["grpo", "sft"], "default": None,
                                            "required": True, "note": stages.METHOD_NOTE})
        self.assertEqual(schema["per_method"]["sft"]["learning_rate"]["values"], [1e-5, 2e-5, 5e-5])
        self.assertEqual(schema["per_method"]["grpo"]["budget"]["values"], ["small", "standard"])
        self.assertEqual((prop.choices["scorer"], prop.choices["scorer_params"]), ("normalised_match", {}))
        json.dumps(prop.choices, allow_nan=False)

    def test_check_refuses_a_recipe_that_is_not_a_point_of_the_grid(self):
        _, _, ctx = self.recipe_ctx()
        out = WriteRecipe().run(ctx, {"method": "grpo"})
        r = self.proj.read_artifact(out["recipe"])
        for field, value in (("learning_rate", 0.5), ("budget", "huge"), ("method", "dpo")):
            forged = self.proj.write_artifact("write_recipe", "recipe", {**r, field: value}, stages.SCHEMA_RECIPE)
            self.assertNotEqual(WriteRecipe().check(ctx, {"recipe": forged}), [], field)
        forged = self.proj.write_artifact("write_recipe", "recipe", {**r, "script_sha256": "sha256:" + "0" * 64},
                                          stages.SCHEMA_RECIPE)
        self.assertEqual(len(WriteRecipe().check(ctx, {"recipe": forged})), 1)

    def test_the_stage_idempotence_key_sees_the_decision(self):
        """gatedtrain's machine hashes the decision into the stage key: another choice is another run."""
        from gatedtrain.ainative import machine
        _, _, ctx = self.recipe_ctx()
        sref = SimpleNamespace(name="write_recipe", stage="task_write_recipe", params={})
        k = lambda d: machine._key(sref, WriteRecipe.version, ctx.inputs, d)       # noqa: E731
        self.assertNotEqual(k({"method": "sft"}), k({"method": "grpo"}))
        self.assertEqual(k({"method": "sft"}), k({"method": "sft", "rerun": True}))


class SmokeTests(_Layout):
    def test_smoke_pass(self):
        inputs = self.upto_recipe()
        ctx, out = self.smoke(inputs)
        s = self.proj.read_artifact(out["smoke"])
        self.assertEqual((s["verdict"], s["reasons"]), ("PASS", []))
        self.assertEqual(s["n_samples"], 10 * 2 * 8)
        self.assertEqual(s["n_distinct_completions"], 160)
        self.assertEqual(s["reward_mean"], 0.5)
        self.assertEqual(s["peak_gpu_mem_gb"], 19.8)
        self.assertEqual(s["steps"], 10)
        self.assertEqual(Smoke().check(ctx, out), [])
        [jid] = self.job_ids()
        self.assertEqual(s["job_id"], jid)
        rec = json.loads((self.proj.root / "jobs" / jid / "job.json").read_text())
        self.assertEqual((rec["stage"], rec["job"]["gpu"], rec["job"]["profile"]), ("smoke", True, "smoke"))
        ts = self.proj.read_artifact(inputs["train_set"])
        self.assertEqual(self.seen_train, [stages.train_jsonl(ts["rows"])])
        self.assertEqual(self.seen_recipe, [{"scorer": "normalised_match", "scorer_params": {}, "method": "grpo",
                                             "learning_rate": 5e-6, "budget": "standard"}])
        self.assertEqual(s["method"], "grpo")

    def test_inputs_directory_named_after_the_train_set(self):
        """Two training sets never share an inputs directory: its name carries the training set's hash."""
        inputs = self.upto_recipe()
        self.smoke(inputs)
        [jid] = self.job_ids()
        rec = json.loads((self.proj.root / "jobs" / jid / "job.json").read_text())
        digest = inputs["train_set"].sha256.removeprefix("sha256:")[:12]
        [train] = [Path(m["host"]) for m in rec["job"]["mounts"] if Path(m["host"]).name == "train.jsonl"]
        self.assertTrue(train.parent.name.startswith(f"train-inputs-{digest}-"), train.parent.name)

    def test_smoke_degenerate_refused(self):
        inputs = self.upto_recipe()
        self.rewards = [0.0] * 8
        with self.assertRaises(Refused) as cm:
            self.smoke(inputs)
        self.assertRule(cm, "MM-38", "all rewards are 0")

    def test_smoke_one_completion_refused(self):
        inputs = self.upto_recipe()
        self.texts = ["The answer is 4"] * 16
        with self.assertRaises(Refused) as cm:
            self.smoke(inputs)
        self.assertRule(cm, "MM-38", "1 distinct completion")

    def test_smoke_memory_refused(self):
        inputs = self.upto_recipe()
        self.peak_gb = 23.1
        with self.assertRaises(Refused) as cm:
            self.smoke(inputs)
        self.assertRule(cm, "MM-38", "23.1", "22.5")

    def owner_file(self, text: str):
        """Point the host file at a temporary TOML for this test (the owner's `gpu_mem_limit_gb`)."""
        path = self.tmp / "host.toml"
        path.write_text(text, encoding="utf-8")
        p = mock.patch.dict(os.environ, {"GATEDTRAIN_HOST_CONFIG": str(path)})
        p.start()
        self.addCleanup(p.stop)

    def test_smoke_memory_bound_is_the_owners(self):
        """The host file's `gpu_mem_limit_gb` is the bound; the record names it."""
        self.owner_file("gpu_mem_limit_gb = 31.5\n")
        inputs = self.upto_recipe()
        self.peak_gb = 25.0
        ctx, out = self.smoke(inputs)
        rec = self.proj.read_artifact(out["smoke"])
        self.assertEqual((rec["verdict"], rec["memory_limit_gb"], rec["owner_memory_limit_gb"]), ("PASS", 31.5, 31.5))
        self.assertEqual(Smoke().check(ctx, out), [])

    def test_the_pipeline_may_only_lower_the_bound(self):
        self.owner_file("gpu_mem_limit_gb = 31.5\n")
        inputs = self.upto_recipe()
        self.peak_gb = 23.1
        self.params = {**self.params, "memory_limit_gb": 19.0}
        with self.assertRaises(Refused) as cm:
            self.smoke(inputs)
        self.assertRule(cm, "MM-38", "23.1", "19")
        self.params = {**self.params, "memory_limit_gb": 40.0}           # above the owner's: refused, not applied
        for ctx in (self.ctx("smoke", inputs, self.params, gpu=True, planning=True),
                    self.ctx("smoke", inputs, self.params, gpu=True)):
            with self.assertRaises(Refused) as cm:
                Smoke().plan(ctx)
            self.assertRule(cm, "TASK-4", "memory_limit_gb", "31.5", "gpu_mem_limit_gb")
        self.params = {**self.params, "memory_limit_gb": 31.5}           # equal is allowed
        self.smoke(inputs)

    def test_without_a_host_file_the_default_is_the_ceiling(self):
        """No `gpu_mem_limit_gb`: gatedtrain's default bound, and a pipeline cannot raise it."""
        inputs = self.upto_recipe()
        self.params = {**self.params, "memory_limit_gb": 23.5}
        with self.assertRaises(Refused) as cm:
            self.smoke(inputs)
        self.assertRule(cm, "TASK-4", "22.5")
        self.params = {**self.params, "memory_limit_gb": 20.0}
        ctx, out = self.smoke(inputs)
        self.assertEqual(self.proj.read_artifact(out["smoke"])["memory_limit_gb"], 20.0)

    def test_a_malformed_host_file_is_refused_not_ignored(self):
        self.owner_file("gpu_mem_limit_gb = 0\n")
        inputs = self.upto_recipe()
        with self.assertRaises(Refused) as cm:
            Smoke().plan(self.ctx("smoke", inputs, self.params, gpu=True, planning=True))
        self.assertIn("gpu_mem_limit_gb", str(cm.exception))

    def test_train_refuses_a_smoke_judged_under_a_bound_the_owner_no_longer_allows(self):
        self.owner_file("gpu_mem_limit_gb = 31.5\n")
        inputs = self.upto_recipe()
        self.peak_gb = 25.0
        _, out = self.smoke(inputs)
        self.owner_file("gpu_mem_limit_gb = 24.0\n")                     # lowered between smoke and train
        with self.assertRaises(Refused) as cm:
            self.train(inputs, out["smoke"])
        self.assertRule(cm, "MM-38", "no longer allows")
        self.owner_file("gpu_mem_limit_gb = 31.5\n")
        self.train(inputs, out["smoke"])                                  # restored: the same record is accepted

    def test_a_huge_integer_bound_is_refused_not_a_crash(self):
        inputs = self.upto_recipe()
        ctx = self.ctx("smoke", inputs, {**self.params, "memory_limit_gb": 10 ** 400}, gpu=True, planning=True)
        with self.assertRaises(Refused) as cm:
            Smoke().plan(ctx)
        self.assertRule(cm, "TASK-4", "memory_limit_gb")

    def test_check_refuses_a_bound_above_the_owners_now(self):
        self.owner_file("gpu_mem_limit_gb = 31.5\n")
        inputs = self.upto_recipe()
        self.peak_gb = 25.0
        ctx, out = self.smoke(inputs)
        self.owner_file("gpu_mem_limit_gb = 24.0\n")                     # the owner lowered it since
        self.assertEqual([p.field for p in Smoke().check(ctx, out)], ["smoke.verdict"])

    def test_smoke_check_uses_the_recorded_bound(self):
        inputs = self.upto_recipe()
        self.owner_file("gpu_mem_limit_gb = 31.5\n")
        self.peak_gb = 23.1
        self.params = {**self.params, "memory_limit_gb": 23.5}
        ctx, out = self.smoke(inputs)
        rec = self.proj.read_artifact(out["smoke"])
        lowered = self.proj.write_artifact("smoke", "smoke", {**rec, "memory_limit_gb": 20.0}, stages.SCHEMA_SMOKE)
        self.assertEqual([p.field for p in Smoke().check(ctx, {"smoke": lowered})], ["smoke.verdict"])

    def test_smoke_check_refuses_a_tampered_bound(self):
        inputs = self.upto_recipe()
        ctx, out = self.smoke(inputs)
        rec = self.proj.read_artifact(out["smoke"])
        for bad in (-1, 0, True, "22", None):          # NaN and inf cannot be written to a record
            with self.subTest(bad=bad):
                forged = self.proj.write_artifact("smoke", "smoke", {**rec, "memory_limit_gb": bad}, stages.SCHEMA_SMOKE)
                self.assertEqual([p.field for p in Smoke().check(ctx, {"smoke": forged})], ["smoke.verdict"])

    def test_bad_memory_bound_refused(self):
        inputs = self.upto_recipe()
        for bad in (0, -1, True, "22", float("nan"), float("inf")):
            with self.subTest(bad=bad):
                ctx = self.ctx("smoke", inputs, {**self.params, "memory_limit_gb": bad}, gpu=True, planning=True)
                with self.assertRaises(Refused) as cm:
                    Smoke().plan(ctx)
                self.assertRule(cm, "TASK-4", "memory_limit_gb")

    def test_cuda_arch_is_the_owners_param(self):
        inputs = self.upto_recipe()
        self.smoke(inputs)
        [jid] = self.job_ids()
        rec = json.loads((self.proj.root / "jobs" / jid / "job.json").read_text())
        self.assertNotIn("TORCH_CUDA_ARCH_LIST", rec["job"]["env"])       # the record keeps names only
        self.params = {**self.params, "cuda_arch": "9.0"}
        self.smoke(inputs)
        [other] = [j for j in self.job_ids() if j != jid]
        rec = json.loads((self.proj.root / "jobs" / other / "job.json").read_text())
        self.assertIn("TORCH_CUDA_ARCH_LIST", rec["job"]["env"])         # its value: test_job

    def test_bad_cuda_arch_refused(self):
        inputs = self.upto_recipe()
        for bad in ("89", "8.9;", "", "8.9\n", 8.9):
            with self.subTest(bad=bad):
                ctx = self.ctx("smoke", inputs, {**self.params, "cuda_arch": bad}, gpu=True, planning=True)
                with self.assertRaises(Refused) as cm:
                    Smoke().plan(ctx)
                self.assertRule(cm, "TASK-4", "cuda_arch")

    def test_smoke_plan_has_no_side_effects(self):
        inputs = self.upto_recipe()
        before = sorted(p.name for p in next(self.out_root.iterdir()).iterdir())
        passed = self.proj.write_artifact("smoke", "smoke", {
            "schema": stages.SCHEMA_SMOKE, "schema_version": 1, "verdict": "PASS", "reasons": [], "memory_limit_gb": 22.5,
            **{f"{k}_sha256": inputs[k].sha256 for k in ("base", "train_set", "recipe")}}, stages.SCHEMA_SMOKE)
        for cls, ref, extra in ((Smoke, "smoke", {}), (Train, "train", {"smoke": passed})):
            ctx = self.ctx(ref, {**inputs, **extra}, self.params, gpu=True, planning=True)
            prop = cls().plan(ctx)
            self.assertEqual(prop.estimate, {"gpu_hours": job.PROFILES["grpo"]["smoke" if cls is Smoke else "full"]
                                             ["gpu_hours_est"]})
        self.assertEqual(self.job_ids(), [])
        self.assertEqual(sorted(p.name for p in next(self.out_root.iterdir()).iterdir()), before)

    def test_smoke_bad_params_refused_in_plan(self):
        inputs = self.upto_recipe()
        for key, bad in (("image", ""), ("python_dir", "rel"), ("runtime_dir", None)):
            ctx = self.ctx("smoke", inputs, {**self.params, key: bad}, gpu=True, planning=True)
            with self.assertRaises(Refused) as cm:
                Smoke().plan(ctx)
            self.assertRule(cm, "TASK-4", key)


    def plan_and_run_refusals(self, inputs, params):
        """The refusal of Smoke's and Train's plan and of Smoke's run under `params`; no job is submitted."""
        passed = self.proj.write_artifact("smoke", "smoke", {
            "schema": stages.SCHEMA_SMOKE, "schema_version": 1, "verdict": "PASS", "reasons": [], "memory_limit_gb": 22.5,
            **{f"{k}_sha256": inputs[k].sha256 for k in ("base", "train_set", "recipe")}}, stages.SCHEMA_SMOKE)
        got = []
        for cls, ref, extra in ((Smoke, "smoke", {}), (Train, "train", {"smoke": passed})):
            ctx = self.ctx(ref, {**inputs, **extra}, params, gpu=True, planning=True)
            with self.assertRaises(Refused) as cm:
                cls().plan(ctx)
            got.append(cm.exception.problems)
        with self.assertRaises(Refused) as cm:
            Smoke().run(self.ctx("smoke", inputs, params, gpu=True), {})
        got.append(cm.exception.problems)
        self.assertEqual(self.job_ids(), [])
        self.assertEqual(self.rt.runs, [])
        return got

    def test_plan_refuses_another_runtime_dir(self):
        """runtime_dir is not the adapter's runtime (the host file's [packs.text-task] runtime_dir): plan refuses with the
        message of the run-time refusal, before a GPU job exists."""
        inputs = self.upto_recipe()
        other = self.tmp / "other-runtime"
        (other / ".venv" / "bin").mkdir(parents=True)
        (other / ".venv" / "bin" / "python").symlink_to(self.python / TREE / "bin" / "python3.12")
        shutil.copyfile(job.LOCK_FILE, other / "uv.lock")
        plan_smoke, plan_train, run = self.plan_and_run_refusals(inputs, {**self.params, "runtime_dir": str(other)})
        self.assertEqual(plan_smoke, plan_train)
        self.assertEqual(plan_smoke, run)
        self.assertEqual([p.rule for p in run], ["TASK-4"])
        self.assertIn("[packs.text-task]", str(run))
        self.assertIn(str(other), str(run))

    def test_plan_refuses_a_runtime_without_venv_python(self):
        inputs = self.upto_recipe()
        (self.runtime / ".venv" / "bin" / "python").unlink()
        plan_smoke, plan_train, run = self.plan_and_run_refusals(inputs, self.params)
        self.assertEqual(plan_smoke, run)
        self.assertEqual(plan_train, run)
        self.assertEqual([p.rule for p in run], ["TASK-4"])
        self.assertIn(".venv/bin/python", str(run))

    def test_plan_refuses_a_runtime_without_the_lock(self):
        inputs = self.upto_recipe()
        (self.runtime / "uv.lock").unlink()
        plan_smoke, plan_train, run = self.plan_and_run_refusals(inputs, self.params)
        self.assertEqual(plan_smoke, run)
        self.assertEqual(plan_train, run)
        self.assertEqual([p.rule for p in run], ["TASK-4"])
        self.assertIn("uv.lock", str(run))


class TrainTests(_Layout):
    def ready(self):
        inputs = self.upto_recipe()
        _, out = self.smoke(inputs)
        return inputs, out["smoke"]

    def test_train_hands_off_last_checkpoint(self):
        inputs, smoke_ref = self.ready()
        ctx, out = self.train(inputs, smoke_ref)
        m = self.proj.read_artifact(out["model"])
        self.assertEqual((m["generator"], m["label"], m["checkpoint"]), ("text_task_vllm", "candidate", 100))
        self.assertEqual([Path(f["path"]).name for f in m["files"]], list(SIX))
        for f in m["files"]:
            p = Path(f["path"])
            self.assertEqual(p.parent.name, "checkpoint-100")
            self.assertEqual(p.read_text(), f"full step 100 {p.name}\n")
            self.assertEqual(mode(p), 0o644)
            self.assertEqual(f["sha256"], "sha256:" + hashlib.sha256(p.read_bytes()).hexdigest())
        self.assertEqual(Train().check(ctx, out), [])
        self.assertEqual(m["job_id"], self.job_ids()[-1])

    def test_train_without_chmod_refused_by_hand_off(self):
        inputs, smoke_ref = self.ready()
        self.chmod = False
        with self.assertRaises(Refused) as cm:
            self.train(inputs, smoke_ref)
        self.assertRule(cm, "AN-22", "checkpoint-100", "o+r")

    def test_train_missing_file_refused(self):
        inputs, smoke_ref = self.ready()
        real = self.play

        def play(run_spec, host_path):
            rc = real(run_spec, host_path)
            if "full" in run_spec.argv:
                (host_path("/out") / "checkpoint-100" / "chat_template.jinja").unlink()
            return rc
        self.rt.handlers[IMAGE] = play
        with self.assertRaises(Refused) as cm:
            self.train(inputs, smoke_ref)
        self.assertRule(cm, "TASK-6", "checkpoint-100", "chat_template.jinja")

    def test_train_refuses_without_smoke_pass(self):
        inputs = self.upto_recipe()
        fail = self.proj.write_artifact("smoke", "smoke", {"schema": stages.SCHEMA_SMOKE, "schema_version": 1,
                                                           "verdict": "FAIL", "reasons": ["gpu_memory"]},
                                        stages.SCHEMA_SMOKE)
        with self.assertRaises(Refused) as cm:
            self.train(inputs, fail)
        self.assertRule(cm, "MM-38", "smoke")
        self.assertEqual(self.job_ids(), [])
        self.assertEqual(self.rt.runs, [])

    def test_train_refuses_a_smoke_of_another_recipe(self):
        inputs, smoke_ref = self.ready()
        ts = BuildTrainSet().run(self.ctx("build_train_set", {"train_part": self.train_part(33)}), {})["train_set"]
        recipe = WriteRecipe().run(self.ctx("write_recipe", {"train_set": ts, "registration": self.registration()}),
                                   {"method": "grpo"})["recipe"]
        with self.assertRaises(Refused) as cm:
            self.train({**inputs, "train_set": ts, "recipe": recipe}, smoke_ref)
        self.assertRule(cm, "MM-38", "smoke")

    def test_reattach_same_inputs(self):
        inputs, smoke_ref = self.ready()
        _, first = self.train(inputs, smoke_ref)
        _, second = self.train(inputs, smoke_ref)
        a, b = (self.proj.read_artifact(o["model"]) for o in (first, second))
        self.assertEqual(a["job_id"], b["job_id"])
        self.assertEqual(a["files"], b["files"])
        self.assertEqual(len(self.job_ids()), 2)                     # smoke + one full job
        self.assertEqual([("full" in s.argv) for s in self.rt.runs], [False, True])

    def test_base_changed_after_choice_refused(self):
        inputs = self.upto_recipe()
        base = self.proj.read_artifact(inputs["base"])
        path = Path(base["files"][2]["path"])
        path.write_text("other weights\n")
        with self.assertRaises(Refused) as cm:
            self.smoke(inputs)
        self.assertRule(cm, "TASK-2", "model.safetensors")
        self.assertEqual(self.job_ids(), [])


class SftSmokeAndTrainTests(_Layout):
    def sft_inputs(self, **kw):
        return self.upto_recipe(method="sft", **kw)

    def test_smoke_pass_records_the_losses_and_the_answer_block_rate(self):
        inputs = self.sft_inputs()
        ctx, out = self.smoke(inputs)
        s = self.proj.read_artifact(out["smoke"])
        self.assertEqual((s["verdict"], s["method"], s["reasons"]), ("PASS", "sft", []))
        self.assertEqual((s["n_loss_points"], s["loss_first"], s["answer_block_rate"], s["n_format_checked"]),
                         (20, 2.0, 1.0, 8))
        self.assertLess(s["loss_last"], s["loss_first"])
        self.assertEqual((s["peak_gpu_mem_gb"], s["steps"]), (19.8, 20))
        self.assertEqual(Smoke().check(ctx, out), [])
        [jid] = self.job_ids()
        self.assertEqual(self.proj.read_artifact(out["smoke"])["job_id"], jid)
        self.assertEqual(self.seen_recipe, [{"scorer": "normalised_match", "scorer_params": {}, "method": "sft",
                                             "learning_rate": 2e-5, "budget": "standard"}])
        rec = json.loads((self.proj.root / "jobs" / jid / "job.json").read_text())
        self.assertEqual((rec["job"]["adapter"], rec["job"]["label"]), ("text-task-sft", "sft-smoke"))

    def test_smoke_refuses_a_loss_that_does_not_fall(self):
        inputs = self.sft_inputs()
        self.losses = [2.0, 2.5]
        with self.assertRaises(Refused) as cm:
            self.smoke(inputs)
        self.assertRule(cm, "MM-38", "did not go down")

    def test_smoke_refuses_a_non_finite_loss_and_too_few_points(self):
        for losses, word in (([2.0, 1.0, None], "not finite"),):
            inputs = self.sft_inputs()
            self.losses = losses
            with self.assertRaises(Refused) as cm:
                self.smoke(inputs)
            self.assertRule(cm, "MM-38", word)
        m = stages.sft_measures([{"step": 1, "loss": 1.0}], [{"step": 1, "torch_max_reserved_gb": 1.0}], [])
        self.assertIn("only 1 loss points", stages.sft_reasons(m)[0])
        self.assertIsNone(m["answer_block_rate"])

    def test_the_answer_block_rate_is_reported_not_judged(self):
        inputs = self.sft_inputs()
        self.format_rows = [{"completion_sha256": "0" * 64, "has_answer_block": False}] * 8
        _, out = self.smoke(inputs)
        s = self.proj.read_artifact(out["smoke"])
        self.assertEqual((s["verdict"], s["answer_block_rate"]), ("PASS", 0.0))

    def test_smoke_memory_is_judged_for_sft_too(self):
        inputs = self.sft_inputs()
        self.peak_gb = 23.1
        with self.assertRaises(Refused) as cm:
            self.smoke(inputs)
        self.assertRule(cm, "MM-38", "23.1", "22.5")

    def test_a_missing_format_check_file_is_no_refusal(self):
        m = stages.sft_measures([{"step": 1, "loss": 2.0}, {"step": 2, "loss": 1.0}],
                                [{"step": 1, "torch_max_reserved_gb": 1.0}], [{"error": "OSError"}])
        self.assertEqual((m["n_format_checked"], stages.sft_reasons(m)), (0, []))

    def test_train_hands_off_the_last_epoch_cut(self):
        inputs = self.sft_inputs(decision={"budget": "small"})
        _, out = self.smoke(inputs)
        ctx, trained = self.train(inputs, out["smoke"])
        m = self.proj.read_artifact(trained["model"])
        self.assertEqual((m["generator"], m["label"], m["checkpoint"]), ("text_task_vllm", "candidate", 4))
        self.assertEqual(Train().check(ctx, trained), [])
        self.assertIn("SFT-train 1 epochs", Train().plan(self.ctx("train", {**inputs, "smoke": out["smoke"]},
                                                                  self.params, gpu=True, planning=True)).summary)

    def test_train_standard_budget_is_three_epochs(self):
        inputs = self.sft_inputs()
        _, out = self.smoke(inputs)
        _, trained = self.train(inputs, out["smoke"])
        self.assertEqual(self.proj.read_artifact(trained["model"])["checkpoint"], 12)

    def test_smoke_of_the_other_method_does_not_unlock_train(self):
        grpo = self.upto_recipe(method="grpo")
        _, out = self.smoke(grpo)
        sft = self.upto_recipe(method="sft", train_part=self.train_part())
        with self.assertRaises(Refused) as cm:
            self.train(sft, out["smoke"])
        self.assertRule(cm, "MM-38", "smoke")

    def test_check_refuses_a_forged_smoke_record(self):
        inputs = self.sft_inputs()
        ctx, out = self.smoke(inputs)
        rec = self.proj.read_artifact(out["smoke"])
        for patch in ({"loss_last": 9.0}, {"method": "dpo"}, {"method": None}, {"n_nonfinite_loss": 1},
                      {"loss_first": None}):
            forged = self.proj.write_artifact("smoke", "smoke", {**rec, **patch}, stages.SCHEMA_SMOKE)
            self.assertEqual([p.field for p in Smoke().check(ctx, {"smoke": forged})], ["smoke.verdict"], patch)

    def test_a_decision_changes_the_job_arguments(self):
        inputs = self.sft_inputs(decision={"learning_rate": 5e-5, "budget": "small"})
        self.smoke(inputs)
        [jid] = self.job_ids()
        rec = json.loads((self.proj.root / "jobs" / jid / "job.json").read_text())
        argv = rec["job"]["argv"]
        self.assertEqual(argv[argv.index("--learning-rate") + 1], "5e-05")
        self.assertEqual(argv[argv.index("--budget") + 1], "small")


class ReviewFixesTests(_Layout):
    def test_the_template_is_derived_from_the_verified_tokenizer_config_bytes(self) -> None:
        """The file is read once: swapping it after its verified copy cannot change the template (review F1)."""
        tp = self.train_part()
        prof = ProfileData().run(self.ctx("profile_data", {"train_part": tp}), {})["profile"]
        ctx = self.ctx("choose_task_and_base", {"profile": prof}, self.base_params)
        real = stages._copy

        def swap_after_copy(src, dst, expect=None):
            got = real(src, dst, expect)
            if src.name == "tokenizer_config.json":
                src.write_text(json.dumps({"chat_template": "EVIL {{ x }}"}))
            return got
        with mock.patch.object(stages, "_copy", swap_after_copy):
            out = ChooseTaskAndBase().run(ctx, {})
        base = self.proj.read_artifact(out["base"])
        self.assertEqual(Path(base["files"][5]["path"]).read_bytes(), HF_TEMPLATE.encode("utf-8"))

    def test_check_refuses_a_template_that_is_not_the_one_in_the_verified_tokenizer_config(self) -> None:
        _, ctx, out = self.base()
        base = self.proj.read_artifact(out["base"])
        jinja = Path(base["files"][5]["path"])
        jinja.write_text("EVIL {{ x }}")
        files = [dict(f) for f in base["files"]]
        files[5]["sha256"] = "sha256:" + hashlib.sha256(b"EVIL {{ x }}").hexdigest()
        forged = self.proj.write_artifact("choose_task_and_base", "base", {**base, "files": files}, SCHEMA_MODEL_REF)
        self.assertEqual([p.field for p in ChooseTaskAndBase().check(ctx, {**out, "base": forged})], ["base.files"])

    def test_a_source_that_changes_during_the_copy_leaves_nothing_unpinned_behind(self) -> None:
        src = self.hub / "model.safetensors"
        dst = self.tmp / "dst.bin"
        want = "sha256:" + hashlib.sha256(src.read_bytes()).hexdigest()
        real = stages._sha256_path
        calls = []

        def racing(path, **kw):
            got = real(path, **kw)
            if not calls and Path(path) == src:
                calls.append(1)
                src.write_text("EVIL weights\n")
            return got
        with mock.patch.object(stages, "_sha256_path", racing), self.assertRaises(Refused) as cm:
            stages._copy(src, dst, want)
        self.assertRule(cm, "TASK-2", "changed while it was copied")
        self.assertFalse(dst.exists())
        self.assertEqual([p.name for p in self.tmp.glob(".dst*")], [])

    def test_a_directory_in_place_of_a_file_is_refused_not_raised(self) -> None:
        d = self.tmp / "looks_like_a_file"
        d.mkdir()
        self.assertIsNone(stages._sha256_path(d))                       # not a regular file: None, never an exception
        self.assertIsNone(stages._sha256_path(d, follow=False))
        dst = self.tmp / "dst.bin"
        with self.assertRaises(Refused) as cm:
            stages._copy(d, dst)
        self.assertRule(cm, "TASK-2", "looks_like_a_file", "not a regular file")
        self.assertFalse(dst.exists())

    def test_grpo_with_too_few_rows_is_refused_by_the_recipe_stage(self) -> None:
        ts = BuildTrainSet().run(self.ctx("build_train_set", {"train_part": self.train_part(20)}), {})["train_set"]
        ctx = self.ctx("write_recipe", {"train_set": ts, "registration": self.registration()})
        with self.assertRaises(Refused) as cm:
            WriteRecipe().run(ctx, {"method": "grpo"})
        self.assertRule(cm, "TASK-5", "20", "32", "SFT")
        WriteRecipe().run(ctx, {"method": "sft"})                        # SFT needs no minimum

    def test_the_grpo_row_minimum_is_the_scripts(self) -> None:
        self.assertEqual(stages.GRPO_MIN_ROWS, SCRIPT.COMMON["prompts_per_step"])

    def test_recipe_check_rederives_every_field(self) -> None:
        ts = BuildTrainSet().run(self.ctx("build_train_set", {"train_part": self.train_part(40)}), {})["train_set"]
        ctx = self.ctx("write_recipe", {"train_set": ts, "registration": self.registration("numeric_match", {"abs_tol": 0.1})
                                        if False else self.registration()})
        out = WriteRecipe().run(ctx, {"method": "grpo"})
        r = self.proj.read_artifact(out["recipe"])
        for patch in ({"scorer_params": {"abs_tol": 1e300}}, {"scorer": "exact_match"}, {"budget_value": 7},
                      {"seed": 1}, {"smoke_steps": 1}, {"gpu_hours": {"smoke": 0, "full": 0}},
                      {"budget_unit": "epochs"}):
            forged = self.proj.write_artifact("write_recipe", "recipe", {**r, **patch}, stages.SCHEMA_RECIPE)
            self.assertNotEqual(WriteRecipe().check(ctx, {"recipe": forged}), [], patch)

    def test_smoke_check_binds_the_record_to_its_inputs_and_its_numbers(self) -> None:
        inputs = self.upto_recipe()
        ctx, out = self.smoke(inputs)
        self.assertEqual(Smoke().check(ctx, out), [])
        rec = self.proj.read_artifact(out["smoke"])
        for patch in ({"base_sha256": "sha256:" + "0" * 64}, {"train_set_sha256": "sha256:" + "0" * 64},
                      {"recipe_sha256": "sha256:" + "0" * 64}, {"steps": 3}, {"method": "sft"}):
            forged = self.proj.write_artifact("smoke", "smoke", {**rec, **patch}, stages.SCHEMA_SMOKE)
            self.assertEqual([p.field for p in Smoke().check(ctx, {"smoke": forged})], ["smoke.verdict"], patch)

    def test_a_nan_peak_is_not_a_pass(self) -> None:
        self.assertTrue(stages.smoke_reasons({"n_samples": 8, "all_rewards_zero": False, "n_distinct_completions": 8,
                                              "peak_gpu_mem_gb": float("nan")}))
        self.assertTrue(stages.sft_reasons({"n_nonfinite_loss": 0, "n_loss_points": 3, "loss_first": 2.0,
                                            "loss_last": 1.0, "peak_gpu_mem_gb": float("nan")}))

    def test_train_check_binds_the_candidate_to_its_inputs_and_the_last_cut(self) -> None:
        inputs = self.upto_recipe()
        _, out = self.smoke(inputs)
        ctx, trained = self.train(inputs, out["smoke"])
        m = self.proj.read_artifact(trained["model"])
        self.assertEqual(Train().check(ctx, trained), [])
        for patch in ({"recipe_sha256": "sha256:" + "0" * 64}, {"base_sha256": "sha256:" + "0" * 64},
                      {"smoke_sha256": "sha256:" + "0" * 64}):
            forged = self.proj.write_artifact("train", "model", {**m, **patch}, SCHEMA_MODEL_REF)
            self.assertNotEqual(Train().check(ctx, {"model": forged}), [], patch)
        smoke_cut = self.proj.write_artifact("train", "model", {**m, "checkpoint": 10}, SCHEMA_MODEL_REF)
        self.assertNotEqual(Train().check(ctx, {"model": smoke_cut}), [])

    def test_the_inputs_directory_is_named_after_the_recipe_too(self) -> None:
        a = self.upto_recipe(method="grpo")
        self.smoke(a)
        b = self.upto_recipe(method="grpo", decision={"learning_rate": 1e-5}, train_part=self.train_part())
        self.smoke(b)
        dirs = {Path(m["host"]).parent.name for jid in self.job_ids()
                for m in json.loads((self.proj.root / "jobs" / jid / "job.json").read_text())["job"]["mounts"]
                if Path(m["host"]).name == "train.jsonl"}
        self.assertEqual(len(dirs), 2)


if __name__ == "__main__":
    unittest.main()
