"""The pack's scenario (`scenario.SCENARIO`), its pipeline file and its entry points, as gatedtrain loads them."""

import hashlib
import unittest
from importlib import metadata
from pathlib import Path
from unittest import mock

from gatedtrain.ainative import scorers, stage as stage_mod, trust_stages
from gatedtrain.ainative.batch import BatchGenerator
from gatedtrain.ainative.pipeline import load_pipeline, pipeline_problems
from gatedtrain.errors import Refused

import gatedtrain_pack_text_task
from gatedtrain_pack_text_task import adapter, answer, scenario, stages

PACKAGE = Path(gatedtrain_pack_text_task.__file__).resolve().parent
STAGE_CLASSES = (stages.ProfileData, stages.ChooseTaskAndBase, stages.BuildTrainSet, stages.WriteRecipe,
                 stages.Smoke, stages.Train)
STEPS = {"profile_data": "task_profile_data", "choose_task_and_base": "task_choose_task_and_base",
         "build_train_set": "task_build_train_set", "write_recipe": "task_write_recipe", "smoke": "task_smoke",
         "train": "task_train"}


class _EP:
    def __init__(self, name, obj, value):
        self.name, self.value, self._obj, self.dist = name, value, obj, None

    def load(self):
        return self._obj


def scenario_eps(obj=None):
    return [_EP("text-task", scenario.SCENARIO if obj is None else obj,
                "gatedtrain_pack_text_task.scenario:SCENARIO")]


def stage_eps():
    return [_EP(c.name, c, f"gatedtrain_pack_text_task.stages:{c.__name__}") for c in STAGE_CLASSES]


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        trust_stages._reset_scenario_snapshot()
        self.addCleanup(trust_stages._reset_scenario_snapshot)
        p = mock.patch.object(trust_stages, "_scenario_entry_points", scenario_eps)
        p.start()
        self.addCleanup(p.stop)

    def test_scenario_loads(self):
        self.assertEqual(scenario.SCENARIO.name, "text-task")
        self.assertEqual(dict(scenario.SCENARIO.generators), {})
        self.assertEqual(dict(trust_stages.scenario_generators()), {})
        self.assertEqual(dict(trust_stages.scenario_batch_generators()), {"text_task_vllm": scenario.BATCH})
        self.assertEqual(trust_stages.scenario_pack_of("text_task_vllm"), "text-task")

    def test_the_pack_registers_no_scorer_of_its_own(self):
        """The gate scores with a library scorer (AN-17): the pack adds none, so no pack code decides a PASS."""
        self.assertEqual(dict(scenario.SCENARIO.scorers), {})
        self.assertEqual(sorted(trust_stages.scenario_scorers()), [])
        for name in answer.SCORERS:
            self.assertEqual(scorers.resolve(name).source, scorers.LIBRARY_SOURCE)

    def test_a_pack_scorer_named_like_a_library_scorer_would_be_refused(self):
        """Why the pack cannot wrap a library scorer with the extraction: AN-17 refuses the name."""
        decl = {"id": "x@0.1", "fn": answer.reward, "code_sha256": "sha256:" + hashlib.sha256(
            (PACKAGE / "answer.py").read_bytes()).hexdigest(), "planning_sd": 0.5, "direction": "higher_is_better",
                "range": [0, 1], "what": "w", "unit": "u"}
        changed = scenario.Scenario(scenario.NAME, {}, scenario.SCENARIO.pipeline, {"exact_match": decl},
                                    {"text_task_vllm": scenario.BATCH})
        with mock.patch.object(trust_stages, "_scenario_entry_points", lambda: scenario_eps(changed)):
            trust_stages._reset_scenario_snapshot()
            with self.assertRaises(Refused) as cm:
                scorers.resolve("exact_match")
        self.assertEqual({p.rule for p in cm.exception.problems}, {"AN-17"})

    def test_batch_generator(self):
        gen = scenario.BATCH
        self.assertIsInstance(gen, BatchGenerator)
        self.assertEqual(gen.script, PACKAGE / "generate_vllm.py")
        self.assertTrue(gen.script.is_file())
        self.assertEqual((gen.gpu, gen.time_limit_s, gen.eval_trees), (True, 1200, True))

    def test_no_environment_variable_names_the_eval_python(self):
        """The GSM8K scenario's deprecated variable is not carried over: the keeper's `--eval-python` replaces the
        interpreter (standards rule 4)."""
        self.assertEqual(scenario.BATCH.interpreter, "/opt/gatedtrain-keeper/eval-venv/bin/python")
        self.assertFalse(hasattr(scenario, "EVAL_PYTHON_ENV"))
        self.assertFalse(hasattr(scenario, "eval_python"))
        self.assertNotIn("os.environ", (PACKAGE / "scenario.py").read_text())

    def test_pipeline(self):
        path = scenario.SCENARIO.pipeline
        self.assertEqual(path, PACKAGE / "pipeline.yaml")
        spec = load_pipeline(path)
        with mock.patch.object(stage_mod, "_plugin_entry_points", stage_eps):
            registry = stage_mod.stage_registry()
        self.assertEqual(pipeline_problems(spec, registry), [])
        refs = {r.name: r for r in spec.stages}
        self.assertEqual([r.name for r in spec.stages],
                         ["intake_seal", "profile_data", "choose_task_and_base", "preregister", "build_train_set",
                          "write_recipe", "smoke", "train", "evaluate_sealed", "gate", "report"])
        self.assertEqual({k: refs[k].stage for k in STEPS}, STEPS)
        for name in ("smoke", "train"):
            self.assertEqual(refs[name].inputs["base"], "choose_task_and_base.base")
            self.assertEqual(refs[name].params, {"image": None, "runtime_dir": None, "python_dir": None})
        self.assertEqual(refs["train"].inputs["smoke"], "smoke.smoke")
        self.assertEqual(refs["choose_task_and_base"].params, {"base_model_dirs": None})
        self.assertEqual(refs["write_recipe"].inputs, {"train_set": "build_train_set.train_set",
                                                       "registration": "preregister.registration"})
        self.assertEqual(refs["evaluate_sealed"].inputs["baseline_model"], "choose_task_and_base.base")
        self.assertEqual(refs["evaluate_sealed"].inputs["candidate_model"], "train.model")
        text = path.read_text()
        for key in ("image", "runtime_dir", "python_dir", "base_model_dirs", "--pipeline"):
            self.assertIn(key, text)


class EntryPointTests(unittest.TestCase):
    """The installed distribution's entry points (after `pip install -e .`)."""

    def eps(self, group):
        return {ep.name: ep for ep in metadata.entry_points(group=group)
                if ep.dist is not None and ep.dist.metadata["Name"] == "gatedtrain-pack-text-task"}

    def test_entry_points(self):
        self.assertEqual({n: ep.value for n, ep in self.eps("gatedtrain.scenarios").items()},
                         {"text-task": "gatedtrain_pack_text_task.scenario:SCENARIO"})
        self.assertIs(self.eps("gatedtrain.scenarios")["text-task"].load(), scenario.SCENARIO)
        st = {n: ep.load() for n, ep in self.eps("gatedtrain.stages").items()}
        self.assertEqual(st, {c.name: c for c in STAGE_CLASSES})
        self.assertEqual(set(st), set(STEPS.values()))
        ad = self.eps("gatedtrain.adapters")
        self.assertEqual(set(ad), {"text-task"})
        self.assertIs(ad["text-task"].load(), adapter.PLUGIN)


if __name__ == "__main__":
    unittest.main()
