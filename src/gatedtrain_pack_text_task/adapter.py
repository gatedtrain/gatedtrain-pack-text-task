"""Ext adapters `text-task-grpo` and `text-task-sft`: the launch rules of the pack's training jobs (`job.train_job`).

gatedtrain's local backend checks every job against the launch rules of the ext adapter it names
(`gatedtrain.ainative.backend.job_problems`). This module registers the two adapters through the `gatedtrain.adapters`
entry point (or in process with `install()`): one training row per method, modelled on the row of the recipe
gatedtrain-recipe-trl-grpo-gsm8k (`rows.py`), an evaluator row for the pack's training reward, and a small adapter
class per method.

The rows differ from the recipe's in three ways: no spec binding (the pack's stages bind the inputs, not an ext spec),
the trainer ids `rl.trl_grpo@0.1` and `sft.trl_sft@0.1`, and the input root `{output_root}`, since the backend's
directories (the job's inputs, the base model) live under `{output_root}/gatedtrain-<hex>/`. The other input roots, the
interpreter, its trees and the scan skips are rowkit's host rows for the runtime directory: the host file's
`[packs.text-task] runtime_dir`, else this package's `runtime/` (which holds the lock the owner builds the venv from).
gatedtrain's `GATEDTRAIN_EXT_*` overrides move them for another layout.

Runs of these adapters are read by the pack's own stages; `gatedtrain ext-collect` does not read them, so the class's
run-reading methods refuse. No framework is imported here (MM-12).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, NoReturn

from gatedtrain.errors import Problem, Refused
from gatedtrain.ext.rowkit import CONTAINER_PATHS, HF_LLM_COMPONENTS, runtime_dir, venv_runtime_rows

METHODS = ("grpo", "sft")
NAMES = {"grpo": "text-task-grpo", "sft": "text-task-sft"}
TRAINER_IDS = {"grpo": "rl.trl_grpo@0.1", "sft": "sft.trl_sft@0.1"}
EVALUATOR_ID = "text_task.answer_reward@0.1"
FRAMEWORK_PACKAGE = "trl"
PACK = "text-task"                  # the name of this pack's `[packs.<name>]` table in the owner's host file
# The runtime directory: the host file's `[packs.text-task] runtime_dir`, else this package's `runtime/`. The empty
# variable name is deliberate: this pack has no environment-variable back door for the runtime directory (the GSM8K
# pack's deprecated one is not carried over).
RUNTIME = runtime_dir("", __file__, parents=0, pack=PACK)
OUTPUT_ROOT = "{output_root}"
# GPU-hours per method and profile: the registry rows and the jobs use these. Measured on one RTX 4090 in the end-to-end
# runs (GRPO smoke + full 0.164, SFT smoke + full 0.035 on the tickets task) and the mixed
# task's pilot (GRPO 7.6 s per step), with head room; the first versions (1.5 and 0.5 for the full profile) were not measured.
GPU_H_ESTIMATE = {"grpo": {"smoke": 0.1, "full": 0.5}, "sft": {"smoke": 0.05, "full": 0.2}}

# The recipe's 18 environment names (its runtime/README.md "Environment variable names"); none is a credential.
ENV_NAMES = ("DO_NOT_TRACK", "FLASHINFER_WORKSPACE_BASE", "HF_HOME", "HF_HUB_OFFLINE", "HOME", "MASTER_ADDR",
             "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED", "TOKENIZERS_PARALLELISM", "TORCHINDUCTOR_CACHE_DIR",
             "TORCH_CUDA_ARCH_LIST", "TRANSFORMERS_OFFLINE", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT",
             "VLLM_CONFIG_ROOT", "VLLM_NO_USAGE_STATS", "VLLM_USE_FLASHINFER_SAMPLER", "XDG_CACHE_HOME")
# The names whose value is a directory (homes, caches); each value lies under /tmp or /out (EXT-114).
ENV_PATHS = ("FLASHINFER_WORKSPACE_BASE", "HF_HOME", "HOME", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
             "VLLM_CACHE_ROOT", "VLLM_CONFIG_ROOT", "XDG_CACHE_HOME")
_OUTPUTS = {
    "grpo": ("checkpoint-<step>/ HF directories", "trainer_state.json", "samples.jsonl", "memory.jsonl"),
    "sft": ("checkpoint-<step>/ HF directories", "trainer_state.json", "metrics.jsonl", "memory.jsonl",
            "format-check.jsonl"),
}


def _host_rows(method: str) -> dict:
    return venv_runtime_rows(RUNTIME, NAMES[method])


def _trainer_row(method: str) -> dict[str, Any]:
    host = _host_rows(method)
    return {
        "uses": (TRAINER_IDS[method],),
        "pins": ("trl", "vllm") if method == "grpo" else ("trl", "transformers"),
        "outputs": _OUTPUTS[method],
        "components": HF_LLM_COMPONENTS,
        "consumption": {"target": "stage", "fallback": None},
        "gpu_h_estimate": GPU_H_ESTIMATE[method]["full"],           # the full profile (job.PROFILES)
        "evaluators": (EVALUATOR_ID,),
        "framework": FRAMEWORK_PACKAGE,
        # EXT-79: the interpreter install directory and the runtime directory (rowkit host rows), and the whole output
        # root, under which the backend keeps the job's inputs and the base model. The filter drops rowkit's
        # `{output_root}/<name>` (a recipe's own directory under the output root), which `{output_root}` already covers.
        "input_roots": tuple(r for r in host["input_roots"] if not r.startswith(OUTPUT_ROOT)) + (OUTPUT_ROOT,),
        "spec_binding": False,
        "env_names": ENV_NAMES,
        "scan_skip": host["scan_skip"],
        "interpreter_trees": host["interpreter_trees"],
        "interpreter": host["interpreter"],
        "container_paths": CONTAINER_PATHS,
        "env_paths": ENV_PATHS,
    }


TRAINER_ROWS: dict[str, dict[str, Any]] = {NAMES[m]: _trainer_row(m) for m in METHODS}

# The pack's training reward (answer.py `reward`): 1 when the extracted answer matches the label under the registered
# library scorer, else 0. It is not the gate's scorer: the gate scores with a gatedtrain library scorer (AN-17).
EVALUATOR_ROWS: dict[str, dict[str, Any]] = {EVALUATOR_ID: {
    "metric": "accuracy",
    "direction": "higher_is_better",
    "score_range": (0, 1),
    "scorer": {"name": "text_task_answer_reward", "version": "gatedtrain-pack-text-task@0.1", "weights_sha256": None,
               "code_sha256": "sha256:" + hashlib.sha256((Path(__file__).parent / "answer.py").read_bytes()).hexdigest()},
    "tier": "T3",
    "binary": True,
    "error_classes": ("missing_score",),
    "score_outcomes": ("wrong_answer", "no_answer_block"),
    "payload_text_field": "input",
    "item_payload": ("input", "label"),
    "normalizer": False,
    "env_version": False,
    "framework": "gatedtrain-pack-text-task",
    "samples": "items n, 1 seed",
}}

PLUGIN = {"adapters": {NAMES["grpo"]: "gatedtrain_pack_text_task.adapter:TextTaskGrpoAdapter",
                       NAMES["sft"]: "gatedtrain_pack_text_task.adapter:TextTaskSftAdapter"},
          "trainer_rows": TRAINER_ROWS, "evaluator_rows": EVALUATOR_ROWS}


def install() -> None:
    """Register the plugin in this process when the entry point has not (idempotent)."""
    from gatedtrain import spec
    from gatedtrain.ext import registry

    if any(registry.ADAPTERS.get(n) != PLUGIN["adapters"][n] for n in NAMES.values()):
        registry.register(PLUGIN, "gatedtrain_pack_text_task.adapter.PLUGIN")
    spec._external_ids()


def _not_collected(*_args: Any, **_kwargs: Any) -> NoReturn:
    raise Refused([Problem("EXT-12", "adapter", "runs of the pack's ext adapters are read by the "
                           "gatedtrain-pack-text-task stages, not by gatedtrain ext-collect",
                           "run the pack's pipeline (gatedtrain's AI-native commands)")])


class _Adapter:
    """The adapter interface (MM-12) for a pack training job: its identity and metric; the run-reading methods
    refuse (module docstring)."""

    name = ""
    trainer_id = ""
    evaluator_ids = (EVALUATOR_ID,)
    framework_name = FRAMEWORK_PACKAGE
    binds_spec = False
    checkpoint_completeness = {
        "library": "transformers Trainer (TRL trainer)",
        "rule": "not claimed: ext-collect does not read this adapter's runs",
        "complete_dir_pattern": r"^checkpoint-(\d+)$",
        "sources": [],
        "verified": False,
    }
    seed_derivation = ("the job's training_seed is passed to the training script's --seed, the trainer config's seed, "
                       "which TRL hands to transformers set_seed before the model is built")

    def metric(self, evaluator_id: str) -> dict[str, Any]:
        if evaluator_id not in self.evaluator_ids:
            raise KeyError(evaluator_id)
        row = EVALUATOR_ROWS[evaluator_id]
        return {"metric": row["metric"], "direction": row["direction"], "score_range": tuple(row["score_range"]),
                "error_classes": tuple(row["error_classes"]), "score_outcomes": tuple(row["score_outcomes"]),
                "scorer": dict(row["scorer"]), "binary": row["binary"], "tier": row["tier"]}

    identity = model_dir_problem = checkpoint_dirs = find_cuts = cut_problem = checks = _not_collected
    consumption = framework_identity = script_problems = mount_binding_problems = _not_collected


class TextTaskGrpoAdapter(_Adapter):
    name = NAMES["grpo"]
    trainer_id = TRAINER_IDS["grpo"]


class TextTaskSftAdapter(_Adapter):
    name = NAMES["sft"]
    trainer_id = TRAINER_IDS["sft"]
