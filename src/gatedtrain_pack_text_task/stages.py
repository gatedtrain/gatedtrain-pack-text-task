"""Stages of the text-task scenario pack. Every stage's registry name is prefixed `task_`.

`task_choose_task_and_base` copies the deployable files of the chosen base model into a backend output directory,
checking each pinned file against the lock (`bases.lock.json`); `task_write_recipe` records the method and the
enumerated settings the agent chose and the scorer the person registered; `task_smoke` and `task_train` run the pack's
`train_grpo.py` or `train_sft.py` as GPU jobs of the project's backend (`ctx.backend`, job.py `train_job`): smoke judges
the files the script writes at the top of /out, train hands the last checkpoint's deployable files off as the
candidate. Pack refusals use the rules `TASK-<n>`: TASK-1 training rows, TASK-2 base model, TASK-3 decision (decisions.py),
TASK-4 job parameters (as job.py), TASK-5 recipe, TASK-3 is also the rule of a decision refused by a stage; training
output TASK-6; smoke refusals MM-38.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any, Mapping

from gatedtrain.ainative import scorers as library_scorers
from gatedtrain.ainative.project import ArtifactRef
from gatedtrain.ainative.stage import Proposal, StageContext
from gatedtrain.ainative.trust_stages import (SCHEMA_DEPLOYMENT, SCHEMA_MODEL_REF, SCHEMA_REGISTRATION,
                                                     SCHEMA_TRAIN_PART)
from gatedtrain.errors import Problem, Refused
from gatedtrain.ext import launch
from gatedtrain.ext.smoke import GPU_MEM_LIMIT_GB

from . import answer, decisions
from . import job as job_mod
from .decisions import REQUIRED, Field

SCHEMA_VERSION = 1
SCHEMA_PROFILE = "gatedtrain_pack_text_task.profile"
SCHEMA_TRAIN_SET = "gatedtrain_pack_text_task.train_set"
SCHEMA_RECIPE = "gatedtrain_pack_text_task.recipe"
SCHEMA_SMOKE = "gatedtrain_pack_text_task.smoke"
PERCENTILES = (("p50", 50), ("p90", 90), ("p99", 99))
MAX_LISTED = 10                         # row indexes a refusal names

GENERATOR = "text_task_vllm"            # the batch generator the scenario registers
# The files a model reference lists (and the base copy holds): the five pinned source files and the chat template.
DEPLOYABLE = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
              "chat_template.jinja")
# A base whose lock lists no chat_template.jinja (the hub's Qwen3-0.6B at the pinned commit) has its template as the
# string `chat_template` of tokenizer_config.json, which the lock pins; ChooseTaskAndBase writes that string to the base
# copy's chat_template.jinja.
TEMPLATE = "chat_template.jinja"
# The deployment decodes greedily by default (temperature 0, one evaluation seed, one sample per item): gatedtrain
# registers it as `decoding: greedy` and the keeper checks it with a control seed (AN-26). Sampled decoding stays
# available with the owner-side parameter `decoding: sampled`.
GREEDY_SAMPLER = {"name": "vllm", "decoding": "greedy", "temperature": 0, "top_p": 1.0, "max_new_tokens": 1024,
                  "enable_thinking": False}
GREEDY_SEEDS = [11]
SAMPLED_SAMPLER = {"name": "vllm", "temperature": 0.7, "top_p": 1.0, "max_new_tokens": 1024, "enable_thinking": False}
SAMPLED_SEEDS = [11, 12, 13, 14]
DECODINGS = {"greedy": (GREEDY_SAMPLER, GREEDY_SEEDS), "sampled": (SAMPLED_SAMPLER, SAMPLED_SEEDS)}
TRAINING_SEED = 42                      # the scripts' COMMON["seed"]
GRPO_MIN_ROWS = 32                      # train_grpo.py COMMON["prompts_per_step"]: a step needs that many prompts
JOB_POLL_S = 30.0
# The pack has no default method, by the owner's decision (2026-12): the person or agent chooses, a missing `method` is a
# refusal that states the two options and what is known about their cost and score (README, "Choosing the method").
METHOD_NOTE = ("there is no default method, choose one: grpo (reinforcement learning with a reward for the computed "
               "answer; about 8 times the GPU time of sft in the one hard-task comparison measured, which scored 0.9123 "
               "against sft's 0.5288) or sft (fine-tuning on the final answers; a fraction of the GPU time, but it "
               "trains the answer directly and left more on the table where the answer has to be worked out). One run "
               "per method on one task: see the README for the numbers and their limits")
DEFAULT_METHOD: Any = REQUIRED
# The defaults of the other recipe choices, per method (members of the grids in job.py).
RECIPE_DEFAULTS = {"grpo": {"learning_rate": 5.0e-6, "budget": "standard"},
                   "sft": {"learning_rate": 2.0e-5, "budget": "standard"}}
# MM-38 smoke rules. Memory: memory.jsonl holds GB of 10^9 bytes (the scripts' memory callback: `/ 1e9`), the bound is
# in the same unit, so no conversion; the peak is the largest of the device memory in use at a step's end and torch's
# peak allocated and reserved memory of the step.
MEMORY_LIMIT_GB = GPU_MEM_LIMIT_GB       # gatedtrain's default smoke bound (a 24 GB GPU's); the owner's is the host file's
MEMORY_KEYS = ("device_used_gb_at_step_end", "torch_max_allocated_gb", "torch_max_reserved_gb")
MIN_SAMPLES = 8
MIN_LOSS_POINTS = 2
INPUTS_DIR = "train-inputs"
BASE_DIR = "base-model"
_CHECKPOINT = re.compile(r"checkpoint-([0-9]+)")
_CHUNK = 1 << 20


def _refuse(rule: str, field_: str, message: str, fix: str) -> Refused:
    return Refused([Problem(rule, field_, message, fix)])


def _percentile(sorted_vals: list[int], pct: int) -> int:
    """Nearest-rank percentile of a non-empty sorted list."""
    rank = -(-pct * len(sorted_vals) // 100)
    return sorted_vals[max(rank, 1) - 1]


# ---------------------------------------------------------------------------------------------------------------------
# Decision schemas (B1): what an agent may choose, as enumerations
# ---------------------------------------------------------------------------------------------------------------------

def base_schema() -> dict[str, Field]:
    """The base choice: one of the bases the owner enabled in the lock; the only one is the default."""
    ids = decisions.enabled_base_ids()
    if not ids:
        raise _refuse("TASK-2", "bases.lock.json", "the lock enables no base", "ask the owner to enable a base in the "
                      "pack's bases.lock.json")
    return {"base": Field(ids, ids[0] if len(ids) == 1 else REQUIRED)}


def method_schema(method: str) -> dict[str, Field]:
    """The settings of a method: the learning-rate grid and the budget names of job.py."""
    d = RECIPE_DEFAULTS[method]
    return {"learning_rate": Field(job_mod.LEARNING_RATES[method], d["learning_rate"]),
            "budget": Field(job_mod.BUDGET_NAMES, d["budget"])}


def recipe_schema() -> dict[str, Any]:
    """What `task_write_recipe` shows in its plan: the method choice and the settings of each method."""
    return {"method": decisions.describe({"method": Field(job_mod.METHODS, DEFAULT_METHOD, METHOD_NOTE)})["method"],
            "per_method": {m: decisions.describe(method_schema(m)) for m in job_mod.METHODS}}


def recipe_decision(decision: Any) -> dict:
    """The recipe decision validated in two steps (the method first, then that method's settings): `{method,
    learning_rate, budget}` with defaults filled. TASK-3 for anything else."""
    if decision is None:
        decision = {}
    if not isinstance(decision, Mapping):
        return decisions.validate(decision, {})
    method = decisions.validate({k: v for k, v in decision.items() if k == "method"},
                                {"method": Field(job_mod.METHODS, DEFAULT_METHOD, METHOD_NOTE)})["method"]
    rest = {k: v for k, v in decision.items() if k != "method"}
    return {"method": method, **decisions.validate(rest, method_schema(method))}


def _fits(label: Any) -> list[str]:
    """The pack's scorers a label can be scored by."""
    return [s for s in answer.SCORERS if answer.label_ok(s, label)]


def _train_rows(ctx: StageContext, rule: str) -> list[dict]:
    rec = ctx.project.read_artifact(ctx.inputs["train_part"])
    rows = rec.get("rows") if isinstance(rec, dict) else None
    if not (isinstance(rows, list) and rows and all(isinstance(r, dict) and isinstance(r.get("input"), str)
                                                    and r["input"] != "" and "label" in r for r in rows)):
        raise _refuse(rule, "inputs.train_part.rows", "the training rows are missing, empty or malformed",
                      "rerun the stage that writes the train part")
    bad = [i for i, r in enumerate(rows) if not _fits(r["label"])]
    if bad:
        shown = ", ".join(str(i) for i in bad[:MAX_LISTED])
        raise _refuse(rule, "inputs.train_part.rows",
                      f"{len(bad)} of {len(rows)} labels fit none of the pack's scorers "
                      f"({', '.join(answer.SCORERS)}); row indexes from 0: {shown}{', ...' if len(bad) > MAX_LISTED else ''}",
                      "fix the labels in the source data (one non-empty line of text, or a number) and intake it again")
    return rows


class ProfileData:
    name = "task_profile_data"
    version = "0.1"
    inputs = {"train_part": SCHEMA_TRAIN_PART}
    outputs = {"profile": SCHEMA_PROFILE}
    needs: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()
    trains = False

    def _profile(self, ctx: StageContext) -> dict:
        rows = _train_rows(ctx, "TASK-1")
        lengths = sorted(len(r["input"]) for r in rows)
        fits = {s: sum(1 for r in rows if answer.label_ok(s, r["label"])) for s in answer.SCORERS}
        all_fit = [s for s in answer.SCORERS if fits[s] == len(rows)]
        numeric = fits["numeric_match"] == len(rows)
        counts: dict[str, int] = {}
        for r in rows:
            counts[answer.label_text(r["label"])] = counts.get(answer.label_text(r["label"]), 0) + 1
        top = dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:20])
        return {"schema": SCHEMA_PROFILE, "schema_version": SCHEMA_VERSION, "n": len(rows),
                "n_distinct_labels": len(counts), "label_counts_top": top,
                "fits": fits, "scorers_all_rows_fit": all_fit,
                "suggested_scorer": "numeric_match" if numeric else "normalised_match",
                "input_chars": {"min": lengths[0], "max": lengths[-1], **{k: _percentile(lengths, p) for k, p in PERCENTILES}}}

    def plan(self, ctx: StageContext) -> Proposal:
        p = self._profile(ctx)
        return Proposal(self.name, f"profile {p['n']} training rows: {p['n_distinct_labels']} distinct labels, input "
                        f"length p50 {p['input_chars']['p50']} chars; labels fit {', '.join(p['scorers_all_rows_fit']) or 'no scorer'} "
                        f"(suggested scorer: {p['suggested_scorer']}; the person confirms the metric at preregister)",
                        {}, {"n": p["n"]})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        return {"profile": ctx.project.write_artifact(ctx.stage or self.name, "profile", self._profile(ctx),
                                                      SCHEMA_PROFILE)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        p = ctx.project.read_artifact(outputs["profile"])
        n = ctx.project.read_artifact(ctx.inputs["train_part"]).get("rows")
        if not isinstance(p, dict) or p.get("n") != (len(n) if isinstance(n, list) else None):
            return [Problem("TASK-1", "profile.n", "the row count differs from the train part", "rerun task_profile_data")]
        return []


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------

def _meta(schema: str) -> dict:
    return {"schema": schema, "schema_version": SCHEMA_VERSION}


def _num(x: Any) -> bool:
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    except OverflowError:                 # an integer too large for a float
        return False


def _read(ctx: StageContext, name: str, rule: str) -> dict:
    rec = ctx.project.read_artifact(ctx.inputs[name])
    if not isinstance(rec, dict):
        raise _refuse(rule, f"inputs.{name}", "the input record is not an object", "rerun the stage that writes it")
    return rec


def _sha256_path(path: Path | str, *, follow: bool = True) -> str | None:
    """`sha256:<hex>` of a regular file, None when what the open finds is not one (or, unless `follow`, a link)."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | (0 if follow else os.O_NOFOLLOW))
    if not stat.S_ISREG(os.fstat(fd).st_mode):        # before fdopen: fdopen of a directory descriptor raises
        os.close(fd)
        return None
    with os.fdopen(fd, "rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(_CHUNK), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _same(path: Path, sha256: str) -> bool:
    """`path` is a regular file of mode 0644 (not a link) whose content has this hash."""
    try:
        st = os.lstat(path)
        return (stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o644
                and _sha256_path(path, follow=False) == sha256)
    except OSError:
        return False


class _ChangedDuringCopy(Exception):
    pass


def _replace(dst: Path, write, expect: str | None = None) -> str:
    """`dst` replaced (never through a link) by a mode 0644 file that `write(f, h)` fills while updating the hash
    `h`: a temporary file in the same directory, synced and renamed. The new content's `sha256:`. With `expect`, the
    temporary file is renamed only when its hash is `expect`; otherwise it is removed and `_ChangedDuringCopy` is
    raised, so a destination never holds bytes the caller did not pin."""
    tmp = dst.with_name(f".{dst.name}.tmp")
    try:
        tmp.unlink()
    except FileNotFoundError:
        pass
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)
    h = hashlib.sha256()
    with os.fdopen(fd, "wb") as f:
        write(f, h)
        f.flush()
        os.fsync(f.fileno())
    got = "sha256:" + h.hexdigest()
    if expect is not None and got != expect:
        os.unlink(tmp)
        raise _ChangedDuringCopy(got)
    os.chmod(tmp, 0o644)
    os.replace(tmp, dst)
    return got


def _write_bytes(dst: Path, data: bytes) -> None:
    """`dst` holds `data` (mode 0644). An identical file is left as it is: same inode and mtime, so a job that mounts
    it keeps its key (large inputs are fingerprinted by size and mtime)."""
    if _same(dst, _sha256_bytes(data)):
        return

    def write(f, h):
        f.write(data)
        h.update(data)
    _replace(dst, write)


def _copy(src: Path, dst: Path, expect: str | None = None) -> str:
    """`dst` a mode 0644 copy of `src` (left as it is when already identical); the copy's `sha256:`. TASK-2 when the
    source is not the file the lock pins (`expect`, a `sha256:` hash) or changed while it was copied. The refusal names
    the file, never its content."""
    want = _sha256_path(src)
    if want is None:
        raise _refuse("TASK-2", "params.base_model_dirs", f"{src.name} is not a regular file",
                      "point base_model_dirs at the downloaded model directory")
    if expect is not None and want != expect:
        raise _refuse("TASK-2", "params.base_model_dirs", f"{src.name} is not the file the base lock pins (its sha256 "
                      "differs)", "download the model again at the locked commit, or ask the owner to update the lock")
    if _same(dst, want):
        return want

    def write(f, h):
        with open(src, "rb") as fi:
            for chunk in iter(lambda: fi.read(_CHUNK), b""):
                f.write(chunk)
                h.update(chunk)
    try:
        return _replace(dst, write, want)
    except _ChangedDuringCopy:
        raise _refuse("TASK-2", "params.base_model_dirs", f"{src.name} changed while it was copied",
                      "leave the base model directory unchanged and run the stage again") from None


def _backend(ctx: StageContext, stage: str) -> Any:
    if ctx.backend is None:
        raise _refuse("TASK-4", "backend", f"stage {stage!r} needs the project's job backend (ctx.backend)",
                      "run the stage through the stage machine")
    return ctx.backend


def train_jsonl(rows: list[dict]) -> bytes:
    """The training file the scripts read (`load_rows`: one JSON object `{input, label}` per line). JSON escapes every
    line break inside a value (U+2028 and U+2029 too, as ASCII escapes), so lines split on "\n" only."""
    return "".join(json.dumps({"input": r["input"], "label": r["label"]}, ensure_ascii=True, sort_keys=True,
                              separators=(",", ":")) + "\n" for r in rows).encode("ascii")


def _package_hashes(method: str) -> dict[str, str]:
    """The hashes of the pack files a job of `method` mounts and runs (job.train_job): its script, the GRPO script
    SFT imports, the prompt file and the answer protocol file."""
    out = {"script_sha256": _sha256_path(job_mod.SCRIPTS[method]), "prompt_sha256": _sha256_path(job_mod.PROMPT_FILE)}
    if method == "grpo":
        out["answer_sha256"] = _sha256_path(job_mod.ANSWER_FILE)          # the reward; SFT mounts no answer.py
    else:
        out["common_script_sha256"] = _sha256_path(job_mod.SCRIPTS["grpo"])
    return out


def _model_files(ref: dict, field_: str, rule: str, fix: str) -> Path:
    """The directory holding the six deployable files a model reference lists (in DEPLOYABLE order)."""
    files = ref.get("files")
    names = [Path(str(f.get("path"))).name for f in files if isinstance(f, dict)] if isinstance(files, list) else []
    if names != list(DEPLOYABLE) or not all(isinstance(f.get("sha256"), str) for f in files):
        raise _refuse(rule, f"{field_}.files", f"the model reference does not list the six deployable files "
                      f"({', '.join(DEPLOYABLE)}) with their hashes", fix)
    dirs = {os.path.dirname(str(f["path"])) for f in files}
    if len(dirs) != 1 or not os.path.isabs(next(iter(dirs))):
        raise _refuse(rule, f"{field_}.files", "the model files do not lie in one absolute directory", fix)
    return Path(next(iter(dirs)))


def _changed_files(ref: dict) -> list[str]:
    """The names of the listed files that are no longer regular files with the listed hash."""
    bad = []
    for f in ref["files"]:
        try:
            ok = _sha256_path(f["path"], follow=False) == f["sha256"]
        except OSError:
            ok = False
        if not ok:
            bad.append(Path(f["path"]).name)
    return bad


# ---------------------------------------------------------------------------------------------------------------------
# Base model and deployment
# ---------------------------------------------------------------------------------------------------------------------
# Base model and deployment
# ---------------------------------------------------------------------------------------------------------------------

class ChooseTaskAndBase:
    """Task: the user's text task (answers inside `<answer>` tags). Base: one of the bases the owner enabled in
    `bases.lock.json`, chosen by the decision `{"base": <id>}` (the only enabled base is the default), from the model
    directory `params.base_model_dirs[<id>]` (a directory downloaded by the owner at the locked commit). Each pinned
    file is checked against the lock while it is copied (mode 0644) into the backend output directory `base-model`,
    where the keeper user can read them; the files are listed with their hashes in the `base` model reference. A base
    whose lock lists no chat_template.jinja has it written, byte for byte (UTF-8), from the non-empty string
    `chat_template` of its tokenizer_config.json; the source directory is not changed."""

    name = "task_choose_task_and_base"
    version = "0.1"
    inputs = {"profile": SCHEMA_PROFILE}
    outputs = {"deployment": SCHEMA_DEPLOYMENT, "base": SCHEMA_MODEL_REF}
    needs: frozenset[str] = frozenset()
    params = frozenset({"base_model_dirs", "decoding"})
    trains = False

    def _base(self, decision: dict) -> decisions.Base:
        chosen = decisions.validate(decision, base_schema())["base"]
        return decisions.load_bases()[chosen]

    def _source(self, ctx: StageContext, base: decisions.Base) -> Path:
        dirs = ctx.params.get("base_model_dirs")
        fix = (f"set base_model_dirs.{base.id} to the absolute path of the {base.hub_repo} model directory downloaded "
               f"at commit {base.commit}")
        d = dirs.get(base.id) if isinstance(dirs, dict) else None
        if not (isinstance(d, str) and os.path.isabs(d) and os.path.isdir(d)):
            raise _refuse("TASK-2", f"params.base_model_dirs.{base.id}", "the base model directory is not set to the "
                          "absolute path of a directory", fix)
        src = Path(d)
        sources = [n for n in base.files if n in DEPLOYABLE]
        missing = [n for n in sources if not (src / n).is_file()]
        if missing:
            raise _refuse("TASK-2", f"params.base_model_dirs.{base.id}", f"the base model directory lacks "
                          f"{', '.join(missing)}", "download the complete model at the locked commit")
        if TEMPLATE not in base.files:
            self._template(src)                 # refuses when tokenizer_config.json has no template
        try:
            arch = json.loads((src / "config.json").read_text(encoding="utf-8")).get("architectures")
        except (OSError, ValueError, AttributeError):
            arch = None
        if not (isinstance(arch, list) and base.architecture in arch):
            raise _refuse("TASK-2", f"params.base_model_dirs.{base.id}", f"config.json does not name "
                          f"{base.architecture} in `architectures`", fix)
        return src

    @staticmethod
    def _template(src: Path) -> bytes:
        """`_template_from` the bytes of `src/tokenizer_config.json` (plan and source checks only: the run derives
        the template from the bytes it verified and copied)."""
        try:
            data = (src / "tokenizer_config.json").read_bytes()
        except OSError:
            data = b""
        return ChooseTaskAndBase._template_from(data)

    @staticmethod
    def _template_from(data: bytes) -> bytes:
        """The UTF-8 bytes of the string `chat_template` of a tokenizer_config.json given as bytes, for a base whose
        lock lists no chat_template.jinja. TASK-2 when it is not readable JSON or the field is not a non-empty string."""
        fix = ("download the complete model at the locked commit: its tokenizer_config.json holds the chat template "
               "as the string `chat_template`")
        try:
            tok = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            raise _refuse("TASK-2", "params.base_model_dirs", "tokenizer_config.json is not readable JSON", fix) from None
        template = tok.get("chat_template") if isinstance(tok, dict) else None
        if not (isinstance(template, str) and template):
            raise _refuse("TASK-2", "params.base_model_dirs", "tokenizer_config.json has no non-empty string "
                          "`chat_template`", fix)
        return template.encode("utf-8")

    @staticmethod
    def _decoding(ctx: StageContext) -> tuple[dict, list]:
        d = ctx.params.get("decoding", "greedy")
        if d not in DECODINGS:
            raise _refuse("TASK-2", "params.decoding", f"decoding {d!r} is not one of {', '.join(DECODINGS)}",
                          "set decoding to greedy (the default) or sampled")
        sampler, seeds = DECODINGS[d]
        return dict(sampler), list(seeds)

    def plan(self, ctx: StageContext) -> Proposal:
        n = ctx.project.read_artifact(ctx.inputs["profile"]).get("n")
        schema = base_schema()
        default = schema["base"].default
        base = self._base({} if default is not REQUIRED else {"base": schema["base"].values[0]})
        src = self._source(ctx, base)
        sampler, seeds = self._decoding(ctx)
        return Proposal(self.name, f"task: your text task ({n} training rows); base model: {base.hub_repo} at commit "
                        f"{base.commit[:7]} from {src}, its {len(DEPLOYABLE)} deployable files checked against the "
                        "lock and copied for the keeper",
                        {"task": "text-task", "sampler": sampler, "eval_seeds": seeds,
                         "decision_schema": decisions.describe(schema)},
                        {"gpu_hours": 0.0})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        base = self._base(decision)
        src = self._source(ctx, base)
        sampler, seeds = self._decoding(ctx)
        out = _backend(ctx, self.name).new_output_dir(BASE_DIR)
        files = []
        template = None
        for n in DEPLOYABLE:
            if n == TEMPLATE and TEMPLATE not in base.files:
                data = template            # derived from the tokenizer_config bytes verified below, never re-read
                _write_bytes(out / n, data)
                sha = _sha256_bytes(data)
            elif n == "tokenizer_config.json" and TEMPLATE not in base.files:
                # Read once: the bytes are hashed against the lock, written, and the template comes from them.
                raw = (src / n).read_bytes()
                sha = _sha256_bytes(raw)
                if sha != "sha256:" + base.files[n]:
                    raise _refuse("TASK-2", "params.base_model_dirs", f"{n} is not the file the base lock pins (its "
                                  "sha256 differs)", "download the model again at the locked commit, or ask the owner "
                                  "to update the lock")
                template = self._template_from(raw)
                _write_bytes(out / n, raw)
            else:
                sha = _copy(src / n, out / n, "sha256:" + base.files[n])
            files.append({"path": str(out / n), "sha256": sha})
        stage = ctx.stage or self.name
        deployment = {**_meta(SCHEMA_DEPLOYMENT), "sampler": sampler, "eval_seeds": seeds}
        ref = {**_meta(SCHEMA_MODEL_REF), "generator": GENERATOR, "label": "base", "files": files,
               "base_id": base.id, "base_commit": base.commit}
        return {"deployment": ctx.project.write_artifact(stage, "deployment", deployment, SCHEMA_DEPLOYMENT),
                "base": ctx.project.write_artifact(stage, "base", ref, SCHEMA_MODEL_REF)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        fix = "rerun task_choose_task_and_base"
        base = ctx.project.read_artifact(outputs["base"])
        dep = ctx.project.read_artifact(outputs["deployment"])
        sampler, seeds = self._decoding(ctx)
        if dep.get("sampler") != sampler or dep.get("eval_seeds") != seeds:
            return [Problem("TASK-2", "deployment", "the deployment is not the pack's sampler and seeds", fix)]
        if base.get("generator") != GENERATOR or base.get("label") != "base":
            return [Problem("TASK-2", "base", f"the base reference is not a {GENERATOR} base model", fix)]
        locked = decisions.load_bases().get(base.get("base_id"))
        if locked is None or not locked.enabled or base.get("base_commit") != locked.commit:
            return [Problem("TASK-2", "base.base_id", "the base is not an enabled base of the lock at its commit", fix)]
        try:
            _model_files(base, "base", "TASK-2", fix)
        except Refused as exc:
            return list(exc.problems)
        pinned = {Path(f["path"]).name: f["sha256"] for f in base["files"]}
        wrong = [n for n, h in locked.files.items() if n in pinned and pinned[n] != "sha256:" + h]
        if wrong:
            return [Problem("TASK-2", "base.files", f"{', '.join(sorted(wrong))}: not the file the lock pins", fix)]
        if TEMPLATE not in locked.files:                 # the template must be the one in the verified tokenizer config
            try:
                d = _model_files(base, "base", "TASK-2", fix)
                want = self._template_from((d / "tokenizer_config.json").read_bytes())
                ok = (d / TEMPLATE).read_bytes() == want
            except (Refused, OSError):
                ok = False
            if not ok:
                return [Problem("TASK-2", "base.files", f"{TEMPLATE}: not the chat template of the verified "
                                "tokenizer_config.json", fix)]
        bad = _changed_files(base) + [Path(f["path"]).name for f in base["files"] if os.path.exists(f["path"])
                                      and stat.S_IMODE(os.lstat(f["path"]).st_mode) != 0o644]
        if bad:
            return [Problem("TASK-2", "base.files", f"{', '.join(sorted(set(bad)))}: not the listed mode 0644 file",
                            fix)]
        return []


# ---------------------------------------------------------------------------------------------------------------------
# Training set and recipe
# ---------------------------------------------------------------------------------------------------------------------

class BuildTrainSet:
    """The keeper's training part rows `{input, label}`, checked (every label fits one of the pack's scorers) and kept
    as they are; the train stages write them as train.jsonl (`train_jsonl`), whose hash the record keeps. `fits` lists
    the scorers every label fits: the recipe stage refuses a registered scorer outside it."""

    name = "task_build_train_set"
    version = "0.1"
    inputs = {"train_part": SCHEMA_TRAIN_PART}
    outputs = {"train_set": SCHEMA_TRAIN_SET}
    needs: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()
    trains = False

    def _build(self, ctx: StageContext) -> dict:
        rows = _train_rows(ctx, "TASK-1")
        out = [{"input": r["input"], "label": r["label"]} for r in rows]
        fits = [s for s in answer.SCORERS if all(answer.label_ok(s, r["label"]) for r in out)]
        return {**_meta(SCHEMA_TRAIN_SET), "n": len(out), "fits": fits,
                "train_jsonl_sha256": _sha256_bytes(train_jsonl(out)), "rows": out}

    def plan(self, ctx: StageContext) -> Proposal:
        b = self._build(ctx)
        return Proposal(self.name, f"write {b['n']} training rows as {{input, label}} lines (labels fit: "
                        f"{', '.join(b['fits'])})", {}, {"gpu_hours": 0.0, "n": b["n"]})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        return {"train_set": ctx.project.write_artifact(ctx.stage or self.name, "train_set", self._build(ctx),
                                                        SCHEMA_TRAIN_SET)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        t = ctx.project.read_artifact(outputs["train_set"])
        rows = t.get("rows")
        if not isinstance(rows, list) or t.get("n") != len(rows) \
                or t.get("train_jsonl_sha256") != _sha256_bytes(train_jsonl(rows)):
            return [Problem("TASK-1", "train_set", "the row count or the train.jsonl hash does not match the rows",
                            "rerun task_build_train_set")]
        return []


class WriteRecipe:
    """The recipe: the method and settings the decision chose (`recipe_schema`), the scorer the person registered
    (read from the signed registration, never from the decision), the seed, and the hashes of the files the jobs mount.
    It refuses a registered scorer the training labels do not fit (TASK-5) before any GPU time is spent."""

    name = "task_write_recipe"
    version = "0.1"
    inputs = {"train_set": SCHEMA_TRAIN_SET, "registration": SCHEMA_REGISTRATION}
    outputs = {"recipe": SCHEMA_RECIPE}
    needs: frozenset[str] = frozenset()
    params: frozenset[str] = frozenset()
    trains = False

    def _scorer(self, ctx: StageContext) -> tuple[str, dict]:
        reg = _read(ctx, "registration", "TASK-5")
        name, digest = reg.get("scorer"), reg.get("hash")
        if not (isinstance(name, str) and isinstance(digest, str)):
            raise _refuse("TASK-5", "inputs.registration", "the registration record names no scorer and hash",
                          "rerun preregister")
        try:
            entry = ctx.trust.registration(digest)["evaluators"][0]
        except (Refused, KeyError, IndexError, TypeError, ValueError, OSError):
            raise _refuse("TASK-5", "inputs.registration", "the signed registration cannot be read", "rerun preregister") \
                from None
        spec = library_scorers.library().get(name)
        if spec is None or entry.get("id") != spec.evaluator_id:
            raise _refuse("TASK-5", "inputs.registration", f"the registered scorer {name!r} is not a library scorer of "
                          "this pack's list", f"register one of {', '.join(answer.SCORERS)}")
        params = entry.get("params", {})
        if not isinstance(params, dict):
            raise _refuse("TASK-5", "inputs.registration", "the registered scorer parameters are not an object",
                          "rerun preregister")
        return name, params

    def _recipe(self, ctx: StageContext, decision: dict) -> dict:
        chosen = recipe_decision(decision)
        scorer, params = self._scorer(ctx)
        if scorer not in answer.SCORERS:
            raise _refuse("TASK-5", "inputs.registration", f"the registered scorer {scorer!r} is not offered by this "
                          f"pack ({', '.join(answer.SCORERS)}): set_f1 and field_f1 need JSON answers",
                          "preregister again with one of the offered scorers")
        ts = _read(ctx, "train_set", "TASK-1")
        if scorer not in ts.get("fits", []):
            raise _refuse("TASK-5", "inputs.train_set", f"not every training label can be scored by {scorer}: the "
                          f"labels fit {', '.join(ts.get('fits', [])) or 'none of the scorers'}",
                          "preregister with a scorer the labels fit, or fix the labels")
        method = chosen["method"]
        if method == "grpo" and ts.get("n", 0) < GRPO_MIN_ROWS:
            raise _refuse("TASK-5", "inputs.train_set", f"GRPO needs at least {GRPO_MIN_ROWS} training rows for one "
                          f"step and there are {ts.get('n')}", "choose SFT, or add data")
        steps = job_mod.BUDGETS[method][chosen["budget"]]
        return {**_meta(SCHEMA_RECIPE), "decision": chosen, "method": method, "scorer": scorer,
                "scorer_params": params, "learning_rate": chosen["learning_rate"], "budget": chosen["budget"],
                "budget_unit": "optimizer steps" if method == "grpo" else "epochs", "budget_value": steps,
                "smoke_steps": job_mod.SMOKE_STEPS[method], "seed": TRAINING_SEED,
                "gpu_hours": {p: v["gpu_hours_est"] for p, v in job_mod.PROFILES[method].items()},
                "train_set_sha256": ctx.inputs["train_set"].sha256,
                "registration_sha256": ctx.inputs["registration"].sha256, **_package_hashes(method)}

    def plan(self, ctx: StageContext) -> Proposal:
        scorer, params = self._scorer(ctx)
        return Proposal(self.name, f"recipe: you choose the method and its settings (see decision_schema); the "
                        f"registered scorer {scorer} {params or ''} is the training reward's comparison",
                        {"decision_schema": recipe_schema(), "scorer": scorer, "scorer_params": params},
                        {"gpu_hours": sum(job_mod.PROFILES["grpo"][p]["gpu_hours_est"] for p in ("smoke", "full"))})

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        return {"recipe": ctx.project.write_artifact(ctx.stage or self.name, "recipe", self._recipe(ctx, decision),
                                                     SCHEMA_RECIPE)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        """The recipe must be exactly what its own decision, the signed registration, the training set and this pack's
        files give: every field is re-derived, none is trusted."""
        r = ctx.project.read_artifact(outputs["recipe"])
        fix = "rerun task_write_recipe"
        try:
            again = self._recipe(ctx, r.get("decision"))
        except Refused as exc:
            return list(exc.problems)
        if again != r:
            return [Problem("TASK-5", "recipe", "the recipe is not what its decision, the registration, the training "
                            "set and this pack's files give", fix)]
        return []


# ---------------------------------------------------------------------------------------------------------------------
# The training jobs
# ---------------------------------------------------------------------------------------------------------------------

class _JobStage:
    """What smoke and train share: the job parameters, the checked inputs, and one run of `train_job`."""

    version = "0.1"
    needs = frozenset({"gpu"})
    # `cuda_arch` and `memory_limit_gb` are optional (see `_params`): `memory_limit_gb` can only lower the owner's bound.
    params = frozenset({"image", "runtime_dir", "python_dir", "cuda_arch", "memory_limit_gb"})
    PROFILE = ""
    RULE = ""

    def _params(self, ctx: StageContext) -> dict:
        image = ctx.params.get("image")
        if not (isinstance(image, str) and image):
            raise _refuse("TASK-4", "params.image", f"image {image!r} is not an image reference",
                          f"set image to the recipe's CUDA image pinned by digest ({job_mod.IMAGE})")
        out = {"image": image}
        for key in ("runtime_dir", "python_dir"):
            v = ctx.params.get(key)
            if not (isinstance(v, str) and os.path.isabs(v)):
                raise _refuse("TASK-4", f"params.{key}", f"{key} {v!r} is not an absolute path",
                              f"set {key} (the pipeline YAML says how)")
            out[key] = Path(v)
        arch = ctx.params.get("cuda_arch")
        if arch is not None:
            if not job_mod.valid_cuda_arch(arch):
                raise _refuse("TASK-4", "params.cuda_arch", f"cuda_arch {arch!r} is not a list of compute capabilities",
                              "set cuda_arch to your GPU's compute capability such as 8.9, or leave it null")
            out["cuda_arch"] = arch
        # The memory bound is the owner's: the host file's `gpu_mem_limit_gb` (else gatedtrain's default). A pipeline,
        # which an agent may have written, can ask for a lower bound and never for a higher one: a value above the
        # owner's is refused, not applied.
        owner = launch.owner_gpu_mem_limit_gb()
        limit = ctx.params.get("memory_limit_gb")
        if limit is None:
            limit = owner
        elif not (_num(limit) and limit > 0):
            raise _refuse("TASK-4", "params.memory_limit_gb", f"memory_limit_gb {limit!r} is not a number above 0",
                          "set memory_limit_gb to the GB (10^9 bytes) of GPU memory a smoke run may peak at, at most "
                          "the owner's bound, or leave it null")
        elif limit > owner:
            raise _refuse("TASK-4", "params.memory_limit_gb", f"memory_limit_gb {limit:.15g} is above the owner's bound of "
                          f"{owner:.15g} GB (the host file's gpu_mem_limit_gb, else gatedtrain's default); a pipeline can "
                          "only lower it", f"set memory_limit_gb to at most {owner:.15g}, or leave it null; the owner "
                          "raises the bound by setting gpu_mem_limit_gb in the host file")
        out["memory_limit_gb"] = limit
        out["owner_memory_limit_gb"] = owner
        # The adapter's runtime (the host file's [packs.text-task] runtime_dir), its venv's python and lock: plan refuses as
        # train_job would, before a GPU job is submitted.
        job_mod.check_runtime(out["runtime_dir"])
        return out

    def _base(self, ctx: StageContext, *, hashes: bool) -> Path:
        fix = "rerun task_choose_task_and_base"
        base = _read(ctx, "base", "TASK-2")
        d = _model_files(base, "inputs.base", "TASK-2", fix)
        bad = _changed_files(base) if hashes else [n for n in DEPLOYABLE if not (d / n).is_file()]
        if bad:
            raise _refuse("TASK-2", "inputs.base.files", f"{', '.join(bad)}: not the base model file its reference "
                          "lists (changed or removed since task_choose_task_and_base)", fix)
        return d

    def _recipe(self, ctx: StageContext) -> tuple[dict, dict]:
        recipe, ts = _read(ctx, "recipe", "TASK-5"), _read(ctx, "train_set", "TASK-1")
        fix = "rerun task_write_recipe"
        method = recipe.get("method")
        if method not in job_mod.METHODS:
            raise _refuse("TASK-5", "inputs.recipe", "the recipe names no method of this pack", fix)
        if recipe.get("train_set_sha256") != ctx.inputs["train_set"].sha256:
            raise _refuse("TASK-5", "inputs.recipe", "the recipe was written for another training set", fix)
        if any(recipe.get(k) != v for k, v in _package_hashes(method).items()):
            raise _refuse("TASK-5", "inputs.recipe", "the recipe names other script, prompt or answer files than this "
                          "pack's", fix)
        try:
            chosen = recipe_decision(recipe.get("decision"))
        except Refused:
            raise _refuse("TASK-3", "inputs.recipe", "the recipe's choices are not a point of the pack's grid", fix) \
                from None
        if chosen["method"] != method or recipe.get("learning_rate") != chosen["learning_rate"] \
                or recipe.get("budget") != chosen["budget"]:
            raise _refuse("TASK-3", "inputs.recipe", "the recipe's choices disagree with its decision", fix)
        rows = ts.get("rows")
        if not isinstance(rows, list) or ts.get("train_jsonl_sha256") != _sha256_bytes(train_jsonl(rows)):
            raise _refuse("TASK-1", "inputs.train_set", "the training set's rows do not match its hash",
                          "rerun task_build_train_set")
        return recipe, ts

    def _estimate(self, method: str) -> dict:
        return {"gpu_hours": job_mod.PROFILES[method][self.PROFILE]["gpu_hours_est"]}

    def _run_job(self, ctx: StageContext) -> tuple[Any, str]:
        """Write the job's inputs, build the job, ask for its output directory by its key, submit (a job of the same
        key reattaches) and wait. The backend and the job id of a succeeded job."""
        p = self._params(ctx)
        base_dir = self._base(ctx, hashes=True)
        recipe, ts = self._recipe(ctx)
        method = recipe["method"]
        backend = _backend(ctx, self.name)
        digest = ctx.inputs["train_set"].sha256.removeprefix("sha256:")[:12]
        recipe_digest = ctx.inputs["recipe"].sha256.removeprefix("sha256:")[:12]
        inputs = backend.new_output_dir(f"{INPUTS_DIR}-{digest}-{recipe_digest}")
        _write_bytes(inputs / "train.jsonl", train_jsonl(ts["rows"]))
        _write_bytes(inputs / "prompt.txt", job_mod.PROMPT_FILE.read_bytes())
        _write_bytes(inputs / "answer.py", job_mod.ANSWER_FILE.read_bytes())
        _write_bytes(inputs / "recipe.json", json.dumps(
            {"scorer": recipe["scorer"], "scorer_params": recipe["scorer_params"], "method": method,
             "learning_rate": recipe["learning_rate"], "budget": recipe["budget"]},
            sort_keys=True, separators=(",", ":")).encode("utf-8"))
        for name in ("train_grpo.py", "train_sft.py"):
            _write_bytes(inputs / name, (job_mod.PACKAGE_DIR / name).read_bytes())
        j = job_mod.train_job(method=method, profile=self.PROFILE, image=p["image"], python_dir=p["python_dir"],
                              inputs_dir=inputs, base_dir=base_dir, seed=recipe["seed"], runtime_dir=p["runtime_dir"],
                              learning_rate=float(recipe["learning_rate"]), budget=recipe["budget"],
                              cuda_arch=p.get("cuda_arch"))
        j = dataclasses.replace(j, output_dir=str(backend.new_output_dir(j.label, key=j.key())))
        job_id = backend.submit(j)
        status = backend.wait(job_id, poll_s=JOB_POLL_S)
        if status.state != "succeeded":
            raise _refuse(self.RULE, f"{self.PROFILE}.job", f"the {method} {self.PROFILE} training job {job_id} ended "
                          f"{status.state}" + (f" ({status.reason})" if status.reason else ""),
                          "read `gatedtrain project job logs`, fix the cause and run the stage again")
        return backend, job_id


def _jsonl(path: Path, listed: dict, name: str) -> list:
    """The JSON lines of the job's output file `name` (split on "\n" only), checked against the backend's listing."""
    f = listed.get(name)
    if f is None:
        raise _refuse("MM-38", f"smoke.{name}", f"the smoke job wrote no {name}", "rerun smoke with the pack's script")
    data = (path / name).read_bytes()
    if _sha256_bytes(data) != f["sha256"]:
        raise _refuse("MM-38", f"smoke.{name}", f"{name} changed after the job ended", "rerun smoke")
    try:
        return [json.loads(line) for line in data.decode("utf-8").split("\n") if line.strip()]
    except (UnicodeDecodeError, ValueError):
        raise _refuse("MM-38", f"smoke.{name}", f"{name} is not JSON lines", "rerun smoke with the pack's script") \
            from None


def smoke_measures(samples: list, memory: list) -> dict:
    """The MM-38 measurements from train_grpo.py's samples.jsonl lines (TaskReward._log: per step and prompt row,
    `completions`, `reward_mean` and the pack's `completion_sha256`) and memory.jsonl lines (make_memory_callback:
    `step`, `seconds` and MEMORY_KEYS in GB). Raises ValueError on a malformed line."""
    n = 0
    reward_sum = 0.0
    digests: set[str] = set()
    for i, r in enumerate(samples):
        hs = r.get("completion_sha256") if isinstance(r, dict) else None
        k = r.get("completions") if isinstance(r, dict) else None
        if not (isinstance(hs, list) and all(isinstance(h, str) for h in hs) and type(k) is int and k == len(hs)
                and _num(r.get("reward_mean"))):
            raise ValueError(f"samples.jsonl line {i + 1} has no completion hashes, completion count and mean reward")
        n += k
        reward_sum += r["reward_mean"] * k
        digests.update(hs)
    mem = _memory_measures(memory)
    return {"n_samples": n, "n_distinct_completions": len(digests),
            "reward_mean": reward_sum / n if n else 0.0, "all_rewards_zero": n > 0 and reward_sum == 0, **mem}


def _memory_measures(memory: list) -> dict:
    """`peak_gpu_mem_gb`, `steps` and `seconds_per_step` from memory.jsonl lines; ValueError on a malformed line."""
    peaks, seconds, steps = [], [], []
    for i, r in enumerate(memory):
        if not isinstance(r, dict):
            raise ValueError(f"memory.jsonl line {i + 1} is not an object")
        peaks += [r[k] for k in MEMORY_KEYS if _num(r.get(k))]
        seconds += [r["seconds"]] if _num(r.get("seconds")) else []
        steps += [r["step"]] if type(r.get("step")) is int else []
    if not peaks:
        raise ValueError("memory.jsonl holds no GPU memory measurement")
    return {"peak_gpu_mem_gb": max(peaks), "steps": max(steps, default=0),
            "seconds_per_step": sum(seconds) / len(seconds) if seconds else None}


def sft_measures(metrics: list, memory: list, format_rows: list) -> dict:
    """The SFT smoke measurements from metrics.jsonl lines (`step`, `loss`), memory.jsonl lines and format-check.jsonl
    lines (`has_answer_block`; informative). ValueError on a malformed line."""
    losses, nonfinite = [], 0
    for i, r in enumerate(metrics):
        if not isinstance(r, dict):
            raise ValueError(f"metrics.jsonl line {i + 1} is not an object")
        if "loss" not in r:
            continue
        if _num(r["loss"]):
            losses.append(float(r["loss"]))
        else:
            nonfinite += 1
    checked = [r["has_answer_block"] for r in format_rows if isinstance(r, dict) and isinstance(r.get("has_answer_block"), bool)]
    return {"n_loss_points": len(losses), "n_nonfinite_loss": nonfinite,
            "loss_first": losses[0] if losses else None, "loss_last": losses[-1] if losses else None,
            "n_format_checked": len(checked), "answer_block_rate": sum(checked) / len(checked) if checked else None,
            **_memory_measures(memory)}


def sft_reasons(m: dict, memory_limit_gb: float = MEMORY_LIMIT_GB) -> list[str]:
    """The reasons the SFT smoke measurements give, as sentences; [] is a PASS. The answer-block rate is reported, not
    judged: a base that never writes the tag may learn it within the full run."""
    out = []
    if m["n_nonfinite_loss"]:
        out.append(f"{m['n_nonfinite_loss']} logged losses are not finite numbers")
    if m["n_loss_points"] < MIN_LOSS_POINTS:
        out.append(f"only {m['n_loss_points']} loss points (at least {MIN_LOSS_POINTS} are needed to judge)")
    elif not m["loss_last"] < m["loss_first"]:
        out.append(f"the loss did not go down ({m['loss_first']:g} to {m['loss_last']:g})")
    if not m["peak_gpu_mem_gb"] <= memory_limit_gb:                 # also true for NaN
        out.append(f"peak GPU memory {m['peak_gpu_mem_gb']:g} GB is over the bound of {memory_limit_gb:g} GB")
    return out


def smoke_reasons(m: dict, memory_limit_gb: float = MEMORY_LIMIT_GB) -> list[str]:
    """The MM-38 reasons the measurements give, as sentences; [] is a PASS. `memory_limit_gb` is the bound the smoke
    run was judged against (the owner's `memory_limit_gb` parameter, recorded in the smoke record)."""
    out = []
    if m["n_samples"] < MIN_SAMPLES:
        out.append(f"only {m['n_samples']} samples (at least {MIN_SAMPLES} are needed to judge)")
    else:
        if m["all_rewards_zero"]:
            out.append(f"all rewards are 0 across {m['n_samples']} samples (GRPO needs a base that sometimes answers "
                       "right: choose SFT)")
        d = m["n_distinct_completions"]
        if d < 2:
            out.append(f"{d} distinct completion{'' if d == 1 else 's'} across {m['n_samples']} samples")
    if not m["peak_gpu_mem_gb"] <= memory_limit_gb:                 # also true for NaN
        out.append(f"peak GPU memory {m['peak_gpu_mem_gb']:g} GB is over the bound of {memory_limit_gb:g} GB")
    return out


class Smoke(_JobStage):
    """The recipe's smoke profile as a GPU job of its method, then MM-38. GRPO: refused when every reward is 0, when
    fewer than 2 distinct completions appear across `MIN_SAMPLES` samples, or when the peak GPU memory is over the bound
    (`memory_limit_gb`, by default gatedtrain's). SFT: refused when a logged loss is not finite, when fewer than
    `MIN_LOSS_POINTS` losses are logged or the last is not below the first, or over the memory bound."""

    name = "task_smoke"
    inputs = {"base": SCHEMA_MODEL_REF, "train_set": SCHEMA_TRAIN_SET, "recipe": SCHEMA_RECIPE}
    outputs = {"smoke": SCHEMA_SMOKE}
    trains = False
    PROFILE = "smoke"
    RULE = "MM-38"

    def plan(self, ctx: StageContext) -> Proposal:
        p = self._params(ctx)
        self._base(ctx, hashes=False)
        recipe, ts = self._recipe(ctx)
        judged = ("all-zero rewards, one repeated completion" if recipe["method"] == "grpo"
                  else "a non-finite or non-decreasing loss")
        return Proposal(self.name, f"smoke-train {recipe['smoke_steps']} {recipe['method'].upper()} steps on "
                        f"{ts['n']} rows in {p['image']}; refuse {judged} or peak GPU memory over "
                        f"{p['memory_limit_gb']:g} GB", {}, self._estimate(recipe["method"]))

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        backend, job_id = self._run_job(ctx)
        method = ctx.project.read_artifact(ctx.inputs["recipe"])["method"]
        arts = backend.artifacts(job_id)
        listed = {f["path"]: f for f in arts["files"]}
        top = Path(arts["output_dir"])
        memory = _jsonl(top, listed, "memory.jsonl")
        try:
            if method == "grpo":
                m = smoke_measures(_jsonl(top, listed, "samples.jsonl"), memory)
            else:
                fmt = _jsonl(top, listed, "format-check.jsonl") if "format-check.jsonl" in listed else []
                m = sft_measures(_jsonl(top, listed, "metrics.jsonl"), memory, fmt)
        except ValueError as exc:
            raise _refuse("MM-38", "smoke", f"the smoke output cannot be judged: {exc}",
                          f"rerun smoke with the pack's train_{method}.py") from None
        bound = self._params(ctx)["memory_limit_gb"]
        reasons = smoke_reasons(m, bound) if method == "grpo" else sft_reasons(m, bound)
        if reasons:
            raise _refuse("MM-38", "smoke", f"the smoke run {job_id} is degenerate or over the memory bound: "
                          f"{'; '.join(reasons)}",
                          "change the recipe, the data or the base model so the smoke run learns within the GPU's memory")
        m.pop("all_rewards_zero", None)
        out = {**_meta(SCHEMA_SMOKE), "verdict": "PASS", "reasons": [], "method": method, "job_id": job_id, **m,
               "memory_unit": "GB (10^9 bytes)",
               "memory_limit_gb": bound,
               "owner_memory_limit_gb": self._params(ctx)["owner_memory_limit_gb"],
               "base_sha256": ctx.inputs["base"].sha256, "train_set_sha256": ctx.inputs["train_set"].sha256,
               "recipe_sha256": ctx.inputs["recipe"].sha256}
        return {"smoke": ctx.project.write_artifact(ctx.stage or self.name, "smoke", out, SCHEMA_SMOKE)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        s = ctx.project.read_artifact(outputs["smoke"])
        try:
            bound = s["memory_limit_gb"]
            if not (_num(bound) and 0 < bound <= launch.owner_gpu_mem_limit_gb()):
                raise TypeError("memory_limit_gb")        # not a bound the owner's host allows (it may have been lowered)
            if s.get("method") == "grpo":
                again = smoke_reasons({**s, "all_rewards_zero": s.get("reward_mean") == 0}, bound)
            elif s.get("method") == "sft":
                again = sft_reasons(s, bound)
            else:
                again = ["the smoke record names no method"]
            recipe = ctx.project.read_artifact(ctx.inputs["recipe"])
            if s.get("method") != recipe.get("method") or s.get("steps") != recipe.get("smoke_steps"):
                again = again + ["the record's method or step count is not the recipe's"]
            for key in ("base", "train_set", "recipe"):
                if s.get(f"{key}_sha256") != ctx.inputs[key].sha256:
                    again = again + [f"the record was made for another {key}"]
        except (KeyError, TypeError, ValueError):
            again = ["incomplete record"]
        if s.get("verdict") != "PASS" or s.get("reasons") != [] or again:
            return [Problem("MM-38", "smoke.verdict", "the smoke record is not a PASS its measurements support",
                            "rerun smoke")]
        return []


class Train(_JobStage):
    """The recipe's full profile (its method and budget) as a GPU job after a smoke PASS of the same inputs; the
    candidate is the last checkpoint's six deployable files, handed off by the backend (each `o+r` in `o+x`
    directories)."""

    name = "task_train"
    params = _JobStage.params - {"memory_limit_gb"}          # the memory bound is the smoke stage's
    inputs = {"base": SCHEMA_MODEL_REF, "train_set": SCHEMA_TRAIN_SET, "recipe": SCHEMA_RECIPE,
              "smoke": SCHEMA_SMOKE}
    outputs = {"model": SCHEMA_MODEL_REF}
    trains = True
    PROFILE = "full"
    RULE = "TASK-6"

    def _smoke_passed(self, ctx: StageContext) -> None:
        s = _read(ctx, "smoke", "MM-38")
        if s.get("verdict") != "PASS":
            raise _refuse("MM-38", "inputs.smoke", "the smoke run did not pass", "rerun task_smoke")
        for key in ("base", "train_set", "recipe"):
            if s.get(f"{key}_sha256") != ctx.inputs[key].sha256:
                raise _refuse("MM-38", "inputs.smoke", f"the smoke run passed with another {key} than this "
                              "training run's", "rerun task_smoke on these inputs")
        bound = s.get("memory_limit_gb")           # the bound it was judged against must still be one the owner allows
        if not (_num(bound) and 0 < bound <= launch.owner_gpu_mem_limit_gb()):
            raise _refuse("MM-38", "inputs.smoke", f"the smoke run was judged against a memory bound ({bound!r} GB) "
                          "that the host's gpu_mem_limit_gb no longer allows", "rerun task_smoke")

    def plan(self, ctx: StageContext) -> Proposal:
        self._smoke_passed(ctx)
        p = self._params(ctx)
        self._base(ctx, hashes=False)
        recipe, ts = self._recipe(ctx)
        return Proposal(self.name, f"{recipe['method'].upper()}-train {recipe['budget_value']} "
                        f"{recipe['budget_unit']} (budget {recipe['budget']}, learning rate {recipe['learning_rate']:g}) "
                        f"on {ts['n']} rows in {p['image']}; the candidate is the last checkpoint", {},
                        self._estimate(recipe["method"]))

    def run(self, ctx: StageContext, decision: dict) -> dict[str, ArtifactRef]:
        self._smoke_passed(ctx)
        backend, job_id = self._run_job(ctx)
        paths = {f["path"] for f in backend.artifacts(job_id)["files"]}
        cuts = {int(m.group(1)) for p in paths if "/" in p
                for m in [_CHECKPOINT.fullmatch(p.split("/", 1)[0])] if m}
        if not cuts:
            raise _refuse("TASK-6", "train.checkpoints", f"the training job {job_id} wrote no checkpoint-<N> directory",
                          "read `gatedtrain project job logs` and run the stage again")
        last = max(cuts)
        missing = [n for n in DEPLOYABLE if f"checkpoint-{last}/{n}" not in paths]
        if missing:
            raise _refuse("TASK-6", f"train.checkpoint-{last}", f"the last checkpoint checkpoint-{last} of job {job_id} "
                          f"lacks {', '.join(missing)}", "fix the training script's save and run the stage again")
        files = backend.hand_off(job_id, [f"checkpoint-{last}/{n}" for n in DEPLOYABLE])
        model = {**_meta(SCHEMA_MODEL_REF), "generator": GENERATOR, "label": "candidate", "job_id": job_id,
                 "checkpoint": last, "files": files, "base_sha256": ctx.inputs["base"].sha256,
                 "recipe_sha256": ctx.inputs["recipe"].sha256, "smoke_sha256": ctx.inputs["smoke"].sha256}
        return {"model": ctx.project.write_artifact(ctx.stage or self.name, "model", model, SCHEMA_MODEL_REF)}

    def check(self, ctx: StageContext, outputs: dict[str, ArtifactRef]) -> list[Problem]:
        fix = "rerun task_train"
        m = ctx.project.read_artifact(outputs["model"])
        if m.get("generator") != GENERATOR or m.get("label") != "candidate":
            return [Problem("TASK-6", "model", f"the model is not a {GENERATOR} candidate", fix)]
        for key in ("base", "recipe", "smoke"):
            if m.get(f"{key}_sha256") != ctx.inputs[key].sha256:
                return [Problem("TASK-6", "model", f"the candidate was not trained from this {key}", fix)]
        recipe = ctx.project.read_artifact(ctx.inputs["recipe"])
        if recipe.get("method") == "grpo" and m.get("checkpoint") != recipe.get("budget_value"):
            return [Problem("TASK-6", "model.checkpoint", "the checkpoint is not the last cut of the recipe's budget",
                            fix)]
        try:
            d = _model_files(m, "model", "TASK-6", fix)
        except Refused as exc:
            return list(exc.problems)
        if d.name != f"checkpoint-{m.get('checkpoint')}":
            return [Problem("TASK-6", "model.files", "the files are not those of the recorded checkpoint", fix)]
        bad = _changed_files(m) + [Path(f["path"]).name for f in m["files"] if os.path.exists(f["path"])
                                   and not os.lstat(f["path"]).st_mode & stat.S_IROTH]
        if bad:
            return [Problem("TASK-6", "model.files", f"{', '.join(sorted(set(bad)))}: not the listed file readable by "
                            "other users", fix)]
        return []
