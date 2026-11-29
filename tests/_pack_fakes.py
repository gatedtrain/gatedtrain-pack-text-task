"""Fake container work for the pack's tests: what the training jobs and the keeper's inference container write.

- `play_training` plays `train_grpo.py` or `train_sft.py` in a job's container (by the script named in argv): GRPO writes
  `samples.jsonl` through the script's own `TaskReward._log`, `memory.jsonl` with the memory callback's keys and
  `checkpoint-<N>/` directories whose files come out 0600; SFT writes `metrics.jsonl`, `memory.jsonl`,
  `format-check.jsonl` (smoke) and the epoch cuts; then (with `chmod`) the script's own `chmod_checkpoint` is applied.
  A model file holds `<profile> step <N> <name>`, so the full run's `model.safetensors` starts with `full step`.
- `play_inference` plays `generate_vllm.py` in the keeper's inference container: one canonical prediction line per
  seed and item in `/out/predictions.jsonl`: the item's label text for a model whose `model.safetensors` starts with
  `full step` (the candidate), and "wrong" for any other model (the base) except on every tenth item (by a hash of its
  input), which the base gets right: the paired differences then vary, since a zero-width interval is never PASS
  (gatedtrain `gates`, design 05 section 3.6). That is what the real generator writes after
  its extraction. The labels come from an intake data file (`{"input", "label"}` lines) keyed by input, since the
  container's items carry inputs only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from gatedtrain_pack_text_task import answer, job

SIX = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
       "chat_template.jinja")
CANDIDATE_MARK = b"full step"
# The files of Qwen/Qwen3-0.6B at the pinned commit c1899de: no chat_template.jinja, the template is the string field
# `chat_template` of tokenizer_config.json.
HF_FILES = ("config.json", "generation_config.json", "LICENSE", "merges.txt", "model.safetensors",
            "tokenizer_config.json", "tokenizer.json", "vocab.json")
HF_TEMPLATE = ("{%- for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content }}<|im_end|>\n"
               "{%- endfor %}{%- if add_generation_prompt %}<|im_start|>assistant\n{%- if enable_thinking is defined "
               "and enable_thinking is false %}<think>\n\n</think>\n\n{%- endif %}{%- endif %} — café")


def write_hf_hub(hub: Path, template=HF_TEMPLATE) -> None:
    """A model directory in the layout of the real hub download (HF_FILES): `tokenizer_config.json` carries
    `chat_template` (left out when `template` is None), a Qwen3 `config.json`, the other files placeholders."""
    hub.mkdir(parents=True, exist_ok=True)
    for name in HF_FILES:
        (hub / name).write_text(f"hub {name}\n")
    (hub / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    tok = {"tokenizer_class": "Qwen2Tokenizer", "model_max_length": 131072}
    if template is not None:
        tok["chat_template"] = template
    (hub / "tokenizer_config.json").write_text(json.dumps(tok, ensure_ascii=False, indent=2), encoding="utf-8")


def _load(name: str, extra_path: Path | None = None):
    spec_ = importlib.util.spec_from_file_location(f"pack_{name}_for_fakes", job.SCRIPTS[name])
    mod = importlib.util.module_from_spec(spec_)
    if extra_path is not None:
        sys.path.insert(0, str(extra_path))
    try:
        spec_.loader.exec_module(mod)
    finally:
        if extra_path is not None:
            sys.path.remove(str(extra_path))
    return mod


SCRIPT = _load("grpo")                                       # the pack's scripts by path (standard library only at import)
SFT_SCRIPT = _load("sft", job.PACKAGE_DIR)
FAKE_SFT_STEPS_PER_EPOCH = 4


def write_lock(path: Path, hub: Path, *, base_id: str = "qwen3-0.6b", enabled: bool = True,
               with_template: bool = False) -> None:
    """A base lock whose pinned hashes are those of the fake hub download's files (the real lock pins the real ones)."""
    names = ["config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
    if with_template:
        names.append("chat_template.jinja")
    files = {n: hashlib.sha256((hub / n).read_bytes()).hexdigest() for n in names}
    doc = {"schema_version": 1, "bases": [{
        "id": base_id, "enabled": enabled, "hub_repo": "Qwen/Qwen3-0.6B", "commit": "c" * 40,
        "architecture": "Qwen3ForCausalLM", "licence": "Apache-2.0", "files": files, "added_by": "tests",
        "added_on": "2026-11-29", "provenance": "hashes of the fake hub files of the test layout"}]}
    path.write_text(json.dumps(doc))


def _cut(out: Path, profile: str, step: int, chmod: bool) -> None:
    cut = out / f"checkpoint-{step}"
    os.mkdir(cut, 0o700)
    for name in SIX + ("optimizer.pt", "trainer_state.json"):
        fd = os.open(cut / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, f"{profile} step {step} {name}\n".encode())
        os.close(fd)
    os.chmod(cut, 0o700)
    if chmod:
        SCRIPT.chmod_checkpoint(cut)


def _memory(out: Path, step: int, peak_gb: float) -> None:
    with open(out / "memory.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"step": step + 1, "utc": "2026-11-23T00:00:00Z", "seconds": 40.0,
                            "device_used_gb_at_step_end": 12.0, "torch_max_allocated_gb": 10.0,
                            "torch_max_reserved_gb": peak_gb if step == 3 else 11.0}) + "\n")


def play_training(run_spec, host_path, *, rewards=(1.0, 0.0) * 4, texts=None, peak_gb=19.8, chmod=True,
                  losses=None, format_rows=None) -> int:
    """The files `train_grpo.py` or `train_sft.py` writes at the top of /out (module docstring). `losses`: the SFT
    run's logged losses (default: falling from 2.0); `format_rows`: its format-check lines."""
    argv = list(run_spec.argv)
    profile = argv[argv.index("--profile") + 1]
    budget = argv[argv.index("--budget") + 1]
    method = "sft" if "/inputs/train_sft.py" in argv else "grpo"
    out = host_path("/out")
    assert host_path("/inputs/base-model/model.safetensors").is_file()
    assert host_path("/inputs/recipe.json").is_file()
    if method == "grpo":
        steps = 10 if profile == "smoke" else job.BUDGETS["grpo"][budget]
        save = 5 if profile == "smoke" else 25
        reward = SCRIPT.TaskReward(out / "samples.jsonl", 8, "exact_match", {}, answer)
        for step in range(steps):
            rows = [r for r in range(2) for _ in range(8)]
            step_texts = texts or [f"step {step} row {r} completion {i}" for r in range(2) for i in range(8)]
            reward._log(rows=rows, rewards=list(rewards) * 2, state=SimpleNamespace(global_step=step, epoch=0.0),
                        texts=step_texts)
            _memory(out, step, peak_gb)
            if (step + 1) % save == 0:
                _cut(out, profile, step + 1, chmod)
    else:
        steps = 20 if profile == "smoke" else FAKE_SFT_STEPS_PER_EPOCH * job.BUDGETS["sft"][budget]
        cuts = {10, 20} if profile == "smoke" else {FAKE_SFT_STEPS_PER_EPOCH * e for e in
                                                    range(1, job.BUDGETS["sft"][budget] + 1)}
        for step in range(steps):
            loss = losses[step % len(losses)] if losses else 2.0 - 0.05 * step
            SFT_SCRIPT.common.append_jsonl(out / "metrics.jsonl", {"step": step + 1, "loss": loss})
            _memory(out, step, peak_gb)
            if step + 1 in cuts:
                _cut(out, profile, step + 1, chmod)
        if profile == "smoke":
            for row in (format_rows if format_rows is not None else [{"completion_sha256": "0" * 64,
                                                                      "has_answer_block": True}] * 8):
                SFT_SCRIPT.common.append_jsonl(out / "format-check.jsonl", row)
    print("trained", method, profile)
    return 0


def labels_by_input(data: Path) -> dict:
    """`{input: label}` of an intake data file (split on "\\n" only)."""
    return {row["input"]: row["label"] for row in
            (json.loads(line) for line in data.read_text(encoding="utf-8").split("\n") if line)}


def play_inference(run_spec, host_path, labels: dict, sampler_log: Path | None = None) -> int:
    """The predictions `generate_vllm.py` writes (module docstring); exit 2 for a sampler that keeps thinking on. With
    `sampler_log`, the sampler document the keeper passed is appended to it as one JSON line."""
    argv = list(run_spec.argv)
    arg = lambda flag: host_path(argv[argv.index(flag) + 1])          # noqa: E731
    doc = json.loads(arg("--sampler").read_text(encoding="utf-8"))
    if sampler_log is not None:
        with open(sampler_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(doc, sort_keys=True) + "\n")
    if doc["sampler"].get("enable_thinking") is not False:
        return 2
    items = [json.loads(line) for line in arg("--items").read_text(encoding="utf-8").split("\n") if line]
    candidate = (arg("--model") / "model.safetensors").read_bytes().startswith(CANDIDATE_MARK)
    lines = []
    for seed in doc["seeds"]:
        for item in items:
            right = candidate or hashlib.sha256(item["input"].encode()).digest()[0] % 10 == 0
            text = answer.label_text(labels[item["input"]]) if right else "wrong"
            lines.append(json.dumps({"item_id": item["item_id"], "prediction": text, "seed": seed}, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                    allow_nan=False))
    (arg("--out") / "predictions.jsonl").write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return 0
