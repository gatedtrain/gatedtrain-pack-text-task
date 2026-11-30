#!/usr/bin/env python
"""TRL supervised fine-tuning for the gatedtrain text-task pack (gatedtrain-pack-text-task).

Plain TRL SFTTrainer (trl 1.16.0, transformers 5.17.0), prompt-completion format with completion-only loss: the
prompt is the pack's prompt file applied to the row's input as the only user message, the completion is
`<answer>LABEL</answer>`, both through the checkpoint's chat template with `enable_thinking=False` (the same
rendering the batch generator uses at evaluation). Helpers and the file layout of the outputs are those of
`train_grpo.py`, which is mounted beside this script and imported (it imports only the standard library at module
level); the learning rate and the budget are the pack's enumerated grids.

Outputs in --out: those of train_grpo.py, plus `metrics.jsonl` (one line per logged step: step, loss) and
`format-check.jsonl` (the smoke profile: greedy completions of a few training prompts, whether each holds an answer
block; informative, not a gate).

Usage (inside the container):
  python train_sft.py --profile smoke --out /out
  python train_sft.py --profile full --budget standard --learning-rate 2e-5 --out /out
  python train_sft.py --profile smoke --out DIR --dry-run   # CPU only: config, dataset, run_args.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_grpo as common  # noqa: E402  (the sibling script; standard library only at module level)

DEFAULT_MODEL = common.DEFAULT_MODEL
DEFAULT_TRAIN = common.DEFAULT_TRAIN
DEFAULT_PROMPT = common.DEFAULT_PROMPT
ANSWER_OPEN, ANSWER_CLOSE = "<answer>", "</answer>"      # the pack's answer protocol (tests/test_single_source.py)
COMMON = {
    "per_device_train_batch_size": 8,
    "gradient_accumulation_steps": 2,
    "learning_rate": 2.0e-5,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "warmup_steps": 0.05,                 # transformers 5: a value below 1 is a ratio of the total steps
    "max_length": 512,
    "seed": 42,
}
# The pack's enumerated choices (decision schema of the recipe stage); job.py mirrors them (tests/test_single_source.py).
PROFILES = {
    "smoke": {"max_steps": 20, "save_steps": 10},
    "full": {},
}
BUDGET_EPOCHS = {"small": 1, "standard": 3}
LEARNING_RATES = (1.0e-5, 2.0e-5, 5.0e-5)
FORMAT_CHECK_ROWS = 8
FORMAT_CHECK_NEW_TOKENS = 64


def load_rows(train_file: Path, prompt_file: Path) -> list[dict]:
    """Prompt-completion rows; the chat-template switch travels with every row (TRL reads `chat_template_kwargs`)."""
    template = prompt_file.read_text(encoding="utf-8")
    rows = []
    with open(train_file, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            label = rec["label"] if isinstance(rec["label"], str) else repr(rec["label"])
            rows.append({
                "prompt": [{"role": "user", "content": template.format(rec["input"])}],
                "completion": [{"role": "assistant", "content": f"{ANSWER_OPEN}{label}{ANSWER_CLOSE}"}],
                "chat_template_kwargs": {"enable_thinking": False},
            })
    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--profile", choices=sorted(PROFILES), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--train-file", type=Path, default=Path(DEFAULT_TRAIN))
    p.add_argument("--prompt-file", type=Path, default=Path(DEFAULT_PROMPT))
    p.add_argument("--recipe", type=Path, default=Path(common.DEFAULT_RECIPE))
    p.add_argument("--budget", choices=sorted(BUDGET_EPOCHS), default="standard", help="the full profile's epochs")
    p.add_argument("--learning-rate", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--dry-run", action="store_true", help="build config and dataset, write run_args.json, stop")
    return p.parse_args(argv)


def resolve_settings(args, n_rows: int) -> dict:
    s = dict(COMMON)
    s.update(PROFILES[args.profile])
    if args.profile == "full":
        s["num_train_epochs"] = BUDGET_EPOCHS[args.budget]
    for key in ("learning_rate", "seed"):
        if getattr(args, key) is not None:
            s[key] = getattr(args, key)
    if s["learning_rate"] not in LEARNING_RATES:
        raise SystemExit(f"learning_rate {s['learning_rate']!r} is not one of {LEARNING_RATES}")
    batch = s["per_device_train_batch_size"] * s["gradient_accumulation_steps"]
    if n_rows < 1:
        raise SystemExit("no training rows")
    steps_per_epoch = max(1, -(-n_rows // batch))               # the Trainer rounds up
    s["steps_per_epoch"] = steps_per_epoch
    s["total_steps"] = s.get("max_steps") or steps_per_epoch * s["num_train_epochs"]
    return s


def build_config(s: dict, out: Path, dry_run: bool = False):
    from trl import SFTConfig

    device_args = {"use_cpu": True, "bf16": False} if dry_run else {"bf16": True}
    schedule = ({"max_steps": s["max_steps"], "save_strategy": "steps", "save_steps": s["save_steps"]}
                if "max_steps" in s else {"num_train_epochs": s["num_train_epochs"], "save_strategy": "epoch"})
    return SFTConfig(
        **device_args, **schedule,
        output_dir=str(out),
        save_total_limit=None,
        save_only_model=False,
        logging_steps=1,
        report_to="none",
        seed=s["seed"],
        data_seed=s["seed"],
        dataloader_num_workers=0,
        per_device_train_batch_size=s["per_device_train_batch_size"],
        gradient_accumulation_steps=s["gradient_accumulation_steps"],
        learning_rate=s["learning_rate"],
        weight_decay=s["weight_decay"],
        max_grad_norm=s["max_grad_norm"],
        warmup_steps=s["warmup_steps"],
        lr_scheduler_type="linear",
        max_length=s["max_length"],
        completion_only_loss=True,
        packing=False,
        model_init_kwargs={"dtype": "float32"},   # fp32 master weights; bf16 autocast (device_args)
        gradient_checkpointing=True,
        disable_tqdm=True,
    )


def make_metrics_callback(path: Path):
    from transformers import TrainerCallback

    class MetricsCallback(TrainerCallback):
        """One line per logged step with its loss, at the top of --out (the smoke judge reads it)."""

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                common.append_jsonl(path, {"step": int(state.global_step), "loss": logs["loss"]})

    return MetricsCallback()


def check_no_rows_dropped(n_rows: int, n_kept: int) -> None:
    """TRL drops a row whose completion falls outside `max_length` (the whole completion is masked): refuse instead of
    training silently on fewer rows."""
    if n_kept != n_rows:
        raise SystemExit(f"{n_rows - n_kept} of {n_rows} training rows were dropped by the tokenizer step (their "
                         f"answer does not fit max_length {COMMON['max_length']} tokens after the input): shorten the "
                         "inputs or use fewer, shorter rows")


def format_check(trainer, rows: list[dict], out: Path) -> None:
    """Greedy completions of a few training prompts after smoke training: is the answer protocol learned at all?
    Informative only; a failure here is recorded, never raised."""
    import hashlib

    import torch

    path = out / "format-check.jsonl"
    try:
        tok, model = trainer.processing_class, trainer.model
        model.eval()
        for row in rows[:FORMAT_CHECK_ROWS]:
            text = tok.apply_chat_template(row["prompt"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            ids = tok(text, return_tensors="pt").to(model.device)
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=FORMAT_CHECK_NEW_TOKENS, do_sample=False)
            completion = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
            common.append_jsonl(path, {"completion_sha256": hashlib.sha256(
                completion.encode("utf-8", "surrogatepass")).hexdigest(),
                "has_answer_block": ANSWER_OPEN in completion and ANSWER_CLOSE in completion})
    except Exception as exc:  # noqa: BLE001 - recorded, not raised
        common.append_jsonl(path, {"error": type(exc).__name__})


def main(argv=None) -> int:
    args = parse_args(argv)
    out = args.out.resolve()
    attempt = common.prepare_out(out)
    common.write_env_freeze(out)          # before torch / trl imports (MM-33)
    rows = load_rows(args.train_file, args.prompt_file)
    settings = resolve_settings(args, len(rows))
    config = build_config(settings, out, dry_run=args.dry_run)
    run_args = {
        "schema": "gatedtrain_pack_text_task.trl_sft_run_args",
        "schema_version": "1.0",
        "profile": args.profile,
        "dry_run": args.dry_run,
        "attempt": attempt,
        "model_name_or_path": args.model,
        "train_file_sha256": common.sha256_file(args.train_file),
        "prompt_file_sha256": common.sha256_file(args.prompt_file),
        "recipe_sha256": common.sha256_file(args.recipe) if args.recipe.exists() else None,
        "rows": len(rows),
        "settings": settings,
        "seed": config.seed,
        "sft_config": json.loads(json.dumps(config.to_dict(), default=str)),
        "created_at": common.utc_now(),
    }
    (out / "run_args.json").write_text(json.dumps(run_args, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.dry_run:
        print(json.dumps({"out": str(out), "rows": len(rows), "settings": settings}, indent=2))
        return 0

    from datasets import Dataset
    from trl import SFTTrainer

    trainer = SFTTrainer(
        model=args.model, args=config, train_dataset=Dataset.from_list(rows),
        callbacks=[common.make_memory_callback(out / "memory.jsonl"), make_metrics_callback(out / "metrics.jsonl"),
                   common.make_chmod_callback()],
    )
    check_no_rows_dropped(len(rows), len(trainer.train_dataset))
    trainer.train()
    if args.profile == "smoke":
        format_check(trainer, rows, out)
    common.append_jsonl(out / "attempts.jsonl", {"attempt": attempt, "finished_at": common.utc_now(),
                                                 "global_step": int(trainer.state.global_step)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
