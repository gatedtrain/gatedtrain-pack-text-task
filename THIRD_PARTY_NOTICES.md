# Third-party notices

This pack contains no data set: its demo data is generated from word lists in `datagen.py`, and its test fixtures are
generated rows. The lock files (`runtime/uv.lock`, `eval/uv.lock`, `eval-requirements.txt`) name third-party packages
that are installed from PyPI under their own licenses; nothing of them is copied here.

## Code derived from other gatedtrain projects (Apache-2.0)

- `train_grpo.py` is derived from the recipe gatedtrain-recipe-trl-grpo-gsm8k's `runtime/train_grpo.py`, and the stage,
  job, adapter and batch-generator modules from gatedtrain-pack-text-gsm8k; both are Apache-2.0 projects of the
  gatedtrain authors, under the same license as this pack.
- The GRPO training settings follow the recipe, which follows NeMo RL's GRPO math recipe (NVIDIA CORPORATION &
  AFFILIATES, Apache-2.0); no NeMo RL code is included.

## Models (not distributed)

- Qwen3-0.6B (`Qwen/Qwen3-0.6B`, Alibaba Cloud / Qwen team, Apache-2.0) is the one base the lock names; the pack
  checks the files you downloaded against hashes and copies nothing from the hub itself. Its model card and license
  apply to your copy and to models trained from it.
