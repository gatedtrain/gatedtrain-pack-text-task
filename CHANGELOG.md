# Changelog

## Unreleased

Fixed: a directory (or other non-regular path) where a base-model file is expected is now refused with the TASK-2 message
"<name> is not a regular file" instead of raising `IsADirectoryError` from `_sha256_path`.

Documentation (README): the install line is the git tag (the pack is not on PyPI; the old `pip install
gatedtrain-pack-text-task` line failed), with the virtual-environment steps, the Python versions and `git` as a
prerequisite; `uv` and `hf` in the list of what you need; a section "Download the base model" (tool, command, files,
1.5 GB); a section "The order of the steps" with the warning that a project created before the model download is dead
(AN-5); how to save the guide's pipeline file; the generator's `--offset` range (0 to 3). Tests: `tests/test_readme.py`.

## 0.1.0

First version: the generic text-task pack, derived from gatedtrain-pack-text-gsm8k 0.3.2. A library scorer chosen by
the person at the metric checkpoint; GRPO and SFT; decision schemas (base, method, learning rate, budget) enumerated in
each stage's plan; the base list as a lock file; a procedural demo task and a data check. Run end to end on one GPU
(one run per method and task). Known limits: README, "Known limits".

Also: `gatedtrain-pack-text-task-gen --task mixed`, a harder generated task of four skills (README, "Demo tasks").

No default method, by decision: a `write_recipe` decision without `method` is refused with a message (and a plan note)
that states both options and the trade-off. README, "Choosing the method", has the GRPO and SFT comparison on the `mixed`
task (one run per method) with its limits. The GPU-hour estimates of the jobs are the measured ones.

Needs `gatedtrain>=0.8.1,<0.9` (the README names `gatedtrain setup guide`, new in 0.8.1).

Known limits of this release:

- A same-user keeper follows the procedure but does not protect the sealed data from your own account: a PASS is a
  consistency result, and `gatedtrain verify` exits 1 for it by design. Use a separate-user keeper for the claim that an
  agent could not read the sealed items.
- No default method: `write_recipe` refuses a decision without `method`. The one comparison measured (the `mixed`
  task) is one run per method, with different draws and budgets, in-distribution, so it does not say which method is
  better in general (README, "Choosing the method").
- `gatedtrain keeper confirm` shows the same plan sentence whatever the scorer parameters and margin are: a design
  defect of the framework, still open; the person's metric is passed with `gatedtrain-agent do --scorer ...`.
- One GPU type, one base model (Qwen3-0.6B), greedy decoding, two scorer families; the CUDA image digest is in `job.py`.
