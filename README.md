# gatedtrain-pack-text-task

A scenario pack for [gatedtrain](https://github.com/gatedtrain/gatedtrain) that takes **your own labelled text task**
through the AI-native pipeline on one GPU: your rows `{"input": ..., "label": ...}` are split into a sealed test set
(held by the keeper) and a training part, a model is trained on the training part with **GRPO or SFT**, and the keeper
scores the base and the new model on the sealed items and signs a report (PASS, FAIL or INCONCLUSIVE).

Status: version 0.1.0 is **in development**. Everything here is tested on the CPU with fakes (the pack's tests include
GRPO and SFT end to end through gatedtrain's test keeper). The training scripts have **not been run on a GPU yet**; the
first GPU run is the release gate, and its record will be linked here.

It is derived from [gatedtrain-pack-text-gsm8k](https://github.com/gatedtrain/gatedtrain-pack-text-gsm8k), which stays
as it is (its task, scorer and published evidence are GSM8K's).

## What your data must look like

One JSON object per line, at most 64 MiB (gatedtrain's limit):

```json
{"input": "Which area should this ticket go to? Options: billing, login, other. Ticket: ...", "label": "login"}
```

- **The task is part of every `input`.** The pack only adds the answer format: it appends "give your final answer
  inside `<answer></answer>` tags" to your input and trains the model to end with `<answer>LABEL</answer>`.
- A label is **one non-empty line of text** (at most 512 characters, no `<answer>` tag in it), or a **number**. Rows
  that break this are refused by row index; nothing is dropped silently. Check a file first, without writing anything:
  `gatedtrain-pack-text-task-check data.jsonl [--scorer NAME]` prints counts and the row indexes, never content.
- The keeper removes duplicate inputs before it splits the data. About 800 distinct rows or more are needed for a
  conclusive result (the sealed part is at most half of the data, and about 400 sealed items detect a gain of 0.10).

## The metric: a library scorer, chosen by the person

The deciding scorer is one of gatedtrain's **library** scorers, registered at `preregister` and confirmed by the person
(a person types `yes` in `gatedtrain-agent do`, or runs `gatedtrain keeper confirm`):

| Scorer | Labels | Counts a hit when |
|---|---|---|
| `exact_match` | text | the answer equals the label exactly |
| `normalised_match` | text | the answers are equal after Unicode, case and whitespace normalisation |
| `numeric_match` | numbers | the number is within `rel_tol`/`abs_tol` of the label |

`set_f1` and `field_f1` need JSON answers and are **not offered** in 0.1 (a registration that names one is refused
before any GPU time is spent). The model's text inside the last well-formed `<answer>...</answer>` block is the
prediction; no block means an empty prediction, which scores 0. The batch generator writes **only that extracted text**
into the keeper's records, never the model's full output.

The training reward is a small re-implementation of the same three comparisons (`answer.py`); a test compares it with
the library scorers on every prediction in a table. A PASS therefore shows that what was trained transfers to the held
out items under the scorer you chose, with the reward and the metric agreeing; it does not show the answers are "better"
in any other sense.

## What an agent may choose (and what it may not)

`gatedtrain-agent` or any MCP client may pass these as the stage's `decision`; each stage's `plan` lists the allowed
values, and anything else is refused (rule TASK-3) before anything runs:

| Stage | Choice | Values |
|---|---|---|
| `choose_task_and_base` | `base` | the bases the owner enabled in `bases.lock.json` (today only `qwen3-0.6b`, the only default) |
| `write_recipe` | `method` | `grpo` or `sft`; **required** (there is no default method in development) |
| `write_recipe` | `learning_rate` | GRPO: 2e-6, 5e-6 (default), 1e-5; SFT: 1e-5, 2e-5 (default), 5e-5 |
| `write_recipe` | `budget` | `small` or `standard` (default): GRPO 50 or 100 steps; SFT 1 or 3 epochs |

The scorer, its parameters and the margin are **not** the agent's: they come from the person (`gatedtrain-agent do
--scorer NAME [--scorer-param KEY=NUMBER] [--margin X]`). The recipe stage reads the scorer from the signed registration.
Adding a base model is an owner-side, recorded act: a commit that edits `bases.lock.json` (commit, file hashes,
provenance); the pack never downloads anything.

GRPO needs a base that already answers right some of the time and at least 32 training rows per step; SFT fits a new
output format with few rows. The smoke run judges GRPO by rewards and varied completions, SFT by a finite, falling loss,
and both by peak GPU memory.

## Install and host steps (yours; the pack changes nothing on the host)

```sh
pip install gatedtrain-pack-text-task
gatedtrain setup check
```

You need: a rootless Docker for your user and a GPU of about 24 GB (`gatedtrain setup check` names each prerequisite and
who fixes it); the CUDA image the pack names in `job.py` (`IMAGE`, pinned by digest) in your daemon; the runtime venv
built from `runtime/uv.lock`; the keeper's eval venv from `eval-requirements.txt`; the base model downloaded at the
commit in `bases.lock.json` (the pack checks every file against the lock's hashes). The text in `job.py` shows the venv
build command; the host file's `[packs.text-task] runtime_dir` points at the runtime directory. Where your gatedtrain
has it, `gatedtrain setup guide --pack text-task --base-dir qwen3-0.6b=<dir> --image <ref>` prints the next steps and
this pack's `pipeline.yaml` with what it can discover filled in.

Console scripts: `gatedtrain-pack-text-task-check` (check your data) and `gatedtrain-pack-text-task-gen` (the
procedurally generated demo task below). Entry points: scenario `text-task`; stages `task_profile_data`,
`task_choose_task_and_base`, `task_build_train_set`, `task_write_recipe`, `task_smoke`, `task_train`; adapters
`text-task-grpo` and `text-task-sft`.

## Demo tasks without licence questions

`gatedtrain-pack-text-task-gen --rows 1600 --seed 1 --offset 1 --out data.jsonl` writes support-ticket routing rows
(six areas) from word lists; all text is generated. Draws from different `--offset` blocks never share a row, so a pilot
measurement of the base model, a GRPO run and an SFT run each get their own data and their own sealed set. A result on
this data is **in-distribution generalisation over one fixed template family**, nothing about other text. The routing
task is easy: both methods reach 1.000 on it.

`--task mixed` writes a harder task: four skills in equal shares, each with an exact answer: the total of an order
(2 to 4 lines of quantity x price), the weekday a number of days after a given weekday, how many times an item appears
in a list, and the highest-priority area a ticket mentions (the priority order is in the prompt). All rows, training and
sealed alike, come from the same four skills and value ranges: the keeper splits a file at random, so nothing can be
held out inside one project; the difficulty is the skills (a few steps of computation or a rule), not a shift of the
distribution. Four blocks keep a pilot evaluation draw (`--offset 0`), the GRPO draw (`1`), the SFT draw (`2`) and a
pilot training draw (`3`) apart; at most 2,500 rows per draw.

## Keeper modes: say which one produced a result

The keeper's mode is observed by gatedtrain and printed in the report. With a **same-user** keeper (the sudo-free quick
start) the procedure is followed but the sealed data is not protected from anything running as your own account,
including an agent with a shell. For an **agent-operated** project use a **separate-user** keeper (one sudo) when you
need the claim that the agent could not read the sealed items or grade itself; a same-user result is a consistency
result and must be described as that.

## Known limits (0.1.0)

- Not run on a GPU yet (see Status); the SFT script and the GRPO changes are checked by fakes and dry runs only.
- Two scorers' families only (text and numbers); one base model; greedy decoding by default, as the GSM8K pack.
- The keeper's records hold the extracted answer, not the model's full output, and the gate's AN-26 determinism check
  compares extracted answers.
- `runtime/uv.lock` is the GSM8K pack's lock verbatim and still lists `math-verify`, which these scripts do not use.
- The default method is chosen only after both end-to-end runs have passed.

## License

Apache-2.0 (see `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`).
