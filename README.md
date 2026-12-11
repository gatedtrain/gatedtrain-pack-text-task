# gatedtrain-pack-text-task

A scenario pack for [gatedtrain](https://github.com/gatedtrain/gatedtrain) that takes **your own labelled text task**
through the AI-native pipeline on one GPU: your rows `{"input": ..., "label": ...}` are split into a sealed test set
(held by the keeper) and a training part, a model is trained on the training part with **GRPO or SFT**, and the keeper
scores the base and the new model on the sealed items and signs a report (PASS, FAIL or INCONCLUSIVE).

Status: version 0.1.0. Everything here is tested on the CPU with fakes (the pack's tests include
GRPO and SFT end to end through gatedtrain's test keeper). The training scripts have also been run end to end on one
GPU (an RTX 4090, a same-user keeper, one run per method and task, base model Qwen3-0.6B): on the generated ticket
routing task both methods passed the gate and reached 1.000, and on the harder `mixed` task both passed with different
scores (see "Choosing the method"). The pack has no default method: the person or the agent chooses.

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
| `write_recipe` | `method` | `grpo` or `sft`; **required**: the pack has no default method (see "Choosing the method") |
| `write_recipe` | `learning_rate` | GRPO: 2e-6, 5e-6 (default), 1e-5; SFT: 1e-5, 2e-5 (default), 5e-5 |
| `write_recipe` | `budget` | `small` or `standard` (default): GRPO 50 or 100 steps; SFT 1 or 3 epochs |

The scorer, its parameters and the margin are **not** the agent's: they come from the person (`gatedtrain-agent do
--scorer NAME [--scorer-param KEY=NUMBER] [--margin X]`). The recipe stage reads the scorer from the signed registration.
Adding a base model is an owner-side, recorded act: a commit that edits `bases.lock.json` (commit, file hashes,
provenance); the pack never downloads anything.

GRPO needs a base that already answers right some of the time and at least 32 training rows per step; SFT fits a new
output format with few rows. The smoke run judges GRPO by rewards and varied completions, SFT by a finite, falling loss,
and both by peak GPU memory.

## Choosing the method

There is **no default method**, by decision: a `write_recipe` decision without `method` is refused (TASK-3) with a message
that names both options and the trade-off below, and the stage's `plan` shows the same note. The one comparison measured
so far, on the `mixed` task (four skills, 399 sealed items per project, `normalised_match`, margin 0, base Qwen3-0.6B,
the `standard` budget of each method):

| | GRPO | SFT |
|---|---|---|
| Base score | 0.2206 | 0.2055 |
| Candidate score | 0.9123 | 0.5288 |
| Effect (candidate minus base) | +0.6917, 95.25% interval [0.6391, 0.7419] | +0.3233, 95.25% interval [0.2732, 0.3734] |
| Gate | PASS | PASS |
| Budget | 100 optimizer steps, lr 5e-6 | 3 epochs, lr 2e-5 |
| GPU time (jobs plus the keeper's sealed evaluation) | about 0.77 GPU-h | about 0.09 GPU-h |

GRPO scored 0.38 higher on this task and used about 8 times the GPU time. Read it with these limits; it does not say
which method is better in general:

- **One run per method**, one seed, one base model, one learning rate each (taken from the pack's grid, not tuned).
- **SFT trains the final answer directly** (the label inside `<answer>` tags), while GRPO is rewarded for the answer it
  computes, so on items where the answer has to be worked out the SFT recipe leaves more on the table; a different SFT
  recipe (for example with worked steps in the training text) was not tried.
- **Different draws**: each project drew its own data and has its own sealed set (the bases differ: 0.2206 and 0.2055), so
  this compares two independent projects, not a paired test on the same items.
- **Different budgets**: 100 optimizer steps against 3 epochs are not the same amount of training.
- **In-distribution**: training and sealed items come from the same generator and the same four skills; the result says
  nothing about other text. On the easier ticket routing task both methods reached 1.000, so it does not separate them.
- **Same-user keeper**: the procedure was followed, but the sealed data was not protected from the owner's account.
- GPU times are those of one RTX 4090 and include the sealed evaluation; the GRPO sealed evaluation alone took about 20
  minutes against about 2 minutes for SFT.

A person who wants the cheaper run or a data set where the answer is a short label can start with `sft`; one whose
labels need computation may prefer `grpo` and budget for it. Both are choices, not recommendations of the pack.

## Install and host steps (yours; the pack changes nothing on the host)

The pack is **not on PyPI** (`pip install gatedtrain-pack-text-task` finds nothing). Install it from this repository at
its release tag, into a virtual environment, together with `gatedtrain` (pulled from PyPI by the pack's own
dependency). It needs Python 3.12 or 3.13 and `git` must be installed, because pip runs it:

```sh
python3.12 -m venv .venv                      # or python3.13
. .venv/bin/activate
python -m pip install "gatedtrain-pack-text-task @ git+https://github.com/gatedtrain/gatedtrain-pack-text-task@v0.1.0"
python -m pip show gatedtrain-pack-text-task  # the installed version
gatedtrain setup check
```

On stock Ubuntu or Debian `python3.12 -m venv` can fail with "ensurepip is not available": an administrator installs
`python3.12-venv` once (`sudo apt install python3.12-venv`), then `rm -rf .venv` and the command again. Without an
administrator, use uv: `uv venv --python 3.12 .venv`, activate it, and install the same line with `uv pip install`
(`uv venv` makes an environment without pip, so a bare `pip` there is the system's and is refused). The
[gatedtrain README](https://github.com/gatedtrain/gatedtrain#install) explains both. To drive a project with an agent,
install `gatedtrain-agent` into the same environment with the line in its own README (it is not on PyPI either).

You need: a rootless Docker for your user and a GPU of about 24 GB (`gatedtrain setup check` names each prerequisite and
who fixes it); `uv` and the Hugging Face client `hf` (`python -m pip install uv huggingface_hub` puts both in your
environment); the CUDA image the pack names in `job.py` (`IMAGE`, pinned by digest) in your daemon; the runtime venv
built from `runtime/uv.lock`; the keeper's eval venv from `eval-requirements.txt` (`gatedtrain setup eval-tree`, which
needs `uv`); the base model downloaded at the commit in `bases.lock.json` (next section; the pack checks every file
against the lock's hashes). The text in `job.py` shows the venv build command (`python -c "from gatedtrain_pack_text_task
import job; print(job.BUILD)"` prints it); the host file's `[packs.text-task] runtime_dir` points at the runtime
directory. Print the image reference with `python -c "from gatedtrain_pack_text_task import job; print(job.IMAGE)"`.
Count on tens of gigabytes of disk (an estimate, not a measurement): the CUDA image, the runtime venv with PyTorch and
the eval tree with vLLM are large; the model itself is 1.5 GB. Where your gatedtrain has it (0.8.1 and later),
`gatedtrain setup guide --pack text-task --base-dir qwen3-0.6b=<dir> --image <ref>` prints the next steps and this
pack's `pipeline.yaml` with what it can discover filled in.

Console scripts: `gatedtrain-pack-text-task-check` (check your data) and `gatedtrain-pack-text-task-gen` (the
procedurally generated demo task below). Entry points: scenario `text-task`; stages `task_profile_data`,
`task_choose_task_and_base`, `task_build_train_set`, `task_write_recipe`, `task_smoke`, `task_train`; adapters
`text-task-grpo` and `text-task-sft`.

## Download the base model

The pack never downloads anything, and no package here installs a downloader: you fetch the base model yourself, once,
with the Hugging Face client `hf` (from `huggingface_hub`, see above). It needs network access to the Hugging Face hub
and about 1.5 GB of disk (`model.safetensors` is 1,503,300,328 bytes). The repository and the commit are the pack's pin
in `bases.lock.json`; the first line below reads the commit from it, so the command never goes stale. Download only the
five files the lock lists:

```sh
REV=$(python -c "from gatedtrain_pack_text_task import decisions; print(decisions.load_bases()['qwen3-0.6b'].commit)")
hf download Qwen/Qwen3-0.6B config.json generation_config.json model.safetensors tokenizer.json tokenizer_config.json \
    --revision "$REV" --local-dir Qwen3-0.6B
```

The directory `Qwen3-0.6B` is what you pass as `--base-dir qwen3-0.6b=<absolute path>` to `gatedtrain setup guide` (the
pack wants an absolute path). `hf` also writes a small `.cache` folder inside it; the pack ignores it. Every file is
checked against the lock's SHA-256 hashes when the base is chosen, so a wrong commit or a partial download is refused
with the name of the file. (The download itself was not run in the dry run that found this gap: the command's options
were checked against `hf download --help` of `huggingface_hub` 2.7.0; the first real download is the test.)

## The order of the steps

1. Install (above) and run `gatedtrain setup check`; fix what it names.
2. **Download the base model** (previous section).
3. Pull the image, build the runtime venv and the keeper's eval tree, start the keeper (the sudo-free quickstart of
   gatedtrain, "Set up the keeper"; `gatedtrain setup keeper` takes `--inference-image` and `--eval-tree`).
4. Make your data: `gatedtrain-pack-text-task-gen ...` (below) or your own file, and check it with
   `gatedtrain-pack-text-task-check data.jsonl`.
5. Run `gatedtrain setup guide --pack text-task --base-dir qwen3-0.6b=<absolute path> --image <ref>`, and save the pipeline
   file: the guide has no `--out`, the file is the end of its output after the line `pipeline.yaml (save this text...`:

   ```sh
   gatedtrain setup guide --pack text-task --base-dir qwen3-0.6b=<absolute path> --image <ref> > guide.txt
   sed '1,/^pipeline.yaml (save this text/d' guide.txt > pipeline.yaml
   ```

   Set `runtime_dir` in the host file's `[packs.text-task]` table and rerun the guide until no value you need is
   `null`.
6. Only then create the project: `gatedtrain-agent do ROOT --goal "..." --data data.jsonl --pipeline pipeline.yaml
   --keeper SOCKET --scorer normalised_match --margin 0 --decisions decisions.json` (the agent's README shows the
   decisions file; the method is required).

**A project created before step 2 is dead.** `project create` keeps a copy of the pipeline file and its hash. With
`base_model_dirs` still `null`, the stage `choose_task_and_base` refuses (TASK-2, with a clear message), and the project
cannot be repaired: editing the pipeline file inside it is refused as AN-5 ("changed after the project was created").
The only way on is a **new project**, in a new empty directory, from the finished file. So download the base model
before you create the project, and run the guide after the download.

## Demo tasks without licence questions

`gatedtrain-pack-text-task-gen --rows 1600 --seed 1 --offset 1 --out data.jsonl` writes support-ticket routing rows
(six areas) from word lists; all text is generated. `--offset` 0 to 3 are the only blocks: 4 and above are refused. Draws from different `--offset` blocks never share a row, so a pilot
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

- One GPU type and one base model; each method was run once per task (see "Choosing the method" for what that means).
- Two scorers' families only (text and numbers); one base model; greedy decoding by default, as the GSM8K pack.
- The keeper's records hold the extracted answer, not the model's full output, and the gate's AN-26 determinism check
  compares extracted answers.
- `runtime/uv.lock` is the GSM8K pack's lock verbatim and still lists `math-verify`, which these scripts do not use.
- There is no default method; the choice is the person's or the agent's.

## License

Apache-2.0 (see `LICENSE`, `NOTICE` and `THIRD_PARTY_NOTICES.md`).
