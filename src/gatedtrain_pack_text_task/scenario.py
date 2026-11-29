"""The text-task pack's scenario (the `gatedtrain.scenarios` entry point `text-task`): its batch generator and its
pipeline file.

- `generators` is empty: the pack has no per-item generator, so a project of this pack needs a keeper, which runs the
  batch generator `text_task_vllm` (`BATCH`, gatedtrain AN-25) in its inference container.
- `BATCH` runs `generate_vllm.py` with the python of the keeper's root-owned eval venv, mounted from the keeper's eval
  trees, on the GPU. The interpreter is `bin/python` of the eval venv `gatedtrain setup host` builds
  (`gatedtrain.ainative.hostsetup.DEFAULT_EVAL_VENV`); the keeper's own `--eval-python` option (gatedtrain 0.7.1) replaces
  it, and is part of the keeper's signed environment record. The keeper runs the generator only when that interpreter
  is a regular file inside one of its configured eval trees (`keeper serve --eval-tree`).
- `scorers` is empty on purpose: the registered scorer is a gatedtrain **library** scorer (`exact_match`,
  `normalised_match` or `numeric_match`, AN-17) chosen by the person at `preregister`. The generator writes the text of
  the model's `<answer>` block as the prediction, so the library scorer scores it as it is; `answer.py` only trains.
- `pipeline` is `pipeline.yaml` beside this file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Callable, Mapping

from gatedtrain.ainative.batch import DEFAULT_TIME_LIMIT_S, BatchGenerator
from gatedtrain.ainative.hostsetup import DEFAULT_EVAL_VENV

PACKAGE_DIR = Path(__file__).resolve().parent
NAME = "text-task"
GENERATOR = "text_task_vllm"
# The eval venv's python where `gatedtrain setup host` builds it.
DEFAULT_EVAL_PYTHON = str(PurePosixPath(DEFAULT_EVAL_VENV) / "bin" / "python")
TIME_LIMIT_S = DEFAULT_TIME_LIMIT_S


BATCH = BatchGenerator(script=PACKAGE_DIR / "generate_vllm.py", interpreter=DEFAULT_EVAL_PYTHON, gpu=True,
                       time_limit_s=TIME_LIMIT_S, eval_trees=True)


@dataclass(frozen=True)
class Scenario:
    """What the `gatedtrain.scenarios` entry point exposes (the fields gatedtrain reads): the per-item generators by
    name, the pipeline file, the scorers by name and the batch generators by name. The mappings are read-only."""

    name: str
    generators: Mapping[str, Callable[..., Any]] = field(default_factory=dict)
    pipeline: Path | None = None
    scorers: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    batch_generators: Mapping[str, BatchGenerator] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "generators", MappingProxyType(dict(self.generators)))
        object.__setattr__(self, "batch_generators", MappingProxyType(dict(self.batch_generators)))
        object.__setattr__(self, "scorers", MappingProxyType({k: MappingProxyType(dict(v))
                                                              for k, v in self.scorers.items()}))


SCENARIO = Scenario(NAME, {}, PACKAGE_DIR / "pipeline.yaml", {}, {GENERATOR: BATCH})
