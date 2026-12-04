"""Decision schemas (B1) and the owner-curated base list.

A stage that lets an agent choose declares **enumerations**: every value an agent may pass is listed, so a decision
is a point in a small tested grid, never a free number or string. The schema is shown in the stage's `plan` (`describe`)
and enforced in its `run` (`validate`, rule TASK-3) before anything runs or is written; the decision is part of the
stage's idempotence key and is recorded with the attempt (gatedtrain `machine.py`).

The base list is `bases.lock.json`: a pin with provenance, not code. Adding a base is an owner-side, recorded act
(a commit that edits the lock); an agent cannot widen it (standards 3 and 6).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from gatedtrain.errors import Problem, Refused

PACKAGE_DIR = Path(__file__).resolve().parent
LOCK_FILE = PACKAGE_DIR / "bases.lock.json"
LOCK_SCHEMA_VERSION = 1
SOURCE_FILES = ("config.json", "generation_config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json")
FRAMEWORK_KEYS = frozenset({"rerun"})            # gatedtrain's machine reads it; a pack stage never sees it as a choice
_SHOWN = 40                                      # characters of a refused value that a refusal repeats


class _Required:
    def __repr__(self) -> str:
        return "REQUIRED"


REQUIRED = _Required()


@dataclass(frozen=True)
class Field:
    """One enumerated choice: the allowed `values` (matched by exact type and value) and the `default`, or REQUIRED."""

    values: tuple
    default: Any = REQUIRED
    note: str = ""                       # shown in the plan and in the refusal of a missing required choice

    def __post_init__(self) -> None:
        if not self.values or len(set(map(_key, self.values))) != len(self.values):
            raise ValueError("a field needs distinct allowed values")
        if self.default is not REQUIRED and not _allowed(self.default, self.values):
            raise ValueError("the default is not one of the allowed values")


Schema = Mapping[str, Field]


def _key(value: Any) -> tuple:
    return (type(value).__name__, repr(value))


def _allowed(value: Any, values: tuple) -> bool:
    return any(type(value) is type(v) and value == v for v in values)


def _refuse(field: str, message: str, fix: str, rule: str) -> Refused:
    return Refused([Problem(rule, field, message, fix)])


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _SHOWN else text[:_SHOWN] + "..."


def describe(schema: Schema) -> dict:
    """The schema as the JSON a `plan` shows: `{field: {type, values, default, required}}`, in schema order."""
    return {name: {"type": "enum", "values": list(f.values), "default": None if f.default is REQUIRED else f.default,
                   "required": f.default is REQUIRED, **({"note": f.note} if f.note else {})}
            for name, f in schema.items()}


def validate(decision: Any, schema: Schema, *, rule: str = "TASK-3") -> dict:
    """The decision with defaults filled, in schema order. Refuses a non-object, an unknown key, a missing required
    field and a value that is not exactly one of the allowed ones (a bool is not 1, 1.0 is not 1, "1" is not 1)."""
    if decision is None:
        decision = {}
    if not isinstance(decision, Mapping):
        raise _refuse("decision", "the decision is not an object", "pass a JSON object", rule)
    given = {k: v for k, v in decision.items() if k not in FRAMEWORK_KEYS}
    unknown = sorted(str(k) for k in given if k not in schema)
    if unknown:
        raise _refuse(f"decision.{unknown[0]}", f"the stage has no choice named {_shown(unknown[0])}",
                      f"use only: {', '.join(schema) or 'no choices'}", rule)
    out: dict[str, Any] = {}
    for name, field in schema.items():
        if name not in given:
            if field.default is REQUIRED:
                raise _refuse(f"decision.{name}", f"the choice {name} is required" + (f": {field.note}" if field.note else ""),
                              f"set {name} to one of: {', '.join(map(repr, field.values))}", rule)
            out[name] = field.default
            continue
        if not _allowed(given[name], field.values):
            raise _refuse(f"decision.{name}", f"{_shown(given[name])} is not an allowed value of {name}",
                          f"set {name} to one of: {', '.join(map(repr, field.values))}", rule)
        out[name] = given[name]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# The base list
# ---------------------------------------------------------------------------------------------------------------------

_ID = re.compile(r"[a-z0-9.\-]{1,32}")
_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_KEYS = frozenset({"id", "enabled", "hub_repo", "commit", "architecture", "licence", "files", "added_by", "added_on",
                   "provenance"})


@dataclass(frozen=True)
class Base:
    id: str
    enabled: bool
    hub_repo: str
    commit: str
    architecture: str
    licence: str
    files: Mapping[str, str]
    added_by: str
    added_on: str
    provenance: str


def _bad(message: str) -> Refused:
    return _refuse("bases.lock.json", message, "restore the lock file from the pack's release", "TASK-2")


def _base(raw: Any) -> Base:
    if not isinstance(raw, dict) or set(raw) != _KEYS:
        raise _bad("a base entry has missing or unknown keys")
    for key in ("hub_repo", "architecture", "licence", "added_by", "added_on", "provenance"):
        if not isinstance(raw[key], str) or not raw[key].strip():
            raise _bad(f"a base entry has an empty {key}")
    if not isinstance(raw["id"], str) or not _ID.fullmatch(raw["id"]):
        raise _bad("a base id is not 1 to 32 characters of a-z, 0-9, dot and hyphen")
    if not isinstance(raw["commit"], str) or not _COMMIT.fullmatch(raw["commit"]):
        raise _bad("a base commit is not 40 lower-case hex characters")
    if not isinstance(raw["enabled"], bool):
        raise _bad("a base `enabled` is not true or false")
    files = raw["files"]
    if not isinstance(files, dict) or not all(isinstance(n, str) and n and "/" not in n and n not in (".", "..")
                                              and isinstance(h, str) and _SHA256.fullmatch(h)
                                              for n, h in files.items()):
        raise _bad("a base's files are not a map of plain file names to sha256 hex")
    if not set(SOURCE_FILES) <= set(files):
        raise _bad(f"a base lacks a hash for one of {', '.join(SOURCE_FILES)}")
    return Base(raw["id"], raw["enabled"], raw["hub_repo"], raw["commit"], raw["architecture"], raw["licence"],
                dict(files), raw["added_by"], raw["added_on"], raw["provenance"])


def load_bases(path: Path | None = None) -> dict[str, Base]:
    """The bases of the lock by id (the pack's `LOCK_FILE` unless `path` is given); a malformed lock is refused
    (TASK-2)."""
    try:
        doc = json.loads(Path(path or LOCK_FILE).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise _bad("the lock is not readable JSON") from None
    if not isinstance(doc, dict) or doc.get("schema_version") != LOCK_SCHEMA_VERSION \
            or set(doc) != {"schema_version", "bases"}:
        raise _bad(f"the lock is not schema version {LOCK_SCHEMA_VERSION}")
    raw = doc["bases"]
    if not isinstance(raw, list) or not raw:
        raise _bad("the lock lists no base")
    bases: dict[str, Base] = {}
    for entry in raw:
        base = _base(entry)
        if base.id in bases:
            raise _bad("two bases share an id")
        bases[base.id] = base
    return bases


def enabled_base_ids(bases: Mapping[str, Base] | None = None) -> tuple[str, ...]:
    """The ids the owner has enabled, in lock order."""
    bases = load_bases() if bases is None else bases
    return tuple(i for i, b in bases.items() if b.enabled)
