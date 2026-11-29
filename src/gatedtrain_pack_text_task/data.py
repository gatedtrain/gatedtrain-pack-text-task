"""Check a user's intake file (`{"input", "label"}` JSON lines) before a project is created.

The check prints counts and row indexes (from 0) only, never row content: the data may be sealed later. It writes
nothing. A row is bad when it is not an object with a non-empty string `input` and a `label` that fits the scorer
(`answer.label_ok`); with no scorer given a row is bad when its label fits none of the pack's scorers.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from gatedtrain.ainative.limits import MAX_DATA_BYTES

from .answer import SCORERS, label_ok

MAX_LISTED = 20


def _rows(raw: bytes) -> list[str]:
    lines = raw.decode("utf-8").split("\n")                    # never splitlines(): a row may hold U+2028
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _fit(scorers: tuple[str, ...], label: Any) -> list[str]:
    return [s for s in scorers if label_ok(s, label)]


def check(path: Path, scorer: str | None = None) -> dict[str, Any]:
    """`{"rows", "bad": [index, ...], "labels": {label: count}, "fits": {scorer: count}, "duplicates", "problem"}`;
    `problem` is None, or "unreadable", "empty", "too_large" (with `rows_that_fit`) or "scorer"."""
    out: dict[str, Any] = {"rows": 0, "bad": [], "labels": {}, "fits": {s: 0 for s in SCORERS}, "duplicates": 0,
                           "problem": None}
    if scorer is not None and scorer not in SCORERS:
        return {**out, "problem": "scorer"}
    try:
        raw = Path(path).read_bytes()
        lines = _rows(raw)
    except (OSError, UnicodeDecodeError):
        return {**out, "problem": "unreadable"}
    if not lines:
        return {**out, "problem": "empty"}
    if len(raw) > MAX_DATA_BYTES:
        total, fit = 0, 0
        for line in lines:
            total += len(line.encode("utf-8")) + 1
            if total > MAX_DATA_BYTES:
                break
            fit += 1
        return {**out, "rows": len(lines), "problem": "too_large", "rows_that_fit": fit}
    out["rows"] = len(lines)
    scorers = (scorer,) if scorer else SCORERS
    bad: list[int] = []
    labels: Counter = Counter()
    seen: set[str] = set()
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            bad.append(i)
            continue
        ok = (isinstance(row, dict) and isinstance(row.get("input"), str) and row["input"] != "" and "label" in row)
        fits = _fit(scorers, row["label"]) if ok else []
        if not fits:
            bad.append(i)
            continue
        for s in _fit(SCORERS, row["label"]):
            out["fits"][s] += 1
        labels[str(row["label"])] += 1
        if row["input"] in seen:
            out["duplicates"] += 1
        seen.add(row["input"])
    out["bad"] = bad
    out["labels"] = dict(labels.most_common(MAX_LISTED))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="gatedtrain-pack-text-task-check", description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--scorer", choices=SCORERS)
    args = ap.parse_args(argv)
    got = check(args.file, args.scorer)
    shown = {**got, "bad": got["bad"][:MAX_LISTED], "bad_count": len(got["bad"])}
    print(json.dumps(shown, sort_keys=True))
    return 3 if got["problem"] or got["bad"] else 0


if __name__ == "__main__":
    sys.exit(main())
