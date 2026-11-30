"""The text-task answer protocol: the extraction of the final answer, the label check, and the training reward.

This file imports only the standard library: the training job runs it in the runtime venv, which has no gatedtrain.

The model is asked to end with `<answer>VALUE</answer>`. The batch generator (`generate_vllm.py`, which is copied into
the keeper's container alone and embeds the same literals) writes only the extracted VALUE as the prediction, so the
sealed evaluation scores it with a **library** scorer (gatedtrain AN-17), never with code of this pack. `reward` is a
re-implementation of the three library comparisons for the training reward; `tests/test_reward_vs_library.py` checks
that it agrees with the library on every prediction, because a reward that drifted from the gate would silently change
what a PASS means.
"""

from __future__ import annotations

import math
import unicodedata
from typing import Any, Mapping

ANSWER_OPEN = "<answer>"
ANSWER_CLOSE = "</answer>"
# The scorers a pack run may register. `set_f1` and `field_f1` need JSON predictions and are not offered (README).
SCORERS = ("exact_match", "normalised_match", "numeric_match")
NUMERIC_PARAMS = ("rel_tol", "abs_tol")
# A label is one short line: a longer one is a sign of a different task (and bloats the prompt and the records).
MAX_LABEL_CHARS = 512
_LINE_BREAKS = ("\n", "\r", " ", " ", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85")


def extract(response: Any) -> str | None:
    """The stripped text of the last well-formed `<answer>...</answer>` block of `response`, or None.

    The block is the last close tag and the nearest open tag before it (an inner open tag wins over an outer one);
    an unterminated tail is no block. Three scans, linear in the length of the response."""
    if not isinstance(response, str):
        return None
    close = response.rfind(ANSWER_CLOSE)
    if close < 0:
        return None
    start = response.rfind(ANSWER_OPEN, 0, close)
    if start < 0:
        return None
    start += len(ANSWER_OPEN)
    first_close = response.find(ANSWER_CLOSE, start)
    return response[start:first_close].strip()


def _clean_text(text: Any) -> bool:
    """A non-empty single-line string without the answer tags and without lone surrogates."""
    if not isinstance(text, str) or not text.strip() or text != text.strip() or len(text) > MAX_LABEL_CHARS:
        return False                            # edge whitespace: the extraction strips predictions, so it could never match
    if ANSWER_OPEN in text or ANSWER_CLOSE in text or any(c in text for c in _LINE_BREAKS):
        return False
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _finite_number(x: Any) -> bool:
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    except OverflowError:                       # an integer too large for a float is no usable number
        return False


def label_ok(scorer: Any, label: Any) -> bool:
    """True when `label` can be scored by `scorer` (one of `SCORERS`) and used as a training target."""
    if scorer in ("exact_match", "normalised_match"):
        return _clean_text(label)
    if scorer == "numeric_match":
        return _finite_number(label)
    return False


def label_text(label: Any) -> str:
    """The text a model is trained to answer for `label` (a string label as it is, a number as JSON writes it)."""
    if isinstance(label, str):
        return label
    return repr(label)


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _tolerances(params: Any) -> tuple[float, float] | None:
    if not isinstance(params, Mapping) or set(params) - set(NUMERIC_PARAMS):
        return None
    out = []
    for key in NUMERIC_PARAMS:
        value = params.get(key, 0.0)
        if not (_finite_number(value) and value >= 0):
            return None
        out.append(float(value))
    return out[0], out[1]


def reward(scorer: Any, params: Any, response: Any, label: Any) -> float:
    """1.0 when the extracted answer of `response` matches `label` under the library scorer `scorer` (with its
    `params`), else 0.0. Never raises: a response without a block, a label that does not fit, an unknown scorer or
    bad parameters all score 0.0."""
    try:
        if not label_ok(scorer, label):
            return 0.0
        got = extract(response)
        if got is None:
            return 0.0
        got.encode("utf-8")                      # a lone surrogate is not canonical JSON: the library scores it 0
        if scorer == "exact_match":
            return 1.0 if got == label else 0.0
        if scorer == "normalised_match":
            return 1.0 if _norm(got) == _norm(label) else 0.0
        tol = _tolerances(params)
        if tol is None:
            return 0.0
        p = float(got)
        if not math.isfinite(p):
            return 0.0
        return 1.0 if abs(p - label) <= max(tol[0] * abs(label), tol[1]) else 0.0
    except (ValueError, UnicodeError, OverflowError):
        return 0.0
