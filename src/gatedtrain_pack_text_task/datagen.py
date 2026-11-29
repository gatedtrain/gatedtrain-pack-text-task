"""A procedurally generated labelled task for the pack's tests and its first end-to-end run: support-ticket routing.

Every row is `{"input": <a short synthetic ticket>, "label": <one of six areas>}`. All text is generated here from word
lists, so the data has no licence and no personal data. The claim a result on this data supports is in-distribution
generalisation over one fixed template family, not out-of-distribution skill.

Draws are reproducible (`seed`) and live in disjoint **blocks**: the ticket number printed in the text comes from the
block's own range, so two draws from different blocks never share a row, whatever their seeds. The named draws are
the pilot (measuring the base model before any intake), the GRPO run and the SFT run; a second project on a draw
that another project has used would reuse that project's sealed items, so each run takes its own block.

    gatedtrain-pack-text-task-gen --rows N --seed S --offset BLOCK --out FILE
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

AREAS = ("billing", "network", "login", "hardware", "shipping", "other")

# area -> (subjects, problems): a cue sentence is "<subject> <problem>", 4 x 3 per area.
_CUES = {
    "billing": (("My invoice", "The charge on my card", "My subscription renewal", "The refund"),
                ("shows an amount I do not recognise.", "was taken twice this month.", "has not arrived yet.")),
    "network": (("The wifi in the office", "My connection", "The VPN tunnel", "Our uplink"),
                ("drops every few minutes.", "is extremely slow since the update.", "cannot reach the gateway.")),
    "login": (("My account", "The sign-in page", "My password reset link", "The two-factor code"),
              ("rejects my credentials.", "keeps looping back to the start.", "expired before I could use it.")),
    "hardware": (("The laptop", "My keyboard", "The docking station", "The monitor"),
                 ("will not power on.", "makes a loud noise when I plug it in.", "has a cracked part after a drop.")),
    "shipping": (("My parcel", "The delivery", "The tracking page", "My order"),
                 ("is stuck at the depot.", "went to the wrong address.", "was marked delivered but is missing.")),
    "other": (("I would like to", "Our team wants to", "I am writing to", "We just wanted to"),
              ("suggest a new feature for the dashboard.", "thank the support staff for last week.",
               "ask about a partnership with your company.")),
}
_WORDS = {"billing": "the invoice", "network": "the wifi", "login": "the password", "hardware": "the laptop",
          "shipping": "the parcel", "other": "the newsletter"}
_TONES = ("Hello,", "Hi team,", "Good morning,", "Dear support,", "Hey there,", "To whom it may concern,",
          "Greetings,", "Hi again,", "Quick note:", "Urgent:")
# The pack's prompt only adds the answer protocol, so the task itself is part of every `input`.
INSTRUCTION = ("Which area should this support ticket be routed to? Options: " + ", ".join(AREAS) +
               ". Answer with the area name only.\n\nTicket: ")
_DISTRACTORS = ("By the way, {w} is fine.", "Unrelated: {w} was never the problem.", "I already checked {w}.")
BLOCKS = 4
IDS_PER_BLOCK = 2_500                            # ticket numbers 00000-09999, one range of this size per block
_DISTRACTOR_VARIANTS = 12                        # 3 templates x 4 other areas
POOL_PER_BLOCK = len(AREAS) * 12 * len(_TONES) * _DISTRACTOR_VARIANTS * IDS_PER_BLOCK
assert BLOCKS * IDS_PER_BLOCK == 10_000
# Named blocks: the pilot never goes through intake; the two runs never share sealed items.
PILOT_BLOCK, GRPO_BLOCK, SFT_BLOCK = 0, 1, 2
MAX_FRACTION_OF_POOL = 20                        # a draw takes at most 1/20 of its block: collisions stay rare


def _int(value, name: str, low: int, high: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high is not None and value >= high):
        raise ValueError(f"{name} must be an integer in [{low}, {high if high is not None else 'inf'})")
    return value


def _ticket(area: str, cue: int, tone: int, distractor: int, number: int) -> str:
    subjects, problems = _CUES[area]
    other = AREAS[(AREAS.index(area) + 1 + distractor // len(_DISTRACTORS)) % len(AREAS)]
    note = _DISTRACTORS[distractor % len(_DISTRACTORS)].format(w=_WORDS[other])
    return f"{INSTRUCTION}{_TONES[tone]} {subjects[cue // 3]} {problems[cue % 3]} {note} Ticket #{number:05d}."


def generate(n: int, *, seed: int, offset: int = 0) -> list[dict]:
    """`n` distinct rows of the block `offset`, in a seeded order, labels balanced to within one row."""
    _int(n, "n", 1)
    _int(offset, "offset", 0, BLOCKS)
    _int(seed, "seed", -(2**63), 2**63)
    if n > POOL_PER_BLOCK // MAX_FRACTION_OF_POOL:
        raise ValueError(f"n is at most {POOL_PER_BLOCK // MAX_FRACTION_OF_POOL}")
    rng = random.Random(f"text-task-datagen:{seed}:{offset}")
    seen: set[tuple] = set()
    rows = []
    for k in range(n):
        area = AREAS[k % len(AREAS)]
        while True:
            slots = (rng.randrange(12), rng.randrange(len(_TONES)), rng.randrange(_DISTRACTOR_VARIANTS),
                     offset * IDS_PER_BLOCK + rng.randrange(IDS_PER_BLOCK))
            if (area, *slots) not in seen:
                seen.add((area, *slots))
                break
        rows.append({"input": _ticket(area, *slots), "label": area})
    rng.shuffle(rows)
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--offset", type=int, required=True, help=f"the block, 0 to {BLOCKS - 1}")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    try:
        rows = generate(args.rows, seed=args.seed, offset=args.offset)
    except ValueError as exc:
        print(f"datagen: refused: {exc}", file=sys.stderr)
        return 2
    data = b"".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode() + b"\n"
                    for r in rows)
    try:
        fd = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as exc:
        print(f"datagen: refused: cannot create the output file ({type(exc).__name__})", file=sys.stderr)
        return 2
    with os.fdopen(fd, "wb") as f:
        f.write(data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
