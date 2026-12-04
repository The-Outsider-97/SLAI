"""One BOA component varied at a time against the same paired games as ``paired.py``.

    python -m benchmarks.negotiation.ablation

Every variant keeps the hard reservation floor (the gate is G1/G2 of ``paired.py``); the comparison is informational and
makes no claim beyond the paired intervals it prints.
"""
from __future__ import annotations

import sys

from .paired import Variant, paired_interval, run, summary

ABLATIONS = (
    ("reference", Variant("reference")),
    ("B: fixed hardline bidding", Variant("B_hardline", bidding="hardline")),
    ("B: linear concession", Variant("B_linear", bidding="linear")),
    ("O: no counterpart model", Variant("O_none", opponent_model=False)),
    ("A: ac_const", Variant("A_const", acceptance="ac_const")),
    ("A: ac_time", Variant("A_time", acceptance="ac_time")),
    ("A: ac_combi", Variant("A_combi", acceptance="ac_combi")),
)


def main() -> int:
    results = {label: run(variant) for label, variant in ABLATIONS}
    reference = results["reference"]
    bad = 0
    for label, games in results.items():
        print(summary(label, games))
        bad += sum(g.violation or g.error is not None for g in games)
        if label != "reference":
            delta, low, high = paired_interval(games, reference)
            print(f"    realised utility minus reference: {delta:+.4f}  95% interval [{low:+.4f}, {high:+.4f}]")
    print("floor and error gates:", "met" if not bad else f"NOT met ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
