"""Follow-up study: the configuration the ablations point to.

The ablation table says the fixed perspective weight and the still-image
foreground proxy both *cost* accuracy on a pool of mixed cameras, and that
a coarser split threshold helps.  This runs those combinations so the
recommendation in the report is measured, not guessed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq.config import Config
from crowdq import datasets as D
from crowdq.evaluate import run_study, table, to_dicts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="data/real")
    ap.add_argument("--work-width", type=int, default=640)
    ap.add_argument("--trees", type=int, default=80)
    ap.add_argument("--out", default="outputs/benchmark_real")
    args = ap.parse_args()

    base = Config(work_width=args.work_width, rf_trees=args.trees)
    train = D.load_mixed_pool(args.real, "train")
    test = D.load_mixed_pool(args.real, "val")

    configs = {
        "tuned: no perspective, no foreground":
            base.variant(use_perspective=False, use_foreground=False,
                         ablation_tag="tuned"),
        "tuned + split thr 0.6":
            base.variant(use_perspective=False, use_foreground=False,
                         split_threshold=0.6, ablation_tag="tuned_coarse"),
        "fixed grid 8x8, tuned cues":
            base.variant(use_perspective=False, use_foreground=False,
                         adaptive=False, fixed_depth=3, ablation_tag="grid3_tuned"),
    }
    rows = run_study(train, test, configs)
    print("\n" + table(rows))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "supplementary.json"), "w",
              encoding="utf-8") as fh:
        json.dump(to_dicts(rows), fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
