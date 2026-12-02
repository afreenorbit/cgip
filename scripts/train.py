"""Train the fusion regressor.

By default it trains on synthetic crowd scenes, which come with exact
ground-truth head points, so the regressor learns a real per-region
mapping without needing a dataset download.  Point it at ShanghaiTech /
Mall instead once you have them.

    python scripts/train.py --n-train 220 --out models/fusion_rf.joblib
    python scripts/train.py --shanghaitech D:/data/ShanghaiTech --part B
"""
from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq.config import Config
from crowdq import datasets as D
from crowdq.training import train_model
from crowdq.evaluate import evaluate


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/fusion_rf.joblib")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-val", type=int, default=50)
    ap.add_argument("--max-count", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--regressor", default="rf", choices=["rf", "ridge"])
    ap.add_argument("--calibrate", action="store_true",
                    help="fit a frame-level scale that removes summation bias")
    ap.add_argument("--work-width", type=int, default=640)
    ap.add_argument("--real", default=None,
                    help="folder written by scripts/fetch_dataset.py "
                         "(real annotated images: ShanghaiTech B / Mall / "
                         "FDST / Beijing-BRT)")
    ap.add_argument("--sources", nargs="*", default=None,
                    help="restrict --real to these sources")
    ap.add_argument("--shanghaitech", default=None)
    ap.add_argument("--part", default="B")
    ap.add_argument("--mall", default=None)
    args = ap.parse_args()

    cfg = Config(regressor=args.regressor, work_width=args.work_width)

    if args.real:
        train = D.load_mixed_pool(args.real, "train", args.sources)
        val = D.load_mixed_pool(args.real, "val", args.sources)
        src = f"real mixed pool ({args.real})"
    elif args.shanghaitech:
        train = D.load_shanghaitech(args.shanghaitech, args.part, "train")
        val = D.load_shanghaitech(args.shanghaitech, args.part, "test")
        src = f"ShanghaiTech part {args.part}"
    elif args.mall:
        allm = D.load_mall(args.mall)
        cut = int(len(allm) * 0.8)
        train, val, src = allm[:cut], allm[cut:], "Mall"
    else:
        train = D.synth_dataset(args.n_train, seed=args.seed,
                                max_count=args.max_count)
        val = D.synth_dataset(args.n_val, seed=args.seed + 9999,
                              max_count=args.max_count)
        src = "synthetic scenes"

    print(f"training source: {src}   train={len(train)}  val={len(val)}")
    t0 = time.perf_counter()
    model = train_model(train, cfg, save_path=args.out, calibrate=args.calibrate)
    print(f"trained in {time.perf_counter() - t0:.1f}s -> {args.out}")

    print("\ntop features")
    for name, imp in model.feature_importance()[:10]:
        print(f"  {name:<16} {imp:6.3f}  " + "#" * int(imp * 60))

    m = evaluate(val, cfg, model, "validation")
    print("\n" + m.header())
    print(m.row())

    cfg.to_json(os.path.splitext(args.out)[0] + "_config.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
