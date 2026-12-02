"""Reproducible evaluation: baselines, ablations, detector reference.

    python scripts/benchmark.py --n-train 200 --n-test 60 --out outputs/benchmark

Writes results.json, results.md and a console table.  Every number comes
from a real run on this machine - nothing is hard-coded.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq.config import Config
from crowdq import datasets as D
from crowdq.evaluate import (Metrics, ablation_configs, baseline_configs,
                             evaluate, run_study, table, to_dicts)
from crowdq.detector_baseline import DetectorBaseline
from crowdq.model import SKLEARN_AVAILABLE


def detector_metrics(test, onnx=None):
    det = DetectorBaseline(mode="onnx" if onnx else "hog", onnx_path=onnx)
    preds, gts, times = [], [], []
    for s in test:
        s = s.scaled(640)
        n, dt = det.count(s.image)
        preds.append(n)
        gts.append(float(getattr(s, "known_count", s.count)))
        times.append(dt)
    err = np.asarray(preds, float) - np.asarray(gts, float)
    ms = float(np.mean(times) * 1000)
    return Metrics(name=det.name, mae=float(np.mean(np.abs(err))),
                   mse=float(np.mean(err ** 2)), rmse=float(np.sqrt(np.mean(err ** 2))),
                   nae=float(np.mean(np.abs(err)) / max(1e-6, np.mean(gts))),
                   fps=1000.0 / ms if ms else float("inf"), ms_per_frame=ms,
                   mean_regions=0.0, n_images=len(test))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=60)
    ap.add_argument("--max-count", type=int, default=160)
    ap.add_argument("--work-width", type=int, default=640)
    ap.add_argument("--out", default="outputs/benchmark")
    ap.add_argument("--skip-ablations", action="store_true")
    ap.add_argument("--yolo-onnx", default=None)
    ap.add_argument("--real", default=None,
                    help="use the real annotated pool from scripts/fetch_dataset.py")
    ap.add_argument("--sources", nargs="*", default=None)
    ap.add_argument("--trees", type=int, default=80,
                    help="forest size for the study (same for every config)")
    ap.add_argument("--max-rows", type=int, default=250_000,
                    help="cap on training regions per configuration")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    base = Config(work_width=args.work_width, rf_trees=args.trees)

    if args.real:
        print(f"loading real annotated images from {args.real} ...")
        train = D.load_mixed_pool(args.real, "train", args.sources)
        test = D.load_mixed_pool(args.real, "val", args.sources)
        data_name = f"real pool ({args.real})"
    else:
        print(f"generating {args.n_train} train / {args.n_test} test scenes ...")
        train = D.synth_dataset(args.n_train, seed=1, max_count=args.max_count)
        test = D.synth_dataset(args.n_test, seed=777, max_count=args.max_count)
        data_name = "synthetic scenes"
    print(f"  train={len(train)}  test={len(test)}")
    gts = [s.count for s in test]
    print(f"  test counts: mean {np.mean(gts):.1f}, range {min(gts)}-{max(gts)}")

    t0 = time.perf_counter()
    print("\n== baselines ==")
    base_rows = run_study(train, test, baseline_configs(base),
                          max_rows=args.max_rows)
    print("\n== detector reference ==")
    det_row = detector_metrics(test, onnx=args.yolo_onnx)
    print("        " + det_row.row())

    abl_rows = []
    if not args.skip_ablations:
        print("\n== ablations ==")
        abl_rows = run_study(train, test, ablation_configs(base),
                             max_rows=args.max_rows)

    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "sklearn_used": SKLEARN_AVAILABLE,
        "forest_trees": args.trees,
        "max_train_rows": args.max_rows,
        "work_width": args.work_width,
        "dataset": data_name,
        "n_train": len(train),
        "n_test": len(test),
        "test_mean_count": float(np.mean(gts)),
        "seconds": round(time.perf_counter() - t0, 1),
    }

    print("\n\nBASELINES\n" + table(base_rows + [det_row]))
    if abl_rows:
        print("\n\nABLATIONS\n" + table(abl_rows))

    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as fh:
        json.dump({"env": env, "baselines": to_dicts(base_rows + [det_row]),
                   "ablations": to_dicts(abl_rows)}, fh, indent=2)

    def md(rows):
        head = ("| method | MAE | MSE | RMSE | NAE | regions | ms/frame | FPS |\n"
                "|---|---:|---:|---:|---:|---:|---:|---:|\n")
        return head + "".join(
            f"| {r.name} | {r.mae:.2f} | {r.mse:.1f} | {r.rmse:.2f} | {r.nae:.3f} "
            f"| {r.mean_regions:.1f} | {r.ms_per_frame:.1f} | {r.fps:.1f} |\n"
            for r in rows)

    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as fh:
        fh.write(f"# Benchmark - {data_name}\n\n")
        fh.write("```\n" + json.dumps(env, indent=2) + "\n```\n\n")
        fh.write("## Baselines\n\n" + md(base_rows + [det_row]) + "\n")
        if abl_rows:
            fh.write("## Ablations\n\n" + md(abl_rows) + "\n")
    print(f"\nwritten to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
