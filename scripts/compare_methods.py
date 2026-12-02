"""Three-way comparison: our density model vs YOLOv8n vs Haar faces (vs HOG).

Quantitative part: the 150 held-out real images, which have head-point
ground truth, so every method is scored on the same frames with the same
metrics.

Qualitative part: side-by-side figures on the freely licensed web photos,
which have no ground truth but show what each method actually does on a
railway platform, a bus stop or a stadium.

    python scripts/compare_methods.py --yolo models/external/yolov8n.onnx
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq.config import Config
from crowdq import datasets as D
from crowdq import visualize as V
from crowdq.detector_baseline import DetectorBaseline
from crowdq.model import DensityRegressor, config_for
from crowdq.pipeline import CrowdDensityEstimator

FIGURE_IMAGES = [
    "Kumagaya_Station_platform_2017_07_05.jpg",
    "20260427Passengers_wait_for_buses_at_Mizue_Station.jpg",
    "Crowd_in_the_stadium_seats_watching_the_1904_Olympic_Games.jpg",
    "Cardiff_Central_railway_station_MMB_26_153362.jpg",
]


def metrics(name, preds, gts, times):
    p, g = np.asarray(preds, float), np.asarray(gts, float)
    err = p - g
    ms = float(np.mean(times) * 1000)
    return {
        "method": name,
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "NAE": float(np.abs(err).mean() / max(1e-6, g.mean())),
        "bias": float(err.mean()),
        "pred_mean": float(p.mean()),
        "gt_mean": float(g.mean()),
        "corr": float(np.corrcoef(g, p)[0, 1]) if len(g) > 2 else float("nan"),
        "ms_per_frame": ms,
        "FPS": 1000.0 / ms if ms else float("inf"),
        "n": len(g),
    }


def table(rows):
    head = (f"{'method':<34}{'MAE':>8}{'RMSE':>8}{'NAE':>7}{'bias':>8}"
            f"{'pred':>8}{'gt':>7}{'corr':>7}{'ms':>8}{'FPS':>7}")
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(f"{r['method']:<34}{r['MAE']:>8.2f}{r['RMSE']:>8.2f}"
                     f"{r['NAE']:>7.3f}{r['bias']:>+8.1f}{r['pred_mean']:>8.1f}"
                     f"{r['gt_mean']:>7.1f}{r['corr']:>7.3f}"
                     f"{r['ms_per_frame']:>8.1f}{r['FPS']:>7.1f}")
    return "\n".join(lines)


def md_table(rows):
    out = ("| method | MAE | RMSE | NAE | bias | predicted mean | ms/frame | FPS |\n"
           "|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for r in rows:
        out += (f"| {r['method']} | {r['MAE']:.2f} | {r['RMSE']:.2f} | "
                f"{r['NAE']:.3f} | {r['bias']:+.1f} | {r['pred_mean']:.1f} | "
                f"{r['ms_per_frame']:.1f} | {r['FPS']:.1f} |\n")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="data/real")
    ap.add_argument("--online", default="data/online")
    ap.add_argument("--models", nargs="*",
                    default=["models/fusion_tuned.joblib", "models/fusion_rf.joblib"])
    ap.add_argument("--yolo", default="models/external/yolov8n.onnx")
    ap.add_argument("--out", default="outputs/comparison")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    test = D.load_mixed_pool(args.real, "val")
    if args.limit:
        test = test[:args.limit]
    print(f"{len(test)} held-out images with ground truth\n")

    rows = []
    gt_by_image, ours_by_image, yolo_by_image = [], [], []

    # --- our density models -------------------------------------------
    for mpath in args.models:
        if not os.path.exists(mpath):
            continue
        model = DensityRegressor.load(mpath)
        cfg = config_for(mpath, Config(work_width=args.width))
        est = CrowdDensityEstimator(cfg, model=model)
        preds, gts, times = [], [], []
        for s in test:
            s2 = s.scaled(args.width)
            t0 = time.perf_counter()
            r = est.estimate(s2.image)
            times.append(time.perf_counter() - t0)
            preds.append(r.total)
            gts.append(float(s.count))
        if not ours_by_image:
            ours_by_image, gt_by_image = list(preds), list(gts)
        tag = os.path.basename(mpath).replace(".joblib", "")
        rows.append(metrics(f"ours - density ({tag})", preds, gts, times))
        print(rows[-1]["method"], "done", flush=True)

    # --- detectors ------------------------------------------------------
    dets = []
    if os.path.exists(args.yolo):
        dets.append(DetectorBaseline(mode="onnx", onnx_path=args.yolo, conf=0.25))
    dets.append(DetectorBaseline(mode="haar"))
    dets.append(DetectorBaseline(mode="hog"))

    for det in dets:
        preds, gts, times = [], [], []
        for s in test:
            s2 = s.scaled(args.width)
            n, dt = det.count(s2.image)
            preds.append(n)
            gts.append(float(s.count))
            times.append(dt)
        if det.mode == "onnx":
            yolo_by_image = list(preds)
        rows.append(metrics(det.name, preds, gts, times))
        print(rows[-1]["method"], "done", flush=True)

    # where does each method win?  split by how crowded the frame really is
    buckets = []
    if ours_by_image and yolo_by_image:
        g = np.asarray(gt_by_image, float)
        o = np.asarray(ours_by_image, float)
        y = np.asarray(yolo_by_image, float)
        print(f"\n{'ground-truth count':<22}{'n':>5}{'mean':>8}"
              f"{'ours MAE':>10}{'YOLO MAE':>10}{'winner':>9}")
        for lo, hi, lab in [(0, 15, "1-15"), (15, 30, "15-30"),
                            (30, 60, "30-60"), (60, 10 ** 9, "60+")]:
            k = (g >= lo) & (g < hi)
            if not k.any():
                continue
            a = float(np.abs(o[k] - g[k]).mean())
            b = float(np.abs(y[k] - g[k]).mean())
            buckets.append({"bucket": lab, "n": int(k.sum()),
                            "gt_mean": float(g[k].mean()),
                            "ours_MAE": a, "yolo_MAE": b,
                            "winner": "ours" if a < b else "yolo"})
            print(f"{lab:<22}{k.sum():>5}{g[k].mean():>8.1f}{a:>10.2f}{b:>10.2f}"
                  f"{buckets[-1]['winner']:>9}")

    print("\n" + table(rows))
    with open(os.path.join(args.out, "comparison.json"), "w", encoding="utf-8") as fh:
        json.dump({"methods": rows, "by_crowd_size": buckets}, fh, indent=2)
    with open(os.path.join(args.out, "comparison.md"), "w", encoding="utf-8") as fh:
        fh.write("# Density estimation vs detection - 150 held-out real images\n\n")
        fh.write(f"ShanghaiTech B / Mall / FDST / Beijing-BRT, "
                 f"mean ground-truth count {rows[0]['gt_mean']:.1f}, "
                 f"frames resized to {args.width} px, one CPU.\n\n")
        fh.write(md_table(rows))
        if buckets:
            fh.write("\n## Where each method wins\n\n"
                     "| ground-truth count | n | mean truth | ours MAE | "
                     "YOLOv8n MAE | winner |\n|---|---:|---:|---:|---:|---|\n")
            for b in buckets:
                fh.write(f"| {b['bucket']} | {b['n']} | {b['gt_mean']:.1f} | "
                         f"{b['ours_MAE']:.2f} | {b['yolo_MAE']:.2f} | "
                         f"{b['winner']} |\n")
    print(f"\ntables -> {args.out}")

    # --- qualitative figures --------------------------------------------
    best = args.models[0] if os.path.exists(args.models[0]) else args.models[-1]
    model = DensityRegressor.load(best)
    cfg = config_for(best, Config(work_width=960))
    est = CrowdDensityEstimator(cfg, model=model)
    yolo = next((d for d in dets if d.mode == "onnx"), None)
    haar = next((d for d in dets if d.mode == "haar"), None)

    for name in FIGURE_IMAGES:
        p = os.path.join(args.online, name)
        if not os.path.exists(p):
            continue
        img = cv2.imread(p)
        res = est.estimate(img)
        tiles = [V.banner(res.image.copy(), ["input"]),
                 V.annotate_result(res, "ours: density")]
        for det in (yolo, haar):
            if det is None:
                continue
            boxes, dt = det.detect(res.image)
            tiles.append(V.banner(det.draw(res.image, boxes),
                                  [det.name,
                                   f"{len(boxes)} detections   {dt * 1000:.0f} ms"]))
        rows_img = [np.hstack(tiles[:2]), np.hstack(tiles[2:4])]
        fig = np.vstack(rows_img)
        stem = os.path.splitext(name)[0][:44]
        cv2.imwrite(os.path.join(args.out, f"{stem}_three_way.jpg"), fig)
        print(f"{stem:<46} ours={res.total:7.1f}")
    print(f"figures -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
