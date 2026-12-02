"""Run the estimator on one image (or a folder) and write the visuals.

    python scripts/run_image.py data/online/Some_crowd.jpg
    python scripts/run_image.py data/online --out outputs/online --surface
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq.config import Config
from crowdq.model import config_for, load_or_heuristic
from crowdq.pipeline import CrowdDensityEstimator
from crowdq import visualize as V
from crowdq.detector_baseline import DetectorBaseline

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def collect(path: str):
    if os.path.isdir(path):
        out = []
        for e in IMG_EXT:
            out += glob.glob(os.path.join(path, "*" + e))
        return sorted(out)
    return [path]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--model", default="models/fusion_rf.joblib")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--work-width", type=int, default=None,
                    help="default: the width the model was trained at")
    ap.add_argument("--far-gain", type=float, default=3.0)
    ap.add_argument("--split-threshold", type=float, default=None)
    ap.add_argument("--surface", action="store_true", help="also write the 3D surface")
    ap.add_argument("--detector", action="store_true",
                    help="also run the HOG detector baseline")
    ap.add_argument("--yolo-onnx", default=None)
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    # start from the config the model was trained with, then let the
    # command line override the settings that do not change the features
    cfg = config_for(args.model, Config(), work_width=args.work_width)
    cfg = cfg.variant(perspective_far_gain=args.far_gain) \
        if cfg.use_perspective else cfg
    if args.split_threshold is not None:
        cfg = cfg.variant(split_threshold=args.split_threshold)
    fixed_cfg = cfg.variant(adaptive=False)
    model = load_or_heuristic(args.model)
    est = CrowdDensityEstimator(cfg, model=model)
    est_fixed = CrowdDensityEstimator(fixed_cfg, model=model)
    det = None
    if args.detector or args.yolo_onnx:
        det = DetectorBaseline(mode="onnx" if args.yolo_onnx else "hog",
                               onnx_path=args.yolo_onnx)

    summary = []
    for path in collect(args.input):
        img = cv2.imread(path)
        if img is None:
            print(f"  ! unreadable: {path}")
            continue
        stem = os.path.splitext(os.path.basename(path))[0]
        res = est.estimate(img)
        res_fixed = est_fixed.estimate(img)
        panel = V.make_panel(res.image, res, res_fixed)
        cv2.imwrite(os.path.join(args.out, f"{stem}_panel.jpg"), panel)
        cv2.imwrite(os.path.join(args.out, f"{stem}_heatmap.jpg"),
                    V.annotate_result(res, "adaptive quadtree"))

        row = {
            "file": os.path.basename(path),
            "count_adaptive": round(res.total, 1),
            "count_fixed_grid": round(res_fixed.total, 1),
            "regions_adaptive": res.n_regions,
            "regions_fixed": res_fixed.n_regions,
            "ms_adaptive": round(res.timings["total"] * 1000, 1),
            "fps_adaptive": round(res.fps, 1),
            "zones": res.level_counts(),
        }
        if det is not None:
            n, dt = det.count(res.image)
            row["detector"] = det.name
            row["count_detector"] = n
            row["ms_detector"] = round(dt * 1000, 1)
        if args.surface:
            V.density_surface(res, os.path.join(args.out, f"{stem}_surface.png"),
                              title=stem)
        summary.append(row)
        print(f"  {stem:<48} ours={res.total:7.1f}  grid={res_fixed.total:7.1f}  "
              f"regions={res.n_regions:4d}  {res.fps:5.1f} FPS")
        if args.show:
            cv2.imshow("panel", panel)
            if cv2.waitKey(0) == 27:
                break

    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n{len(summary)} image(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
