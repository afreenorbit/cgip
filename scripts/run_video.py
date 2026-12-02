"""Run the estimator on a video or webcam, with the MOG2 foreground cue live.

    python scripts/run_video.py data/clip.mp4 --save outputs/demo.mp4
    python scripts/run_video.py 0 --show           # webcam
Keys while showing: q/ESC quit, f toggle adaptive vs fixed grid, h toggle heatmap.
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq.config import Config
from crowdq.model import config_for, load_or_heuristic
from crowdq.pipeline import CrowdDensityEstimator
from crowdq import visualize as V


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source", help="video path, or a camera index like 0")
    ap.add_argument("--model", default="models/fusion_rf.joblib")
    ap.add_argument("--save", default=None)
    ap.add_argument("--work-width", type=int, default=None,
                    help="default: the width the model was trained at")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--gt", default=None,
                    help="JSON with {\"counts\": [...]} to report per-frame error")
    ap.add_argument("--side-by-side", action="store_true",
                    help="write adaptive and fixed grid next to each other")
    args = ap.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"cannot open {args.source}")
        return 2

    cfg = config_for(args.model, Config(), work_width=args.work_width)
    model = load_or_heuristic(args.model)
    est = CrowdDensityEstimator(cfg, model=model)
    est.reset_video()
    est_fixed = CrowdDensityEstimator(cfg.variant(adaptive=False), model=model)
    est_fixed.reset_video()

    gt = None
    if args.gt and os.path.exists(args.gt):
        import json
        with open(args.gt, encoding="utf-8") as fh:
            gt = json.load(fh)["counts"]

    writer = None
    adaptive, heat = True, True
    i, totals = 0, []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        res = est.estimate(frame, video=True)
        if args.side_by_side:
            res_f = est_fixed.estimate(frame, video=True)
            vis = np.hstack([
                V.annotate_result(res, "ADAPTIVE quadtree",
                                  alpha=0.45 if heat else 0.0),
                V.annotate_result(res_f, "FIXED grid",
                                  alpha=0.45 if heat else 0.0)])
        else:
            cur = res if adaptive else est_fixed.estimate(frame, video=True)
            vis = V.annotate_result(cur, "ADAPTIVE quadtree" if adaptive
                                    else "FIXED grid",
                                    alpha=0.45 if heat else 0.0)
        totals.append(res.total)
        if gt is not None and i - 1 < len(gt):
            vis = V.banner(vis, [f"ground truth = {gt[i - 1]}   "
                                 f"error = {res.total - gt[i - 1]:+.1f}"],
                           origin=(10, vis.shape[0] - 46))
        if args.save:
            if writer is None:
                os.makedirs(os.path.dirname(os.path.abspath(args.save)), exist_ok=True)
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (vis.shape[1], vis.shape[0]))
            writer.write(vis)
        if args.show:
            cv2.imshow("crowd density", vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q")):
                break
            if k == ord("f"):
                adaptive = not adaptive
            if k == ord("h"):
                heat = not heat
        if args.max_frames and i >= args.max_frames:
            break

    cap.release()
    if writer:
        writer.release()
        print(f"saved {args.save}")
    cv2.destroyAllWindows()
    if totals:
        print(f"{i} frames   mean count = {np.mean(totals):.1f}   "
              f"peak = {np.max(totals):.1f}")
        if gt is not None:
            g = np.asarray(gt[:len(totals)], float)
            p = np.asarray(totals[:len(g)], float)
            print(f"ground truth mean = {g.mean():.1f}   "
                  f"MAE = {np.abs(p - g).mean():.2f}   "
                  f"RMSE = {np.sqrt(((p - g) ** 2).mean()):.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
