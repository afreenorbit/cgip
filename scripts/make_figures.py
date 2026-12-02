"""Build the report figures: the hero comparison and the failure cases.

    python scripts/make_figures.py --model models/fusion_rf.joblib
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq.config import Config
from crowdq import datasets as D
from crowdq.model import config_for, load_or_heuristic
from crowdq.pipeline import CrowdDensityEstimator
from crowdq import visualize as V
from crowdq.detector_baseline import DetectorBaseline

HERO = "Kumagaya_Station_platform_2017_07_05.jpg"
FAILURES = [
    ("Inside_an_abandoned_SNCB_B22490_type_K3_carriage_in_As_Belgi.jpg",
     "empty carriage: texture read as people"),
    ("Audience_for_Harry_Styles_Wembley_Stadium_Love_on_Tour_2022.jpg",
     "stadium crowd far outside the training range"),
    ("20260427Passengers_wait_for_buses_at_Mizue_Station.jpg",
     "foliage and signage compete with the queue"),
]


def stack_labelled(images, labels, width=900):
    out = []
    for img, text in zip(images, labels):
        h, w = img.shape[:2]
        img = cv2.resize(img, (width, int(width * h / w)))
        out.append(V.banner(img, [text], origin=(10, img.shape[0] - 40), scale=0.6))
    return np.vstack(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/fusion_tuned.joblib")
    ap.add_argument("--images", default="data/online")
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--work-width", type=int, default=None)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    cfg = config_for(args.model, Config(), work_width=args.work_width)
    model = load_or_heuristic(args.model)
    est = CrowdDensityEstimator(cfg, model=model)
    est_fixed = CrowdDensityEstimator(cfg.variant(adaptive=False), model=model)

    hero_path = os.path.join(args.images, HERO)
    if os.path.exists(hero_path):
        img = cv2.imread(hero_path)
        a, f = est.estimate(img), est_fixed.estimate(img)
        panel = V.make_panel(a.image, a, f)
        cv2.imwrite(os.path.join(args.out, "hero_adaptive_vs_grid.jpg"), panel)
        V.density_surface(a, os.path.join(args.out, "hero_density_surface.png"),
                          title="railway platform")
        print(f"hero: adaptive {a.total:.0f} in {a.n_regions} regions, "
              f"grid {f.total:.0f} in {f.n_regions}")

    # detector comparison: why counting by detection does not survive a crowd
    if os.path.exists(hero_path):
        det = DetectorBaseline(mode="hog")
        img = cv2.imread(hero_path)
        res = est.estimate(img)
        boxes, dt = det.detect(res.image)
        left = V.banner(det.draw(res.image, boxes),
                        [f"{det.name}", f"{len(boxes)} detections   "
                         f"{dt * 1000:.0f} ms"])
        right = V.annotate_result(res, "ours: density, not detection")
        cv2.imwrite(os.path.join(args.out, "detector_vs_density.jpg"),
                    np.hstack([left, right]))
        print(f"detector: {len(boxes)} detections vs our estimate {res.total:.0f}")

    # accuracy evidence: held-out images where the truth is known
    try:
        val = D.load_mixed_pool("data/real", "val")
    except Exception:
        val = []
    if val:
        val = sorted(val, key=lambda s: s.count)
        pick = [val[int(i * (len(val) - 1) / 7)] for i in range(8)]
        tiles = []
        for s_ in pick:
            s2 = s_.scaled(cfg.work_width)
            r = est.estimate(s2.image)
            err = r.total - s_.count
            tile = V.annotate_result(r, f"{getattr(s_, 'source', '')}",
                                     [f"truth = {s_.count}   ours = {r.total:.0f}"
                                      f"   error = {err:+.0f}"])
            tiles.append(cv2.resize(tile, (480, 360)))
        grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in (0, 4)])
        cv2.imwrite(os.path.join(args.out, "accuracy_vs_truth.jpg"), grid)
        print(f"accuracy figure: {len(pick)} held-out images with ground truth")

    imgs, labels = [], []
    for name, why in FAILURES:
        p = os.path.join(args.images, name)
        if not os.path.exists(p):
            continue
        res = est.estimate(cv2.imread(p))
        imgs.append(V.annotate_result(res, name[:44]))
        labels.append(f"{why}  ->  estimate {res.total:.0f}")
        print(f"failure: {name[:44]:<46} {res.total:7.1f}")
    if imgs:
        cv2.imwrite(os.path.join(args.out, "failure_cases.jpg"),
                    stack_labelled(imgs, labels))
    print(f"figures -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
