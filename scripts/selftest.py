"""Self-test: invariants the rest of the project relies on.

    python scripts/selftest.py        (no dataset or trained model needed)
"""
from __future__ import annotations

import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq.config import Config
from crowdq import cues as C
from crowdq import datasets as D
from crowdq import quadtree as Q
from crowdq import perspective as P
from crowdq.model import DensityRegressor, HeuristicModel
from crowdq.pipeline import CrowdDensityEstimator
from crowdq import visualize as V

FAILED = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    if not ok:
        FAILED.append(name)


def main() -> int:
    rng = np.random.default_rng(0)
    sample = D.synth_sample(rng, count=60)
    cfg = Config(work_width=480)
    est = CrowdDensityEstimator(cfg)

    print("quadtree")
    fc, leaves, feats, _ = est.extract_regions(sample.image)
    h, w = fc.shape
    cover = np.zeros((h, w), np.int32)
    for (x0, y0, x1, y1), _ in leaves:
        cover[y0:y1, x0:x1] += 1
    check("leaves tile the frame exactly once", bool((cover == 1).all()),
          f"{len(leaves)} leaves, min={cover.min()} max={cover.max()}")
    check("leaf labels sum to the frame count",
          sum(D.count_in_box(sample.scaled(cfg.work_width).points, b)
              for b, _ in leaves) == sample.count)
    check("depth never exceeds max_depth",
          max(d for _, d in leaves) <= cfg.max_depth)

    print("\nfixed grid")
    fixed = Q.build_fixed_grid(fc, cfg.variant(adaptive=False))
    check("grid has 4**fixed_depth cells", len(fixed) == 4 ** cfg.fixed_depth,
          f"{len(fixed)}")

    print("\nfeatures")
    check("feature matrix is finite", bool(np.isfinite(feats).all()))
    check("one column per feature name", feats.shape[1] == C.N_FEATURES)
    off = cfg.variant(use_face=False, use_fractal=False)
    masked = C.mask_features(feats, off)
    check("ablation masking zeroes the right columns",
          float(np.abs(masked[:, C.FEATURE_NAMES.index("fractal_dim")]).max()) == 0.0
          and float(np.abs(masked[:, C.FEATURE_NAMES.index("face_count")]).max()) == 0.0)

    print("\ndownscaled integral images")
    f1 = CrowdDensityEstimator(cfg.variant(integral_downscale=1)).extract_regions(
        sample.image)[2]
    dens = [C.FEATURE_NAMES.index(n) for n in
            ("edge_density", "fg_density", "int_mean", "persp_mean")]
    dev = float(np.abs(f1[:, dens] - feats[:, dens]).max())
    check("density features match the full-resolution ones", dev < 0.05, f"max dev {dev:.4f}")

    print("\nperspective")
    wmap = P.linear_weight_map(100, 50, far_gain=3.0)
    check("far rows weigh more than near rows",
          wmap[0, 0] > wmap[-1, 0] and abs(wmap[-1, 0] - 1.0) < 1e-5)
    quad = [(10, 10), (40, 10), (48, 90), (2, 90)]
    hw = P.homography_weight_map(100, 50, quad)
    check("homography weight map is positive and finite",
          bool(np.isfinite(hw).all() and (hw > 0).all()))

    print("\nfractal dimension")
    empty = np.zeros((64, 64), np.float32)
    full = np.ones((64, 64), np.float32)
    line = np.zeros((64, 64), np.float32)
    line[32, :] = 1
    d_empty = C.box_counting_dimension(empty)
    d_line = C.box_counting_dimension(line)
    d_full = C.box_counting_dimension(full)
    check("dimension ordering empty < line < filled",
          d_empty < d_line < d_full, f"{d_empty:.2f} < {d_line:.2f} < {d_full:.2f}")
    check("a straight line is close to dimension 1", abs(d_line - 1.0) < 0.15)

    print("\nmodel")
    X = np.asarray(feats, np.float32)
    y = np.asarray([D.count_in_box(sample.scaled(cfg.work_width).points, b)
                    for b, _ in leaves], np.float32)
    m = DensityRegressor.build(cfg.variant(rf_trees=20, rf_max_depth=8)).fit(X, y)
    p = m.predict(X)
    check("predictions are non-negative and finite",
          bool(np.isfinite(p).all() and (p >= 0).all()))
    check("training fit is better than predicting the mean",
          float(np.abs(p - y).mean()) < float(np.abs(y - y.mean()).mean()))
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "m.joblib")
        m.save(path)
        p2 = DensityRegressor.load(path).predict(X)
    check("saved model reloads identically", bool(np.allclose(p, p2)))
    check("heuristic fallback calibrates to a known total",
          abs(HeuristicModel().calibrate(X, 100.0).predict(X).sum() - 100.0) < 1.0)

    print("\npipeline and visuals")
    res = CrowdDensityEstimator(cfg, model=m).estimate(sample.image)
    check("total equals the sum of leaf counts",
          abs(res.total - sum(r.count for r in res.regions)) < 1e-6)
    check("density map has the frame shape", res.density_map.shape == fc.shape)
    check("levels respect the thresholds",
          all((r.level == "LOW") == (r.density < cfg.low_medium) for r in res.regions))
    check("timings are recorded", res.timings["total"] > 0)
    panel = V.make_panel(res.image, res, CrowdDensityEstimator(
        cfg.variant(adaptive=False), model=m).estimate(sample.image))
    check("panel renders", panel.ndim == 3 and panel.shape[0] > 0)

    print("\nvideo path")
    vest = CrowdDensityEstimator(cfg, model=m)
    vest.reset_video()
    totals = [vest.estimate(f, video=True).total
              for f, _ in D.synth_video(6, n_people=25)]
    check("video frames produce finite counts",
          all(np.isfinite(t) and t >= 0 for t in totals), f"{[round(t) for t in totals]}")

    print()
    if FAILED:
        print(f"{len(FAILED)} check(s) FAILED: {', '.join(FAILED)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
