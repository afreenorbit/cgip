"""Training the fusion regressor on per-region supervision."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .config import Config
from .datasets import Sample, count_in_box
from .model import DensityRegressor
from .pipeline import CrowdDensityEstimator


def region_dataset(samples: List[Sample], cfg: Config,
                   verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (X, y, image_index) over every leaf region of every sample."""
    est = CrowdDensityEstimator(cfg)
    Xs, ys, idx = [], [], []
    for i, s in enumerate(samples):
        s = s.scaled(cfg.work_width)
        _, leaves, feats, _ = est.extract_regions(s.image)
        labels = np.asarray([count_in_box(s.points, b) for b, _ in leaves], np.float32)
        Xs.append(feats)
        ys.append(labels)
        idx.append(np.full(len(labels), i, np.int32))
        if verbose and (i + 1) % 25 == 0:
            print(f"  features: {i + 1}/{len(samples)} images", flush=True)
    return (np.concatenate(Xs), np.concatenate(ys), np.concatenate(idx))


def train_model(samples: List[Sample], cfg: Config,
                save_path: Optional[str] = None,
                verbose: bool = True,
                calibrate: bool = False,
                max_rows: int = 0) -> DensityRegressor:
    X, y, idx = region_dataset(samples, cfg, verbose=verbose)
    if max_rows and X.shape[0] > max_rows:
        # a fine partition produces hundreds of thousands of regions; past a
        # few hundred thousand the forest costs hours and gains nothing
        keep = np.random.default_rng(0).choice(X.shape[0], max_rows, replace=False)
        if verbose:
            print(f"  subsampling {X.shape[0]} -> {max_rows} regions", flush=True)
        X, y, idx = X[keep], y[keep], idx[keep]
    if verbose:
        print(f"  fitting {cfg.regressor} on {X.shape[0]} regions "
              f"({X.shape[1]} features)", flush=True)
    model = DensityRegressor.build(cfg).fit(X, y)
    if calibrate:
        scale = model.fit_frame_scale(X, y, idx)
        if verbose:
            print(f"  frame calibration scale = {scale:.3f}", flush=True)
    if save_path:
        model.save(save_path)
    return model
