"""Fusion stage: per-region cues -> people count in that region.

The frame total is simply the sum over leaves, so the model never has to
know how many regions there are or how big they are - the geometry is part
of the feature vector.

Counts are square-root transformed before fitting (variance-stabilising for
count data), and predictions are clipped at zero.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import joblib

from .config import Config
from .cues import FEATURE_NAMES, N_FEATURES
from .forest import RandomForestRegressorNP, RidgeRegressorNP

# scikit-learn is used when it imports; the NumPy implementations in
# crowdq.forest are the fallback (and the default on machines where
# sklearn's compiled extensions are blocked).
try:                                              # pragma: no cover
    from sklearn.ensemble import RandomForestRegressor as _SkForest
    from sklearn.linear_model import Ridge as _SkRidge
    from sklearn.pipeline import make_pipeline as _sk_pipeline
    from sklearn.preprocessing import StandardScaler as _SkScaler
    import numpy as _np
    _SkForest(n_estimators=2, max_depth=2).fit(_np.zeros((4, 2)), _np.zeros(4))
    SKLEARN_AVAILABLE = True
except Exception:                                 # pragma: no cover
    SKLEARN_AVAILABLE = False


def _sk_forest(cfg: Config):
    if not SKLEARN_AVAILABLE:
        return None
    return _SkForest(n_estimators=cfg.rf_trees, max_depth=cfg.rf_max_depth,
                     min_samples_leaf=2, n_jobs=-1, random_state=0)


def _sk_ridge():
    if not SKLEARN_AVAILABLE:
        return None
    return _sk_pipeline(_SkScaler(), _SkRidge(alpha=1.0))


class HeuristicModel:
    """Untrained fallback so the demo runs before any training.

    count ~= gain * weighted_ground_area * (edge_density + foreground_density)
    `gain` is a single scalar you can calibrate on one labelled image.
    """

    def __init__(self, gain: float = 0.45):
        self.gain = float(gain)
        self.feature_names = list(FEATURE_NAMES)
        self.trained = False

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        w_area = X[:, FEATURE_NAMES.index("w_area")]
        ed = X[:, FEATURE_NAMES.index("edge_density")]
        fg = X[:, FEATURE_NAMES.index("fg_density")]
        fc = X[:, FEATURE_NAMES.index("face_count")]
        act = np.clip(ed, 0, None) + 0.5 * np.clip(fg, 0, None)
        return np.clip(self.gain * w_area * act * 10.0 + 0.3 * fc, 0.0, None)

    def calibrate(self, X: np.ndarray, total: float) -> "HeuristicModel":
        base = self.predict(X).sum()
        if base > 1e-6:
            self.gain *= float(total) / float(base)
        return self


@dataclass
class DensityRegressor:
    """Trained fusion model (random forest or ridge)."""

    kind: str = "rf"
    model: object = None
    sqrt_target: bool = False
    feature_names: Optional[list] = None
    trained: bool = False
    frame_scale: float = 1.0      # post-hoc frame-level calibration (see fit_frame_scale)

    # ------------------------------------------------------------------
    @staticmethod
    def build(cfg: Config) -> "DensityRegressor":
        if cfg.regressor == "ridge":
            m = _sk_ridge()
            if m is None:
                m = RidgeRegressorNP(alpha=1.0)
        else:
            m = _sk_forest(cfg)
            if m is None:
                m = RandomForestRegressorNP(
                    n_estimators=cfg.rf_trees, max_depth=cfg.rf_max_depth,
                    min_samples_leaf=2, random_state=0)
        return DensityRegressor(kind=cfg.regressor, model=m,
                                feature_names=list(FEATURE_NAMES))

    # ------------------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "DensityRegressor":
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float64)
        t = np.sqrt(np.clip(y, 0, None)) if self.sqrt_target else y
        self.model.fit(X, t)
        self.trained = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        p = np.asarray(self.model.predict(X), dtype=np.float64)
        if self.sqrt_target:
            p = np.clip(p, 0, None) ** 2
        return np.clip(p, 0.0, None) * self.frame_scale

    def fit_frame_scale(self, X: np.ndarray, y: np.ndarray,
                        frame_index: np.ndarray) -> float:
        """One scalar that removes the systematic frame-level bias.

        Summing many small per-region predictions accumulates a bias even
        when each region is individually reasonable.  Least squares through
        the origin on the training frames removes it:
        scale = sum(pred_i * gt_i) / sum(pred_i^2) over frames.
        """
        self.frame_scale = 1.0
        p = self.predict(X)
        n = int(frame_index.max()) + 1 if frame_index.size else 0
        pf = np.array([p[frame_index == i].sum() for i in range(n)])
        gf = np.array([y[frame_index == i].sum() for i in range(n)])
        denom = float((pf * pf).sum())
        self.frame_scale = float((pf * gf).sum() / denom) if denom > 1e-9 else 1.0
        return self.frame_scale

    # ------------------------------------------------------------------
    def feature_importance(self):
        m = self.model
        imp = getattr(m, "feature_importances_", None)
        if imp is None and hasattr(m, "steps"):
            last = m.steps[-1][1]
            imp = np.abs(getattr(last, "coef_", np.zeros(N_FEATURES)))
        if imp is None and hasattr(m, "coef_"):
            imp = np.abs(m.coef_)
        if imp is None:
            return []
        imp = np.asarray(imp, dtype=float)
        s = imp.sum() or 1.0
        order = np.argsort(-imp)
        return [(FEATURE_NAMES[i], float(imp[i] / s)) for i in order]

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str) -> "DensityRegressor":
        return joblib.load(path)


def config_for(model_path: Optional[str], fallback: Config,
               work_width: Optional[int] = None) -> Config:
    """The Config a model was trained with, if its sidecar JSON exists.

    `scripts/train.py` writes `<model>_config.json` next to every model.
    Running a model under different settings feeds it features it never saw
    in training, so the sidecar wins over the defaults.

    The working width matters more than it looks: blob counts, corner
    density and ground area are all resolution dependent, so running a model
    trained at 640 px on 960 px frames more than doubles its error
    (MAE 9.6 -> 23.0 measured on the held-out split).  The width therefore
    comes from the sidecar too, unless the caller passes one explicitly.
    """
    if not model_path:
        return fallback
    side = os.path.splitext(model_path)[0] + "_config.json"
    if not os.path.exists(side):
        return fallback
    try:
        cfg = Config.from_json(side)
    except Exception as exc:                      # pragma: no cover
        print(f"[crowdq] ignoring {side}: {exc}")
        return fallback
    return cfg.variant(work_width=work_width or cfg.work_width,
                       low_medium=fallback.low_medium,
                       medium_high=fallback.medium_high,
                       adaptive=fallback.adaptive,
                       fixed_depth=fallback.fixed_depth)


def load_or_heuristic(path: Optional[str]):
    if path and os.path.exists(path):
        try:
            return DensityRegressor.load(path)
        except Exception as exc:                      # pragma: no cover
            print(f"[crowdq] could not load model {path}: {exc}; using heuristic")
    return HeuristicModel()
