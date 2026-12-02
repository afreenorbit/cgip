"""End-to-end estimator: image/frame in, regions + counts + heatmap out."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from . import cues as C
from . import quadtree as Q
from .model import HeuristicModel, DensityRegressor, load_or_heuristic

Box = Tuple[int, int, int, int]
LEVELS = ("LOW", "MEDIUM", "HIGH")


@dataclass
class Region:
    box: Box
    depth: int
    features: np.ndarray
    count: float = 0.0
    density: float = 0.0      # people per 10k perspective-corrected pixels
    level: str = "LOW"

    @property
    def area(self) -> int:
        x0, y0, x1, y1 = self.box
        return (x1 - x0) * (y1 - y0)


@dataclass
class Result:
    image: np.ndarray                 # the working-resolution BGR frame
    regions: List[Region]
    total: float
    density_map: np.ndarray
    timings: dict = field(default_factory=dict)
    cues: Optional[C.FrameCues] = None

    @property
    def n_regions(self) -> int:
        return len(self.regions)

    @property
    def fps(self) -> float:
        t = self.timings.get("total", 0.0)
        return (1.0 / t) if t > 0 else float("inf")

    def level_counts(self) -> dict:
        out = {k: 0 for k in LEVELS}
        for r in self.regions:
            out[r.level] += 1
        return out


class CrowdDensityEstimator:
    """The full adaptive classical pipeline."""

    def __init__(self, cfg: Optional[Config] = None, model=None,
                 model_path: Optional[str] = None,
                 weight_map: Optional[np.ndarray] = None):
        self.cfg = cfg or Config()
        self.model = model if model is not None else load_or_heuristic(model_path)
        self.weight_map = weight_map
        self._video_fg: Optional[C.VideoForeground] = None

    # ------------------------------------------------------------------
    def reset_video(self) -> None:
        """Start a fresh MOG2 background model (call once per video)."""
        self._video_fg = C.VideoForeground()

    def _foreground(self, bgr: np.ndarray, video: bool) -> Optional[np.ndarray]:
        if not video or not self.cfg.use_foreground:
            return None
        if self._video_fg is None:
            self.reset_video()
        return self._video_fg.apply(bgr)

    # ------------------------------------------------------------------
    def extract_regions(self, bgr: np.ndarray, video: bool = False):
        """Cues + quadtree + per-region features (no counting yet)."""
        cfg = self.cfg
        t0 = time.perf_counter()
        bgr_w, _ = C.preprocess(bgr, cfg)
        fg = self._foreground(bgr_w, video)
        fc = C.build_frame_cues(bgr_w, cfg, fg_mask=fg, wmap=self.weight_map)
        t_cues = time.perf_counter() - t0

        t1 = time.perf_counter()
        leaves = Q.build_regions(fc, cfg)
        t_split = time.perf_counter() - t1

        t2 = time.perf_counter()
        feats = np.stack([C.region_features(fc, b, d, cfg) for b, d in leaves])
        feats = C.mask_features(feats, cfg)
        t_feat = time.perf_counter() - t2

        timings = {"cues": t_cues, "split": t_split, "features": t_feat}
        return fc, leaves, feats, timings

    # ------------------------------------------------------------------
    def estimate(self, bgr: np.ndarray, video: bool = False) -> Result:
        t_start = time.perf_counter()
        fc, leaves, feats, timings = self.extract_regions(bgr, video=video)

        t3 = time.perf_counter()
        counts = np.asarray(self.model.predict(feats), dtype=np.float64)
        timings["fusion"] = time.perf_counter() - t3
        timings["total"] = time.perf_counter() - t_start

        regions: List[Region] = []
        for (box, depth), f, c in zip(leaves, feats, counts):
            w_area = max(1e-6, float(f[C.FEATURE_NAMES.index("w_area")]))
            dens = float(c) / w_area
            regions.append(Region(box=box, depth=depth, features=f,
                                  count=float(c), density=dens,
                                  level=self.level_of(dens)))

        dmap = self.density_map(fc.shape, regions)
        return Result(image=fc.bgr, regions=regions, total=float(counts.sum()),
                      density_map=dmap, timings=timings, cues=fc)

    # ------------------------------------------------------------------
    def level_of(self, density: float) -> str:
        if density < self.cfg.low_medium:
            return "LOW"
        if density < self.cfg.medium_high:
            return "MEDIUM"
        return "HIGH"

    @staticmethod
    def density_map(shape, regions: List[Region], smooth: bool = True) -> np.ndarray:
        h, w = shape
        m = np.zeros((h, w), np.float32)
        for r in regions:
            x0, y0, x1, y1 = r.box
            m[y0:y1, x0:x1] = r.density
        if smooth:
            k = max(3, (min(h, w) // 24) | 1)
            m = cv2.GaussianBlur(m, (k, k), 0)
        return m

    # ------------------------------------------------------------------
    def calibrate_heuristic(self, bgr: np.ndarray, known_total: float) -> None:
        """One-image calibration of the untrained fallback model."""
        if not isinstance(self.model, HeuristicModel):
            return
        _, _, feats, _ = self.extract_regions(bgr)
        self.model.calibrate(feats, known_total)
