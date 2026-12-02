"""Perspective (2D geometric) weighting - syllabus Program 8.

A pixel near the top of a frame is further from the camera, so it covers
more ground and the people in it are smaller.  We therefore give it a
larger weight: one "effective pixel" of ground area per image pixel is
`w(y)`, growing from 1.0 at the bottom row to `far_gain` at the horizon.

Two ways to build the map:
  * `linear_weight_map`  - no calibration, w(y) interpolated by row.
  * `homography_weight_map` - calibrated: the user clicks 4 points of a
    ground rectangle, we compute the homography to a bird's-eye plane and
    use the local Jacobian determinant as the per-pixel ground area.
"""
from __future__ import annotations

import numpy as np
import cv2


def linear_weight_map(h: int, w: int, far_gain: float = 3.0,
                      horizon_frac: float = 0.0) -> np.ndarray:
    """w(y) = 1 at the bottom row, `far_gain` at `horizon_frac` and above."""
    far_gain = max(1.0, float(far_gain))
    ys = np.linspace(0.0, 1.0, h, dtype=np.float32)      # 0 = top, 1 = bottom
    t = np.clip((ys - horizon_frac) / max(1e-6, 1.0 - horizon_frac), 0.0, 1.0)
    col = far_gain + (1.0 - far_gain) * t                 # far_gain -> 1.0
    return np.repeat(col[:, None], w, axis=1).astype(np.float32)


def homography_weight_map(h: int, w: int, src_quad, dst_size=(400, 400)) -> np.ndarray:
    """Per-pixel ground area from a calibrated ground-plane homography.

    `src_quad`: 4 image points (tl, tr, br, bl) of a rectangle lying flat on
    the ground.  Returns |det J| of the image->ground map, normalised so the
    bottom-centre pixel weighs 1.0.
    """
    src = np.asarray(src_quad, dtype=np.float32).reshape(4, 2)
    dw, dh = dst_size
    dst = np.float32([[0, 0], [dw, 0], [dw, dh], [0, dh]])
    H = cv2.getPerspectiveTransform(src, dst)

    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    ones = np.ones_like(xs)
    den = H[2, 0] * xs + H[2, 1] * ys + H[2, 2]
    den = np.where(np.abs(den) < 1e-6, 1e-6, den)
    # |det J| of a homography at (x,y) is |det H| / den**3
    detH = np.linalg.det(H)
    area = np.abs(detH) / np.abs(den) ** 3
    area = area.astype(np.float32) * ones
    ref = float(np.median(area[int(h * 0.9):, int(w * 0.4):int(w * 0.6)]))
    if ref <= 0:
        ref = float(np.median(area)) or 1.0
    wmap = area / ref
    return np.clip(wmap, 0.05, 50.0).astype(np.float32)


def uniform_weight_map(h: int, w: int) -> np.ndarray:
    return np.ones((h, w), dtype=np.float32)
