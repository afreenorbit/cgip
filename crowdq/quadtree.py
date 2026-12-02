"""Adaptive recursive subdivision of the frame - Programs 3 and 7.

The frame is a quadtree.  A node splits into four quadrants only when its
content is *ambiguous*: when the four children disagree about how busy they
are.  Uniform regions (empty sky, blank floor, a solid wall) stay large and
cost one feature vector; crowded, structured regions get subdivided until
each leaf is locally homogeneous.

`split_score` is the standard deviation of the perspective-weighted edge
density over the four candidate children.  It is computed from integral
images, so testing a split is O(1).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .config import Config
from .cues import FrameCues, _box_sum, _scaled_box

Box = Tuple[int, int, int, int]


def _child_boxes(box: Box) -> List[Box]:
    x0, y0, x1, y1 = box
    xm = (x0 + x1) // 2
    ym = (y0 + y1) // 2
    return [(x0, y0, xm, ym), (xm, y0, x1, ym),
            (x0, ym, xm, y1), (xm, ym, x1, y1)]


def _density(fc: FrameCues, box: Box) -> float:
    x0, y0, x1, y1 = _scaled_box(fc, box)
    area = max(1, (x1 - x0) * (y1 - y0))
    return _box_sum(fc.I_edge_w, x0, y0, x1, y1) / area


def split_score(fc: FrameCues, box: Box) -> float:
    """How much the four quadrants disagree, relative to the whole frame.

    Normalising by the frame's own mean edge density makes the criterion
    scale- and scene-invariant: the same threshold behaves the same way on a
    960 px photo of a bright market and on a 360 px dark CCTV frame, which an
    absolute threshold does not.
    """
    vals = [_density(fc, b) for b in _child_boxes(box)]
    h, w = fc.shape
    ref = _density(fc, (0, 0, w, h))          # frame mean, one integral lookup
    return float(np.std(vals)) / max(ref, 1e-4)


def build_quadtree(fc: FrameCues, cfg: Config) -> List[Tuple[Box, int]]:
    """Return the leaf regions as (box, depth) pairs."""
    h, w = fc.shape
    leaves: List[Tuple[Box, int]] = []
    stack: List[Tuple[Box, int]] = [((0, 0, w, h), 0)]

    while stack:
        box, depth = stack.pop()
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0

        too_small = min(bw, bh) < max(2 * cfg.min_region_px, 4)
        if depth >= cfg.max_depth or too_small:
            leaves.append((box, depth))
            continue

        if depth < cfg.min_depth:
            stack.extend((b, depth + 1) for b in _child_boxes(box))
            continue

        if split_score(fc, box) >= cfg.split_threshold:
            stack.extend((b, depth + 1) for b in _child_boxes(box))
        else:
            leaves.append((box, depth))

    return leaves


def build_fixed_grid(fc: FrameCues, cfg: Config) -> List[Tuple[Box, int]]:
    """Baseline (a): uniform grid of 4**fixed_depth cells, no splitting."""
    h, w = fc.shape
    n = 2 ** cfg.fixed_depth
    xs = np.linspace(0, w, n + 1).astype(int)
    ys = np.linspace(0, h, n + 1).astype(int)
    out: List[Tuple[Box, int]] = []
    for j in range(n):
        for i in range(n):
            box = (int(xs[i]), int(ys[j]), int(xs[i + 1]), int(ys[j + 1]))
            if box[2] > box[0] and box[3] > box[1]:
                out.append((box, cfg.fixed_depth))
    return out


def build_regions(fc: FrameCues, cfg: Config) -> List[Tuple[Box, int]]:
    return build_quadtree(fc, cfg) if cfg.adaptive else build_fixed_grid(fc, cfg)
