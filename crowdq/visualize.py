"""Visualisation - Programs 4 to 6 (2D/3D graphics).

* `heatmap_overlay`  density heatmap blended over the frame
* `draw_regions`     the quadtree leaves, coloured LOW / MEDIUM / HIGH
* `make_panel`       the hero image: original | cues | adaptive | fixed grid
* `render_surface` / `density_surface`  3D density surface, drawn with
  OpenCV alone: rotate the mesh, project it, paint it back to front
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .pipeline import Region, Result

LEVEL_COLOR = {"LOW": (90, 200, 90), "MEDIUM": (60, 200, 255), "HIGH": (60, 60, 255)}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def colorize(density_map: np.ndarray, vmax: Optional[float] = None) -> np.ndarray:
    v = float(vmax if vmax else max(1e-6, np.percentile(density_map, 99.5)))
    norm = np.clip(density_map / v, 0, 1)
    return cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)


def heatmap_overlay(image: np.ndarray, density_map: np.ndarray,
                    alpha: float = 0.5, vmax: Optional[float] = None) -> np.ndarray:
    hm = colorize(density_map, vmax)
    return cv2.addWeighted(image, 1.0 - alpha, hm, alpha, 0)


def draw_regions(image: np.ndarray, regions: List[Region], show_counts: bool = True,
                 thickness: int = 1) -> np.ndarray:
    out = image.copy()
    for r in regions:
        x0, y0, x1, y1 = r.box
        cv2.rectangle(out, (x0, y0), (x1 - 1, y1 - 1), LEVEL_COLOR[r.level], thickness)
        if show_counts and r.count >= 0.5 and (x1 - x0) > 46 and (y1 - y0) > 22:
            cv2.putText(out, f"{r.count:.0f}", (x0 + 3, y0 + 15), FONT, 0.42,
                        LEVEL_COLOR[r.level], 1, cv2.LINE_AA)
    return out


def banner(image: np.ndarray, lines: List[str], origin=(10, 10),
           scale: float = 0.55) -> np.ndarray:
    out = image.copy()
    pad, lh = 8, int(26 * scale / 0.55)
    w = int(max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t in lines) + 2 * pad)
    h = lh * len(lines) + 2 * pad
    x, y = origin
    roi = out[y:y + h, x:x + w]
    if roi.size:
        cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0, roi)
    for i, t in enumerate(lines):
        cv2.putText(out, t, (x + pad, y + pad + lh * (i + 1) - 7), FONT, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def legend(image: np.ndarray) -> np.ndarray:
    out = image.copy()
    h, w = out.shape[:2]
    x, y = w - 150, h - 92
    roi = out[y:y + 82, x:x + 140]
    if roi.size:
        cv2.addWeighted(roi, 0.35, np.zeros_like(roi), 0.65, 0, roi)
    cv2.putText(out, "density zone", (x + 10, y + 18), FONT, 0.42, (255, 255, 255), 1,
                cv2.LINE_AA)
    for i, lv in enumerate(("LOW", "MEDIUM", "HIGH")):
        yy = y + 36 + i * 16
        cv2.rectangle(out, (x + 10, yy - 8), (x + 26, yy + 2), LEVEL_COLOR[lv], -1)
        cv2.putText(out, lv, (x + 34, yy), FONT, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def annotate_result(res: Result, title: str, extra: Optional[List[str]] = None,
                    alpha: float = 0.45, vmax: Optional[float] = None) -> np.ndarray:
    img = heatmap_overlay(res.image, res.density_map, alpha=alpha, vmax=vmax)
    img = draw_regions(img, res.regions)
    lv = res.level_counts()
    lines = [title,
             f"count = {res.total:.1f}   regions = {res.n_regions}",
             f"L/M/H zones = {lv['LOW']}/{lv['MEDIUM']}/{lv['HIGH']}   "
             f"{res.timings.get('total', 0) * 1000:.0f} ms ({res.fps:.1f} FPS)"]
    if extra:
        lines += extra
    return legend(banner(img, lines))


def cue_strip(res: Result) -> np.ndarray:
    """Edges | foreground | perspective weight, side by side."""
    fc = res.cues
    edges = cv2.cvtColor((fc.edges * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    fg = cv2.cvtColor((fc.fg * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    wm = fc.wmap / max(1e-6, fc.wmap.max())
    wmv = cv2.applyColorMap((wm * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    for img, name in ((edges, "edges"), (fg, "foreground"), (wmv, "perspective w")):
        cv2.putText(img, name, (8, 22), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.hstack([edges, fg, wmv])


def _grid(images: List[np.ndarray], cols: int = 2) -> np.ndarray:
    rows = []
    for i in range(0, len(images), cols):
        chunk = images[i:i + cols]
        while len(chunk) < cols:
            chunk.append(np.zeros_like(chunk[0]))
        rows.append(np.hstack(chunk))
    return np.vstack(rows)


def make_panel(frame: np.ndarray, adaptive: Result, fixed: Result,
               gt: Optional[float] = None) -> np.ndarray:
    """Hero image: original, cues, adaptive quadtree, fixed grid."""
    vmax = max(np.percentile(adaptive.density_map, 99.5),
               np.percentile(fixed.density_map, 99.5), 1e-6)
    orig = banner(frame, ["input frame" + (f"   ground truth = {gt:g}" if gt else "")])
    strip = cue_strip(adaptive)
    strip = cv2.resize(strip, (frame.shape[1], frame.shape[0]))
    a = annotate_result(adaptive, "ADAPTIVE quadtree (ours)",
                        [f"err = {adaptive.total - gt:+.1f}"] if gt else None, vmax=vmax)
    f = annotate_result(fixed, "FIXED grid (baseline)",
                        [f"err = {fixed.total - gt:+.1f}"] if gt else None, vmax=vmax)
    return _grid([orig, strip, a, f], cols=2)


def _rot(pitch: float, yaw: float) -> np.ndarray:
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], np.float32)
    rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    return rx @ rz


def render_surface(density_map: np.ndarray, size=(900, 620), bins: int = 44,
                   pitch: float = 1.02, yaw: float = -0.62,
                   title: str = "", subtitle: str = "",
                   vmax: Optional[float] = None) -> np.ndarray:
    """3D density surface drawn with OpenCV only - Programs 5 and 6.

    The mesh is rotated, projected with a simple perspective divide and
    painted back to front (painter's algorithm), the same pipeline the
    OpenGL programs in the lab do in hardware.
    """
    W, H = size
    canvas = np.full((H, W, 3), 18, np.uint8)
    dm = cv2.resize(density_map.astype(np.float32), (bins, bins),
                    interpolation=cv2.INTER_AREA)
    # the 98th percentile keeps one freak far-field cell from flattening
    # everything else into the floor
    v = float(vmax if vmax else max(1e-6, np.percentile(dm, 98.0)))
    z = np.clip(dm / v, 0, 1.4)

    gx, gy = np.meshgrid(np.linspace(-1, 1, bins), np.linspace(-1, 1, bins))
    pts = np.stack([gx, gy, z * 0.75], axis=-1).reshape(-1, 3)
    rot = _rot(pitch, yaw)
    cam = pts @ rot.T
    depth = cam[:, 1] + 4.0
    f = 2.1 * min(W, H) * 0.56
    sx = (cam[:, 0] * f / depth + W * 0.5)
    sy = (-cam[:, 2] * f / depth + H * 0.60)
    scr = np.stack([sx, sy], axis=-1).reshape(bins, bins, 2)
    dep = depth.reshape(bins, bins)

    quads = []
    for j in range(bins - 1):
        for i in range(bins - 1):
            quad = np.array([scr[j, i], scr[j, i + 1],
                             scr[j + 1, i + 1], scr[j + 1, i]], np.int32)
            zz = float(z[j:j + 2, i:i + 2].mean())
            dd = float(dep[j:j + 2, i:i + 2].mean())
            quads.append((dd, quad, zz))
    quads.sort(key=lambda q: -q[0])                   # far first

    lut = cv2.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1),
                            cv2.COLORMAP_JET).reshape(-1, 3)
    for _, quad, zz in quads:
        col = lut[int(np.clip(zz / 1.4, 0, 1) * 255)]
        cv2.fillConvexPoly(canvas, quad, tuple(int(c) for c in col), cv2.LINE_AA)
        cv2.polylines(canvas, [quad], True, tuple(int(c * 0.55) for c in col), 1,
                      cv2.LINE_AA)

    if title:
        cv2.putText(canvas, title, (16, 30), FONT, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
    if subtitle:
        cv2.putText(canvas, subtitle, (16, 54), FONT, 0.5, (200, 200, 200), 1,
                    cv2.LINE_AA)
    cv2.putText(canvas, "height = people per 10k perspective-corrected pixels",
                (16, H - 16), FONT, 0.45, (170, 170, 170), 1, cv2.LINE_AA)
    return canvas


def density_surface(res: Result, out_path: str, title: str = "crowd density surface",
                    bins: int = 44) -> str:
    """Write the 3D density surface for a result."""
    img = render_surface(res.density_map, bins=bins, title=title,
                         subtitle=f"total = {res.total:.1f} people, "
                                  f"{res.n_regions} regions")
    cv2.imwrite(out_path, img)
    return out_path
