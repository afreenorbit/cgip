"""Per-region image cues - the explainable features the regressor fuses.

Everything expensive is computed ONCE per frame as a full-resolution map;
per-region statistics then come from integral images, so adding regions
costs almost nothing. That is what makes the adaptive quadtree cheap.

Syllabus links
  blur + Canny/Sobel edges .......... Program 9
  background subtraction (MOG2) ..... image-processing fundamentals
  Haar face detection ............... Program 10
  box-counting fractal dimension .... Programs 3 and 7 (recursive geometry)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .config import Config
from . import perspective as persp

FEATURE_NAMES: List[str] = [
    "w_area",        # perspective-corrected ground area (per 10k px)
    "area_frac",     # fraction of the frame
    "log_area",
    "edge_density",
    "edge_density_w",
    "grad_mean",
    "grad_std",
    "fg_density",
    "fg_density_w",
    "lap_energy",
    "int_mean",
    "int_std",
    "fractal_dim",
    "face_count",
    "face_density",
    "persp_mean",
    "cx_frac",
    "cy_frac",
    "depth",
    "edge_density_coarse",   # Canny on a half-scale image: texture scale cue
    "edge_ratio",            # fine / coarse edges ~ how big the heads are
    "corner_density",        # FAST corners per pixel
    "blob_count",            # foreground connected components centred here
    "blob_mean_area",        # their mean area (person size in this region)
    "blob_area_frac",        # their total area over the region area
    # frame-level context: lets one region know what the whole scene looks
    # like, which is how the regressor calibrates "how big is a person here"
    "frame_edge_density",
    "frame_fg_density",
    "frame_blob_count",
    "frame_blob_mean_area",
    "frame_corner_density",
    # colour: vegetation and sky are edge-rich but never crowded, and a
    # single grey-level pipeline cannot tell them from a packed platform
    "sat_mean",
    "green_excess",
    "chroma_std",
]
N_FEATURES = len(FEATURE_NAMES)

# feature groups, used by the ablation study to switch cues off
CUE_GROUPS = {
    "edges": ["edge_density", "edge_density_w", "grad_mean", "grad_std",
              "edge_density_coarse", "edge_ratio"],
    "foreground": ["fg_density", "fg_density_w", "blob_count", "blob_mean_area",
                   "blob_area_frac"],
    "fractal": ["fractal_dim"],
    "texture": ["lap_energy", "int_mean", "int_std", "corner_density"],
    "face": ["face_count", "face_density"],
    "perspective": ["persp_mean", "edge_density_w", "fg_density_w"],
    "geometry": ["w_area", "area_frac", "log_area", "cx_frac", "cy_frac", "depth"],
    "context": ["frame_edge_density", "frame_fg_density", "frame_blob_count",
                "frame_blob_mean_area", "frame_corner_density"],
    "colour": ["sat_mean", "green_excess", "chroma_std"],
}

_FACE_CASCADE: Optional[cv2.CascadeClassifier] = None
_BODY_CASCADE: Optional[cv2.CascadeClassifier] = None


def _cascade(name: str) -> Optional[cv2.CascadeClassifier]:
    clf = cv2.CascadeClassifier(cv2.data.haarcascades + name)
    return None if clf.empty() else clf


def _face_cascades():
    global _FACE_CASCADE, _BODY_CASCADE
    if _FACE_CASCADE is None:
        _FACE_CASCADE = _cascade("haarcascade_frontalface_default.xml")
    if _BODY_CASCADE is None:
        _BODY_CASCADE = _cascade("haarcascade_upperbody.xml")
    return _FACE_CASCADE, _BODY_CASCADE


# ----------------------------------------------------------------------
# preprocessing
# ----------------------------------------------------------------------
def preprocess(bgr: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Resize to the working width, return (bgr, blurred gray)."""
    if cfg.work_width and bgr.shape[1] != cfg.work_width:
        scale = cfg.work_width / bgr.shape[1]
        new_h = max(1, int(round(bgr.shape[0] * scale)))
        interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
        bgr = cv2.resize(bgr, (cfg.work_width, new_h), interpolation=interp)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = max(1, cfg.blur_ksize | 1)
    if cfg.blur == "gaussian":
        gray_b = cv2.GaussianBlur(gray, (k, k), 0)
    elif cfg.blur == "median":
        gray_b = cv2.medianBlur(gray, k)
    else:
        gray_b = gray
    return bgr, gray_b


def edge_map(gray_b: np.ndarray, cfg: Config) -> Tuple[np.ndarray, np.ndarray]:
    """Return (binary edges in {0,1} float32, gradient magnitude float32)."""
    gx = cv2.Sobel(gray_b, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_b, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    if cfg.edge == "canny":
        e = cv2.Canny(gray_b, cfg.canny_lo, cfg.canny_hi)
        binary = (e > 0).astype(np.float32)
    else:
        thr = float(np.percentile(mag, 90))
        binary = (mag >= max(thr, 1e-6)).astype(np.float32)
    return binary, (mag / 255.0).astype(np.float32)   # normalised magnitude


def foreground_mask_image(gray_b: np.ndarray) -> np.ndarray:
    """Single-image stand-in for MOG2.

    A still photo has no temporal background model, so we estimate the
    background with a large median blur (it keeps smooth walls and ground and
    wipes out people), threshold the residual, and clean it up with
    morphology - the same reasoning as MOG2, done spatially.
    """
    small = cv2.pyrDown(gray_b)
    bg = cv2.medianBlur(small, 17)
    bg = cv2.resize(bg, (gray_b.shape[1], gray_b.shape[0]),
                    interpolation=cv2.INTER_LINEAR)
    diff = cv2.absdiff(gray_b, bg)
    _, m = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    return (m > 0).astype(np.float32)


class VideoForeground:
    """MOG2 background subtraction + morphology for video streams."""

    def __init__(self, history: int = 300, var_threshold: float = 24.0):
        self.sub = cv2.createBackgroundSubtractorMOG2(
            history=history, varThreshold=var_threshold, detectShadows=True)
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    def apply(self, bgr: np.ndarray) -> np.ndarray:
        m = self.sub.apply(bgr)
        m[m == 127] = 0                      # drop shadows
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel, iterations=1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        return (m > 0).astype(np.float32)


def detect_faces(bgr: np.ndarray, cfg: Config) -> np.ndarray:
    """Haar frontal faces (+ upper bodies); returns Nx2 array of centres.

    Detection runs on a width-capped copy (`face_detect_width`): Haar is the
    most expensive classical cue, and heads below ~18 px are not detected at
    full resolution either.
    """
    face, body = _face_cascades()
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    scale = 1.0
    cap = getattr(cfg, "face_detect_width", 0)
    if cap and gray.shape[1] > cap:
        scale = cap / gray.shape[1]
        gray = cv2.resize(gray, (cap, max(1, int(round(gray.shape[0] * scale)))),
                          interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    out = []
    cascades = [(face, 16)]
    if getattr(cfg, "use_upperbody", False):
        cascades.append((body, 40))
    for clf, min_sz in cascades:
        if clf is None:
            continue
        try:
            dets = clf.detectMultiScale(gray, scaleFactor=cfg.face_scale,
                                        minNeighbors=cfg.face_min_neighbors,
                                        minSize=(min_sz, min_sz))
        except cv2.error:
            continue
        for (x, y, w, h) in dets:
            out.append(((x + w * 0.5) / scale, (y + h * 0.5) / scale))
    if not out:
        return np.zeros((0, 2), dtype=np.float32)
    return np.asarray(out, dtype=np.float32)


# ----------------------------------------------------------------------
# frame-level cue bundle
# ----------------------------------------------------------------------
@dataclass
class FrameCues:
    bgr: np.ndarray
    gray: np.ndarray
    edges: np.ndarray            # {0,1}
    grad: np.ndarray
    fg: np.ndarray               # {0,1}
    lap: np.ndarray
    wmap: np.ndarray             # perspective weight
    faces: np.ndarray            # Nx2 centres
    I_edge: np.ndarray
    I_edge_w: np.ndarray
    I_grad: np.ndarray
    I_grad2: np.ndarray
    I_fg: np.ndarray
    I_fg_w: np.ndarray
    I_lap: np.ndarray
    I_int: np.ndarray
    I_int2: np.ndarray
    I_w: np.ndarray
    I_face: np.ndarray
    I_edge_c: np.ndarray
    I_corner: np.ndarray
    I_blob: np.ndarray
    I_blob_area: np.ndarray
    I_sat: np.ndarray
    I_green: np.ndarray
    I_green2: np.ndarray
    isc: int = 1                 # integral images are built at 1/isc scale
    context: Optional[np.ndarray] = None   # frame-level context features

    @property
    def shape(self):
        return self.gray.shape[:2]


def coarse_edge_map(gray_b: np.ndarray, cfg: Config) -> np.ndarray:
    """Canny on a half-scale image, scaled back up.

    Comparing it with the full-scale edge map tells the regressor how big
    the structures are: many fine edges but few coarse ones means small,
    distant heads; the ratio is the scale cue a single edge density lacks.
    """
    small = cv2.pyrDown(gray_b)
    e = cv2.Canny(small, cfg.canny_lo, cfg.canny_hi)
    e = cv2.resize(e, (gray_b.shape[1], gray_b.shape[0]),
                   interpolation=cv2.INTER_NEAREST)
    return (e > 0).astype(np.float32)


def corner_map(gray_b: np.ndarray, threshold: int = 20) -> np.ndarray:
    """FAST corner responses - heads and shoulders are corner-rich."""
    det = cv2.FastFeatureDetector_create(threshold=threshold, nonmaxSuppression=True)
    kps = det.detect(gray_b, None)
    m = np.zeros(gray_b.shape[:2], np.float32)
    if not kps:
        return m
    h, w = m.shape
    pts = np.asarray([kp.pt for kp in kps], np.float32)
    xs = np.clip(pts[:, 0].astype(np.int32), 0, w - 1)
    ys = np.clip(pts[:, 1].astype(np.int32), 0, h - 1)
    np.add.at(m, (ys, xs), 1.0)
    return m


def blob_maps(fg: np.ndarray, min_area: int = 12):
    """Connected components of the foreground: count map and area map.

    Each component contributes 1 at its centroid and its area at the same
    pixel, so a region's blob count and mean blob area come straight out of
    two integral images.  This is the contour/morphology cue of the plan.
    """
    h, w = fg.shape[:2]
    cnt = np.zeros((h, w), np.float32)
    area = np.zeros((h, w), np.float32)
    if fg.max() <= 0:
        return cnt, area
    n, _, stats, cent = cv2.connectedComponentsWithStats(
        (fg > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return cnt, area
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
    keep = areas >= min_area
    if not keep.any():
        return cnt, area
    c = cent[1:][keep]
    areas = areas[keep]
    xs = np.clip(c[:, 0].astype(np.int32), 0, w - 1)
    ys = np.clip(c[:, 1].astype(np.int32), 0, h - 1)
    np.add.at(cnt, (ys, xs), 1.0)
    np.add.at(area, (ys, xs), areas)
    return cnt, area


_WMAP_CACHE: dict = {}


def _cached_weight_map(h: int, w: int, cfg: Config) -> np.ndarray:
    key = (h, w, cfg.use_perspective, cfg.perspective_far_gain, cfg.horizon_frac)
    m = _WMAP_CACHE.get(key)
    if m is None:
        m = (persp.linear_weight_map(h, w, cfg.perspective_far_gain, cfg.horizon_frac)
             if cfg.use_perspective else persp.uniform_weight_map(h, w))
        if len(_WMAP_CACHE) > 16:
            _WMAP_CACHE.clear()
        _WMAP_CACHE[key] = m
    return m


def _downscale(a: np.ndarray, k: int) -> np.ndarray:
    """Area-average a map by k (mean preserving, so sums scale by 1/k^2)."""
    if k <= 1:
        return a
    h, w = a.shape[:2]
    return cv2.resize(a, (max(1, w // k), max(1, h // k)),
                      interpolation=cv2.INTER_AREA)


def _integral(a: np.ndarray, k: int = 1) -> np.ndarray:
    # float32 is enough: every map fed to it is binary, normalised to [0,1],
    # or a small weight, so a full-frame sum stays well inside float32.
    # Integrals are built at 1/k scale: every region is at least `min_region_px`
    # wide, so the sub-pixel boundary error is negligible and the integral
    # images cost k^2 times less to build.
    return cv2.integral(np.ascontiguousarray(_downscale(a, k), dtype=np.float32),
                        sdepth=cv2.CV_32F)


def _scaled_box(fc: "FrameCues", box: Tuple[int, int, int, int]):
    """Map a frame-coordinate box into the integral images' coordinates."""
    k = fc.isc
    if k <= 1:
        return box
    H, W = fc.I_edge.shape[0] - 1, fc.I_edge.shape[1] - 1
    x0, y0, x1, y1 = box
    sx0, sy0 = min(x0 // k, W - 1), min(y0 // k, H - 1)
    sx1, sy1 = min(max(sx0 + 1, x1 // k), W), min(max(sy0 + 1, y1 // k), H)
    return int(sx0), int(sy0), int(sx1), int(sy1)


def _box_sum(I: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
    return float(I[y1, x1] - I[y0, x1] - I[y1, x0] + I[y0, x0])


def build_frame_cues(bgr: np.ndarray, cfg: Config,
                     fg_mask: Optional[np.ndarray] = None,
                     wmap: Optional[np.ndarray] = None) -> FrameCues:
    bgr, gray_b = preprocess(bgr, cfg)
    h, w = gray_b.shape[:2]

    edges, grad = edge_map(gray_b, cfg)
    lap = (np.abs(cv2.Laplacian(gray_b, cv2.CV_32F, ksize=3)) / 255.0).astype(np.float32)

    if not cfg.use_foreground:
        fg = np.zeros((h, w), np.float32)
    elif fg_mask is not None:
        fg = fg_mask if fg_mask.shape[:2] == (h, w) else cv2.resize(
            fg_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        fg = (fg > 0).astype(np.float32)
    else:
        fg = foreground_mask_image(gray_b)

    if wmap is None:
        wmap = _cached_weight_map(h, w, cfg)
    elif wmap.shape[:2] != (h, w):
        wmap = cv2.resize(wmap, (w, h), interpolation=cv2.INTER_LINEAR)
    wmap = wmap.astype(np.float32)

    faces = detect_faces(bgr, cfg) if cfg.use_face else np.zeros((0, 2), np.float32)
    face_img = np.zeros((h, w), np.float32)
    for (cx, cy) in faces:
        xi, yi = int(np.clip(cx, 0, w - 1)), int(np.clip(cy, 0, h - 1))
        face_img[yi, xi] += 1.0

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float32) / 255.0
    b32, g32, r32 = (bgr[:, :, i].astype(np.float32) for i in range(3))
    # excess-green index, the standard vegetation cue, in [-1, 1]
    green = (2.0 * g32 - r32 - b32) / 510.0

    edges_c = coarse_edge_map(gray_b, cfg)
    corners = corner_map(gray_b) if cfg.use_texture else np.zeros((h, w), np.float32)
    blob_cnt, blob_area = (blob_maps(fg) if cfg.use_foreground
                           else (np.zeros((h, w), np.float32),) * 2)

    gray_f = gray_b.astype(np.float32) / 255.0
    k = max(1, int(getattr(cfg, "integral_downscale", 1)))
    return FrameCues(
        bgr=bgr, gray=gray_b, edges=edges, grad=grad, fg=fg, lap=lap,
        wmap=wmap, faces=faces,
        I_edge=_integral(edges, k),
        I_edge_w=_integral(edges * wmap, k),
        I_grad=_integral(grad, k),
        I_grad2=_integral(grad * grad, k),
        I_fg=_integral(fg, k),
        I_fg_w=_integral(fg * wmap, k),
        I_lap=_integral(lap, k),
        I_int=_integral(gray_f, k),
        I_int2=_integral(gray_f * gray_f, k),
        I_w=_integral(wmap, k),
        I_face=_integral(face_img, k),
        I_edge_c=_integral(edges_c, k),
        I_corner=_integral(corners, k),
        I_blob=_integral(blob_cnt, k),
        I_blob_area=_integral(blob_area, k),
        I_sat=_integral(sat, k),
        I_green=_integral(green, k),
        I_green2=_integral(green * green, k),
        isc=k,
        context=np.array([
            float(edges.mean()),
            float(fg.mean()),
            float(blob_cnt.sum()),
            float(blob_area.sum() / max(1.0, blob_cnt.sum())),
            float(corners.mean() * 100.0),
        ], dtype=np.float32),
    )


# ----------------------------------------------------------------------
# fractal dimension (box counting) - recursive geometry, Programs 3 and 7
# ----------------------------------------------------------------------
def box_counting_dimension(binary: np.ndarray) -> float:
    """Minkowski-Bouligand dimension of a binary edge patch, in [0, 2]."""
    if binary.size == 0 or binary.max() <= 0:
        return 0.0
    n = min(binary.shape)
    if n < 8:
        return 0.0
    p = int(2 ** np.floor(np.log2(n)))
    img = binary[:p, :p] > 0
    if p > 64:                      # box counting is scale-free: 64x64 is plenty
        img = cv2.resize(img.astype(np.float32), (64, 64),
                         interpolation=cv2.INTER_AREA) > 0
        p = 64
    sizes, counts = [], []
    s = p
    while s >= 2:
        k = p // s
        blocks = img.reshape(k, s, k, s).any(axis=(1, 3))
        c = int(blocks.sum())
        if c > 0:
            sizes.append(s)
            counts.append(c)
        s //= 2
    if len(sizes) < 3:
        return 0.0
    x = np.log(1.0 / np.asarray(sizes, dtype=np.float64))
    y = np.log(np.asarray(counts, dtype=np.float64))
    slope = float(np.polyfit(x, y, 1)[0])
    return float(np.clip(slope, 0.0, 2.0))


# ----------------------------------------------------------------------
# per-region feature vector
# ----------------------------------------------------------------------
def region_features(fc: FrameCues, box: Tuple[int, int, int, int],
                    depth: int, cfg: Config) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = fc.shape
    # integral images live at 1/isc scale: densities are computed there and
    # absolute sums (ground area, head and blob counts) are scaled back up
    k = fc.isc
    sx0, sy0, sx1, sy1 = _scaled_box(fc, box)
    area = float(max(1, (sx1 - sx0) * (sy1 - sy0)))   # in integral pixels
    k2 = float(k * k)

    e = _box_sum(fc.I_edge, sx0, sy0, sx1, sy1)
    ew = _box_sum(fc.I_edge_w, sx0, sy0, sx1, sy1)
    g1 = _box_sum(fc.I_grad, sx0, sy0, sx1, sy1)
    g2 = _box_sum(fc.I_grad2, sx0, sy0, sx1, sy1)
    f1 = _box_sum(fc.I_fg, sx0, sy0, sx1, sy1)
    fw = _box_sum(fc.I_fg_w, sx0, sy0, sx1, sy1)
    lp = _box_sum(fc.I_lap, sx0, sy0, sx1, sy1)
    i1 = _box_sum(fc.I_int, sx0, sy0, sx1, sy1)
    i2 = _box_sum(fc.I_int2, sx0, sy0, sx1, sy1)
    wsum = _box_sum(fc.I_w, sx0, sy0, sx1, sy1) * k2      # full-res ground area
    fa = _box_sum(fc.I_face, sx0, sy0, sx1, sy1) * k2     # head count

    gm = g1 / area
    gv = max(0.0, g2 / area - gm * gm)
    im = i1 / area
    iv = max(0.0, i2 / area - im * im)

    fd = box_counting_dimension(fc.edges[y0:y1, x0:x1]) if cfg.use_fractal else 0.0

    v = np.zeros(N_FEATURES, dtype=np.float32)
    area_px = area * k2                    # region area in frame pixels
    v[0] = wsum / 1e4                      # perspective-corrected ground area
    v[1] = area_px / float(h * w)
    v[2] = np.log1p(area_px)
    v[3] = e / area
    v[4] = ew / area
    v[5] = gm
    v[6] = np.sqrt(gv)
    v[7] = f1 / area
    v[8] = fw / area
    v[9] = lp / area
    v[10] = im
    v[11] = np.sqrt(iv)
    v[12] = fd
    v[13] = fa
    v[14] = fa / (area_px / 1e4)
    v[15] = wsum / area_px
    v[16] = (x0 + x1) * 0.5 / w
    v[17] = (y0 + y1) * 0.5 / h
    v[18] = float(depth)

    ec = _box_sum(fc.I_edge_c, sx0, sy0, sx1, sy1) / area
    cn = _box_sum(fc.I_corner, sx0, sy0, sx1, sy1) * k2
    bc = _box_sum(fc.I_blob, sx0, sy0, sx1, sy1) * k2
    ba = _box_sum(fc.I_blob_area, sx0, sy0, sx1, sy1) * k2
    v[19] = ec
    v[20] = (e / area) / max(ec, 1e-4)
    v[21] = cn / area_px * 100.0
    v[22] = bc
    v[23] = ba / max(bc, 1.0)
    v[24] = ba / area_px
    if fc.context is not None:
        v[25:30] = fc.context

    sa = _box_sum(fc.I_sat, sx0, sy0, sx1, sy1) / area
    gr = _box_sum(fc.I_green, sx0, sy0, sx1, sy1) / area
    gr2 = _box_sum(fc.I_green2, sx0, sy0, sx1, sy1) / area
    v[30] = sa
    v[31] = gr
    v[32] = np.sqrt(max(0.0, gr2 - gr * gr))
    return v


def mask_features(X: np.ndarray, cfg: Config) -> np.ndarray:
    """Zero the columns of cues switched off in `cfg` (used by ablations)."""
    X = np.array(X, dtype=np.float32, copy=True)
    off: List[str] = []
    if not cfg.use_foreground:
        off += CUE_GROUPS["foreground"]
    if not cfg.use_fractal:
        off += CUE_GROUPS["fractal"]
    if not cfg.use_texture:
        off += CUE_GROUPS["texture"]
    if not cfg.use_face:
        off += CUE_GROUPS["face"]
    if not getattr(cfg, "use_colour", True):
        off += CUE_GROUPS["colour"]
    if not cfg.use_perspective:
        off += ["persp_mean", "edge_density_w", "fg_density_w"]
    for name in set(off):
        X[:, FEATURE_NAMES.index(name)] = 0.0
    return X
