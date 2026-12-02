"""Data: a synthetic crowd generator with exact ground truth, plus loaders
for the public datasets named in the plan (ShanghaiTech / Mall / UCSD) and
for a plain folder + labels.json.

Ground truth is always a list of head points, so a region label is just
"how many annotated heads fall inside this box" - which is what makes
per-region supervision possible.
"""
from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


@dataclass
class Sample:
    image: np.ndarray            # BGR
    points: np.ndarray           # Nx2 head points in image coordinates
    name: str = ""

    @property
    def count(self) -> int:
        return int(len(self.points))

    def scaled(self, width: int) -> "Sample":
        if not width or self.image.shape[1] == width:
            return self
        s = width / self.image.shape[1]
        img = cv2.resize(self.image, (width, max(1, int(round(self.image.shape[0] * s)))),
                         interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        return Sample(img, self.points * s if len(self.points) else self.points, self.name)


def count_in_box(points: np.ndarray, box: Box) -> int:
    if points is None or len(points) == 0:
        return 0
    x0, y0, x1, y1 = box
    px, py = points[:, 0], points[:, 1]
    return int(np.sum((px >= x0) & (px < x1) & (py >= y0) & (py < y1)))


# ----------------------------------------------------------------------
# synthetic scenes - exact ground truth, reproducible, no download needed
# ----------------------------------------------------------------------
def _background(h: int, w: int, rng: np.random.Generator):
    horizon = int(h * rng.uniform(0.15, 0.35))
    img = np.zeros((h, w, 3), np.uint8)
    sky = rng.integers(120, 220, 3)
    ground = rng.integers(60, 150, 3)
    for y in range(h):
        if y < horizon:
            img[y, :] = sky * (0.85 + 0.3 * y / max(1, horizon))
        else:
            t = (y - horizon) / max(1, h - horizon)
            img[y, :] = ground * (0.75 + 0.5 * t)
    # a few buildings / structures above the horizon
    for _ in range(rng.integers(2, 7)):
        bw = int(rng.integers(w // 14, w // 5))
        x = int(rng.integers(0, max(1, w - bw)))
        bh = int(rng.integers(h // 12, h // 3))
        col = tuple(int(c) for c in rng.integers(60, 180, 3))
        cv2.rectangle(img, (x, max(0, horizon - bh)), (x + bw, horizon), col, -1)
    # ground texture: tiles / markings
    for y in range(horizon, h, max(6, (h - horizon) // 18)):
        cv2.line(img, (0, y), (w, y), (int(ground[0]) + 25,) * 3, 1)
    noise = rng.normal(0, 7, (h, w, 3))
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return cv2.GaussianBlur(img, (3, 3), 0), horizon


def _draw_person(img: np.ndarray, x: float, y: float, scale: float,
                 rng: np.random.Generator) -> None:
    """A head + torso blob; `y` is the head centre, `scale` the head radius."""
    r = max(1.5, scale)
    skin = tuple(int(c) for c in rng.integers(90, 230, 3))
    shirt = tuple(int(c) for c in rng.integers(20, 235, 3))
    body_h = r * rng.uniform(3.2, 4.4)
    body_w = r * rng.uniform(1.3, 2.0)
    cv2.ellipse(img, (int(x), int(y + body_h * 0.55)),
                (int(body_w), int(body_h * 0.6)), 0, 0, 360, shirt, -1)
    cv2.circle(img, (int(x), int(y)), int(r), skin, -1)
    cv2.circle(img, (int(x), int(y)), int(r), tuple(int(c * 0.6) for c in skin), 1)


def synth_sample(rng: np.random.Generator, w: int = 640, h: int = 420,
                 count: Optional[int] = None, max_count: int = 160) -> Sample:
    img, horizon = _background(h, w, rng)
    n = int(rng.integers(0, max_count + 1)) if count is None else int(count)

    # people stand on the ground plane: size shrinks with distance (small y)
    near_r = rng.uniform(7.0, 13.0)
    far_r = near_r * rng.uniform(0.18, 0.35)

    # crowds clump: sample a few cluster centres and draw around them
    k = max(1, int(rng.integers(1, 5)))
    cxs = rng.uniform(0, w, k)
    cys = rng.uniform(horizon + 5, h - 10, k)
    sds = rng.uniform(w * 0.06, w * 0.35, k)

    pts = []
    tries = 0
    while len(pts) < n and tries < n * 12:
        tries += 1
        if rng.random() < 0.75:
            i = int(rng.integers(0, k))
            x = float(rng.normal(cxs[i], sds[i]))
            y = float(rng.normal(cys[i], sds[i] * 0.45))
        else:
            x = float(rng.uniform(0, w))
            y = float(rng.uniform(horizon + 2, h - 4))
        if not (0 <= x < w and horizon <= y < h):
            continue
        t = (y - horizon) / max(1.0, h - horizon)       # 0 far, 1 near
        pts.append((x, y, far_r + (near_r - far_r) * t))

    pts.sort(key=lambda p: p[1])                        # painter: far first
    for (x, y, r) in pts:
        _draw_person(img, x, y, r, rng)

    if rng.random() < 0.6:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.1))
    img = np.clip(img.astype(np.float32) * rng.uniform(0.75, 1.2)
                  + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)

    points = np.asarray([(p[0], p[1]) for p in pts], np.float32) if pts else \
        np.zeros((0, 2), np.float32)
    return Sample(img, points, name=f"synth_{n:03d}")


def synth_dataset(n: int, seed: int = 0, w: int = 640, h: int = 420,
                  max_count: int = 160) -> List[Sample]:
    rng = np.random.default_rng(seed)
    return [synth_sample(rng, w, h, max_count=max_count) for _ in range(n)]


# ----------------------------------------------------------------------
# public datasets (used if you have them locally)
# ----------------------------------------------------------------------
def load_shanghaitech(root: str, part: str = "B", split: str = "train") -> List[Sample]:
    """root/part_B_final/{train,test}_data/{images,ground_truth}."""
    base = os.path.join(root, f"part_{part}_final", f"{split}_data")
    if not os.path.isdir(base):
        base = os.path.join(root, f"part_{part}", f"{split}_data")
    imgs = sorted(glob.glob(os.path.join(base, "images", "*.jpg")))
    out: List[Sample] = []
    try:
        from scipy.io import loadmat
    except ImportError:
        raise RuntimeError("scipy is required to read ShanghaiTech .mat annotations")
    for p in imgs:
        stem = os.path.splitext(os.path.basename(p))[0]
        mat = os.path.join(base, "ground_truth", f"GT_{stem}.mat")
        if not os.path.exists(mat):
            continue
        pts = loadmat(mat)["image_info"][0, 0][0, 0][0].astype(np.float32)
        img = cv2.imread(p)
        if img is not None:
            out.append(Sample(img, pts, name=stem))
    return out


def load_mall(root: str) -> List[Sample]:
    """Mall dataset: frames/seq_XXXXXX.jpg + mall_gt.mat."""
    from scipy.io import loadmat
    gt = loadmat(os.path.join(root, "mall_gt.mat"))
    frames = gt["frame"][0]
    out: List[Sample] = []
    for i, p in enumerate(sorted(glob.glob(os.path.join(root, "frames", "*.jpg")))):
        img = cv2.imread(p)
        if img is None:
            continue
        pts = np.asarray(frames[i][0][0][0], np.float32)
        out.append(Sample(img, pts, name=os.path.basename(p)))
    return out


def load_folder(folder: str, labels: Optional[str] = None) -> List[Sample]:
    """A folder of images, with an optional labels.json.

    labels.json maps a file name to either an integer count or a list of
    [x, y] head points:  {"a.jpg": 42, "b.jpg": [[10,20], [30,40]]}
    A count-only entry gives a frame-level label (no per-region supervision).
    """
    lab = {}
    if labels and os.path.exists(labels):
        with open(labels, encoding="utf-8") as fh:
            lab = json.load(fh)
    out: List[Sample] = []
    exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    files: List[str] = []
    for e in exts:
        files += glob.glob(os.path.join(folder, e))
    for p in sorted(files):
        img = cv2.imread(p)
        if img is None:
            continue
        name = os.path.basename(p)
        v = lab.get(name)
        if isinstance(v, list):
            pts = np.asarray(v, np.float32).reshape(-1, 2)
        else:
            pts = np.zeros((0, 2), np.float32)
        s = Sample(img, pts, name=name)
        if isinstance(v, (int, float)):
            s.known_count = float(v)          # type: ignore[attr-defined]
        out.append(s)
    return out


# ----------------------------------------------------------------------
# the real mixed pool fetched by scripts/fetch_dataset.py
# ----------------------------------------------------------------------
def load_mixed_pool(root: str = "data/real", split: Optional[str] = None,
                    sources: Optional[List[str]] = None,
                    limit: Optional[int] = None) -> List[Sample]:
    """Real annotated images: ShanghaiTech B / Mall / FDST / Beijing-BRT.

    `index.json` carries the per-image count and source; the .npy files hold
    (x, y, head_size) head annotations, which become per-region labels.
    """
    with open(os.path.join(root, "index.json"), encoding="utf-8") as fh:
        meta = json.load(fh)
    out: List[Sample] = []
    for it in meta["items"]:
        if split and it["split"] != split:
            continue
        if sources and it["source"] not in sources:
            continue
        img = cv2.imread(os.path.join(root, "images", it["image"]))
        if img is None:
            continue
        pts = np.load(os.path.join(root, "points", it["points"]),
                      allow_pickle=False)
        pts = np.asarray(pts, np.float32).reshape(-1, pts.shape[-1])[:, :2]
        s = Sample(img, pts, name=it["image"])
        s.source = it["source"]           # type: ignore[attr-defined]
        out.append(s)
        if limit and len(out) >= limit:
            break
    return out


# ----------------------------------------------------------------------
# synthetic video (exercises the MOG2 path and gives a demo clip with GT)
# ----------------------------------------------------------------------
def synth_video(n_frames: int = 150, w: int = 640, h: int = 420, seed: int = 5,
                n_people: int = 70, churn: float = 0.015,
                swell: float = 0.0):
    """Yield (frame, points) for a walking crowd over a fixed background.

    `swell` > 0 makes the crowd build up and drain again over the clip
    (population goes from `n_people` up to `n_people * (1 + swell)` and back),
    which is what a platform looks like when a train arrives - a far better
    demo than a constant crowd.
    """
    rng = np.random.default_rng(seed)
    bg, horizon = _background(h, w, rng)

    def spawn():
        y = float(rng.uniform(horizon + 5, h - 8))
        return dict(x=float(rng.uniform(0, w)), y=y,
                    vx=float(rng.normal(0, 1.4)), vy=float(rng.normal(0, 0.5)),
                    seed=int(rng.integers(0, 1 << 30)))

    people = [spawn() for _ in range(n_people)]
    for fi in range(n_frames):
        if swell > 0:
            phase = 0.5 - 0.5 * np.cos(2 * np.pi * fi / max(1, n_frames))
            target = int(round(n_people * (1.0 + swell * phase)))
            while len(people) < target:
                people.append(spawn())
            while len(people) > target and people:
                people.pop(int(rng.integers(0, len(people))))
        frame = bg.copy()
        pts = []
        for p in people:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            if not (0 <= p["x"] < w):
                p["x"] = float(np.clip(p["x"], 0, w - 1))
                p["vx"] *= -1
            if not (horizon <= p["y"] < h):
                p["y"] = float(np.clip(p["y"], horizon, h - 1))
                p["vy"] *= -1
            t = (p["y"] - horizon) / max(1.0, h - horizon)
            r = 3.0 + 9.0 * t
            _draw_person(frame, p["x"], p["y"], r, np.random.default_rng(p["seed"]))
            pts.append((p["x"], p["y"]))
        frame = np.clip(frame.astype(np.float32) + rng.normal(0, 3, frame.shape),
                        0, 255).astype(np.uint8)
        yield frame, np.asarray(pts, np.float32)
        for i in range(len(people)):                 # people enter and leave
            if rng.random() < churn:
                people[i] = spawn()
