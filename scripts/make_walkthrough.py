"""Step-by-step pictures of how each method turns one image into a count.

Writes, for one held-out test image (default: Mall__seq_000895.jpg, 36 people):

  outputs/walkthrough/ours_steps.jpg       12 stages of our density pipeline,
                                           from the input to the heatmap
  outputs/walkthrough/detector_steps.jpg   how YOLOv8n, HOG + SVM and Haar
                                           arrive at their boxes

    python scripts/make_walkthrough.py
    python scripts/make_walkthrough.py --image FDST__82__041.jpg
"""
from __future__ import annotations

import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq import cues as C
from crowdq import datasets as D
from crowdq import visualize as V
from crowdq.config import Config
from crowdq.detector_baseline import DetectorBaseline, letterbox
from crowdq.model import DensityRegressor, config_for
from crowdq.pipeline import CrowdDensityEstimator

TW = 480          # tile width in the output grids


def gray3(a):
    a = np.clip(a, 0, 1) if a.dtype != np.uint8 else a
    u8 = a if a.dtype == np.uint8 else (a * 255).astype(np.uint8)
    return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)


def stretch(a):
    """Contrast-stretch a float map for display (99th percentile = white)."""
    v = float(np.percentile(a, 99)) or 1.0
    return np.clip(a / v, 0, 1)


def tile(img, lines):
    img = cv2.resize(img, (TW, round(img.shape[0] * TW / img.shape[1])),
                     interpolation=cv2.INTER_AREA)
    return V.banner(img, lines, scale=0.5)


def fit_height(img, h):
    """Scale a tile to height h and pad it with white to the standard width."""
    w = round(img.shape[1] * h / img.shape[0])
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    left = (TW - w) // 2
    return cv2.copyMakeBorder(img, 0, 0, left, TW - w - left, cv2.BORDER_CONSTANT,
                              value=(255, 255, 255))


def text_tile(lines, h):
    img = np.full((h, TW, 3), 245, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (16, 34 + i * 27), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (40, 40, 40), 1,
                    cv2.LINE_AA)
    return img


def grid(tiles, cols):
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0] + 4, 0, 4, cv2.BORDER_CONSTANT,
                                value=(255, 255, 255)) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def yolo_raw(det: DetectorBaseline, bgr):
    """YOLO candidates above the confidence threshold, before NMS."""
    s = det.input_size
    canvas, r, dx, dy = letterbox(bgr, s)
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (s, s), swapRB=True, crop=False)
    det.net.setInput(blob)
    out = np.squeeze(det.net.forward())
    shape = out.shape
    if out.ndim == 2 and out.shape[0] < out.shape[1]:
        out = out.T
    keep = out[:, 4] >= det.conf
    o = out[keep]
    boxes = [(int((cx - bw / 2 - dx) / r), int((cy - bh / 2 - dy) / r), int(bw / r), int(bh / r))
             for cx, cy, bw, bh in o[:, :4]]
    return canvas, boxes, shape, len(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="Mall__seq_000895.jpg")
    ap.add_argument("--real", default="data/real")
    ap.add_argument("--model", default="models/fusion_tuned.joblib")
    ap.add_argument("--yolo", default="models/external/yolov8n.onnx")
    ap.add_argument("--out", default="outputs/walkthrough")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    s = next(t for t in D.load_mixed_pool(args.real, "val") if t.name == args.image)
    s2 = s.scaled(640)
    true = len(s2.points)
    cfg = config_for(args.model, Config(work_width=640))
    est = CrowdDensityEstimator(cfg, model=DensityRegressor.load(args.model))
    res = est.estimate(s2.image)
    fc = res.cues

    # ------------------------------------------------------------ our method
    bgr, gray_b = C.preprocess(s2.image, cfg)
    coarse = C.coarse_edge_map(gray_b, cfg)
    corners = C.corner_map(gray_b)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    b, g, r = (bgr[:, :, i].astype(np.float32) for i in range(3))
    green = (2 * g - r - b) / 510.0
    fg = C.foreground_mask_image(gray_b)

    corner_img = bgr.copy()
    ys, xs = np.nonzero(corners)
    for x, y in zip(xs, ys):
        cv2.circle(corner_img, (int(x), int(y)), 2, (0, 255, 255), -1)

    regions_only = bgr.copy()
    for reg in res.regions:
        x0, y0, x1, y1 = reg.box
        cv2.rectangle(regions_only, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 1)

    counts_img = (bgr * 0.55).astype(np.uint8)
    for reg in res.regions:
        x0, y0, x1, y1 = reg.box
        cv2.rectangle(counts_img, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), 1)
        if (x1 - x0) >= 34 and (y1 - y0) >= 18:
            cv2.putText(counts_img, f"{reg.count:.1f}", (x0 + 3, y0 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    truth = bgr.copy()
    for (px, py) in s2.points:
        cv2.circle(truth, (int(px), int(py)), 3, (0, 0, 255), -1)

    lv = res.level_counts()
    steps = [
        tile(bgr, ["1. input, resized to 640 px wide", f"{s.image.shape[1]}x{s.image.shape[0]} -> "
                   f"{bgr.shape[1]}x{bgr.shape[0]}"]),
        tile(gray3(gray_b), ["2. greyscale + 5x5 Gaussian blur", "one brightness value per pixel"]),
        tile(gray3(fc.edges), ["3. Canny edges (60/150)", f"{fc.edges.mean() * 100:.1f}% of pixels are edges"]),
        tile(gray3(coarse), ["4. Canny on half-size image", "only bigger structures survive"]),
        tile(gray3(stretch(fc.grad)), ["5. Sobel gradient strength", "how sharp brightness changes"]),
        tile(gray3(stretch(fc.lap)), ["6. Laplacian (fine detail)", "busy texture lights up"]),
        tile(corner_img, ["7. FAST corners", f"{int(corners.sum())} corners (heads, bags, shoulders)"]),
        tile(cv2.applyColorMap((np.clip((green + 0.12) / 0.24, 0, 1) * 255).astype(np.uint8),
                               cv2.COLORMAP_SUMMER),
             ["8. colour: excess green (2G-R-B)/510", f"+ HSV saturation (mean {hsv[:, :, 1].mean() / 255:.2f})"]),
        tile(gray3(fg), ["9. foreground: median bg, absdiff,", "Otsu, open/close (all-cues model only)"]),
        tile(regions_only, ["10. adaptive quadtree", f"{len(res.regions)} regions, small where it is busy"]),
        tile(counts_img, ["11. 33 numbers per region -> forest", "-> predicted people per region"]),
        tile(V.legend(V.heatmap_overlay(bgr, res.density_map, 0.45)),
             ["12. sum + heatmap + zones", f"total = {res.total:.1f}   (truth {true})",
              f"LOW/MEDIUM/HIGH regions = {lv['LOW']}/{lv['MEDIUM']}/{lv['HIGH']}"]),
    ]
    cv2.imwrite(os.path.join(args.out, "ours_steps.jpg"), grid(steps, 4), [cv2.IMWRITE_JPEG_QUALITY, 88])

    # ------------------------------------------------------------ detectors
    yolo = DetectorBaseline(mode="onnx", onnx_path=args.yolo, conf=0.25)
    hog = DetectorBaseline(mode="hog")
    haar = DetectorBaseline(mode="haar")
    canvas, raw, shape, n_cand = yolo_raw(yolo, s2.image)
    final, _ = yolo.detect(s2.image)
    hog_boxes, _ = hog.detect(s2.image)
    haar_boxes, _ = haar.detect(s2.image)
    print(f"YOLO raw output {shape}: {n_cand} candidate boxes, {len(raw)} with person score >= 0.25, "
          f"{len(final)} after NMS")

    th = tile(truth, ["x"]).shape[0]
    det_tiles = [
        tile(truth, ["ground truth", f"{true} head dots = {true} people"]),
        fit_height(tile(canvas, ["YOLO a. letterbox 640x640", "scale + grey padding"]), th),
        tile(yolo.draw(s2.image, raw, (0, 140, 255)),
             ["YOLO b. network proposes 8400 boxes", f"{len(raw)} have person score >= 0.25"]),
        tile(yolo.draw(s2.image, final),
             ["YOLO c. NMS removes duplicates", f"count = {len(final)}   error = {len(final) - true:+d}"]),
        tile(hog.draw(s2.image, hog_boxes),
             ["HOG + SVM: sliding window, full bodies", f"count = {len(hog_boxes)}   error = {len(hog_boxes) - true:+d}"]),
        tile(haar.draw(s2.image, haar_boxes),
             ["Haar: sliding window, frontal faces", f"count = {len(haar_boxes)}   error = {len(haar_boxes) - true:+d}"]),
        tile(V.legend(V.heatmap_overlay(bgr, res.density_map, 0.45)),
             ["ours: density (no boxes)", f"count = {res.total:.1f}   error = {res.total - true:+.1f}"]),
        text_tile([f"YOLO output: {shape[0]} x {shape[1]}",
                   f"= {n_cand} candidate boxes, each with",
                   "4 box numbers (cx, cy, w, h) + 80 class",
                   "scores. Keep 'person' score >= 0.25:",
                   f"{len(raw)} boxes. NMS drops boxes that",
                   "overlap a better one by > 45%:",
                   f"{len(final)} boxes = YOLO's count.",
                   "",
                   "HOG / Haar: slide a window over the",
                   "image at many scales, classify each",
                   "window, merge neighbours, count."], th),
    ]
    cv2.imwrite(os.path.join(args.out, "detector_steps.jpg"), grid(det_tiles, 4), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(f"{args.image}: truth {true}, ours {res.total:.1f}, YOLO {len(final)}, HOG {len(hog_boxes)}, "
          f"Haar {len(haar_boxes)}  -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
