"""Render six aligned output views for every held-out image used by the website.

Uses the saved per-image CSV for labels and reruns the shipped models for the
visual output. This does not recompute or overwrite the evaluation metrics.

    python scripts/build_website_comparisons.py
"""
from __future__ import annotations

import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from crowdq import datasets as D
from crowdq import visualize as V
from crowdq.config import Config
from crowdq.detector_baseline import DetectorBaseline
from crowdq.model import DensityRegressor, config_for
from crowdq.pipeline import CrowdDensityEstimator


def estimator(path: str) -> CrowdDensityEstimator:
    return CrowdDensityEstimator(config_for(path, Config(work_width=640)),
                                 model=DensityRegressor.load(path))


def tile(image: np.ndarray, label: str, detail: str, width: int = 320) -> np.ndarray:
    image = cv2.resize(image, (width, round(image.shape[0] * width / image.shape[1])),
                       interpolation=cv2.INTER_AREA)
    return V.banner(image, [label, detail], scale=0.48)


def main() -> int:
    out_dir = "outputs/showcase/all_images"
    os.makedirs(out_dir, exist_ok=True)
    with open("outputs/showcase/per_image.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    samples = {s.name: s for s in D.load_mixed_pool("data/real", "val")}
    tuned = estimator("models/fusion_tuned.joblib")
    all_cues = estimator("models/fusion_rf.joblib")
    detectors = {
        "yolo": DetectorBaseline(mode="onnx", onnx_path="models/external/yolov8n.onnx", conf=0.25),
        "hog": DetectorBaseline(mode="hog"),
        "haar": DetectorBaseline(mode="haar"),
    }
    for i, row in enumerate(rows, 1):
        name = os.path.basename(row["image"])
        sample = samples[name].scaled(640)
        image = sample.image
        truth = image.copy()
        for x, y in sample.points:
            cv2.circle(truth, (round(float(x)), round(float(y))), 3, (0, 0, 255), -1)
        tiles = [tile(truth, "GROUND TRUTH - head dots", f"{row['true']} annotated people")]
        for key, label, model in (("ours_tuned", "CROWDQ - tuned", tuned),
                                  ("ours_all_cues", "CROWDQ - all cues", all_cues)):
            result = model.estimate(image)
            if abs(result.total - float(row[key])) > 0.06:
                raise ValueError(f"{name}: {key} visual count differs from CSV")
            view = V.legend(V.draw_regions(V.heatmap_overlay(image, result.density_map,
                                                               alpha=0.45), result.regions))
            tiles.append(tile(view, label, f"count {float(row[key]):.1f}"))
        for key, label in (("yolo", "YOLOv8n"), ("hog", "HOG + SVM"),
                           ("haar", "HAAR FACES")):
            detector = detectors[key]
            boxes, _ = detector.detect(image)
            if len(boxes) != int(row[key]):
                raise ValueError(f"{name}: {key} boxes differ from CSV")
            tiles.append(tile(detector.draw(image, boxes), label,
                              f"count {row[key]}"))
        height = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 0,
                                    cv2.BORDER_CONSTANT, value=(255, 255, 255))
                 for t in tiles]
        output = os.path.join(out_dir, os.path.splitext(name)[0] + ".jpg")
        if not cv2.imwrite(output, np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 82]):
            raise OSError(output)
        if i % 25 == 0:
            print(f"Rendered {i}/{len(rows)} images", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
