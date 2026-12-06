"""Side-by-side outputs of every method on labelled test images, plus a per-image table.

For each of the 150 held-out images (the ones with head-point ground truth) it
runs our density model (tuned and all-cues), YOLOv8n, HOG + SVM and the Haar
face cascade at 640 px, and writes

  outputs/showcase/per_image.csv     one row per image: path, truth, every
                                     method's count and our / YOLO error
  outputs/showcase/metrics.md        MAE, MSE, RMSE, NAE, bias, correlation
                                     recomputed from that CSV
  outputs/showcase/showcase_*.jpg    one panel per crowd-size band:
                                     ground truth | ours | YOLOv8n | HOG | Haar
  outputs/showcase/gallery/          the same panel for 3 images per dataset
                                     (25th / 50th / 75th percentile of true count)
  outputs/showcase/online/           input | ours | YOLOv8n | HOG | Haar on the
                                     online photos used in the figures (no truth)

Panel images are not hand-picked: in each band (1-15, 15-30, 30-60, 60+
people) the image with the median true count is used.

    python scripts/make_showcase.py
"""
from __future__ import annotations

import argparse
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

BANDS = [(1, 15, "1-15"), (15, 30, "15-30"), (30, 60, "30-60"), (60, 10 ** 9, "60+")]
NL = chr(10)
SAME_IMAGES = ["FDST__17__039.jpg"]          # the image in the "counted once" figure
ONLINE_IMAGES = [                             # the photos in the README / report figures
    "Kumagaya_Station_platform_2017_07_05.jpg",
    "Pedestrians_crossing_the_a_busy_street.jpg",
    "Crowd_in_the_stadium_seats_watching_the_1904_Olympic_Games.jpg",
    "Cardiff_Central_railway_station_MMB_26_153362.jpg",
]


def estimator(path):
    cfg = config_for(path, Config(work_width=640))
    return CrowdDensityEstimator(cfg, model=DensityRegressor.load(path))


def metrics(pred, gt):
    p, g = np.asarray(pred, float), np.asarray(gt, float)
    e = p - g
    return {"MAE": np.abs(e).mean(), "MSE": (e ** 2).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "NAE": np.abs(e).mean() / g.mean(), "bias": e.mean(), "pred_mean": p.mean(),
            "corr": np.corrcoef(g, p)[0, 1]}


def tile(img, lines, width):
    if lines:
        img = V.banner(img, lines)
    return cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])),
                      interpolation=cv2.INTER_AREA)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="data/real")
    ap.add_argument("--online", default="data/online")
    ap.add_argument("--yolo", default="models/external/yolov8n.onnx")
    ap.add_argument("--out", default="outputs/showcase")
    ap.add_argument("--tile-width", type=int, default=480)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    test = D.load_mixed_pool(args.real, "val")
    sources = {}
    import json
    with open(os.path.join(args.real, "index.json"), encoding="utf-8") as fh:
        for it in json.load(fh)["items"]:
            sources[it["image"]] = it["source"]
    print(f"{len(test)} held-out images with ground truth")

    tuned = estimator("models/fusion_tuned.joblib")
    allc = estimator("models/fusion_rf.joblib")
    dets = {"yolo": DetectorBaseline(mode="onnx", onnx_path=args.yolo, conf=0.25),
            "hog": DetectorBaseline(mode="hog"),
            "haar": DetectorBaseline(mode="haar")}

    rows = []
    for i, s in enumerate(test):
        s2 = s.scaled(640)
        r = {"image": f"{args.real}/images/{s.name}", "source": sources.get(s.name, "?"),
             "true": len(s.points),
             "ours_tuned": round(tuned.estimate(s2.image).total, 2),
             "ours_all_cues": round(allc.estimate(s2.image).total, 2)}
        for k, d in dets.items():
            r[k] = d.count(s2.image)[0]
        r["ours_error"] = round(r["ours_tuned"] - r["true"], 2)
        r["yolo_error"] = r["yolo"] - r["true"]
        rows.append(r)
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(test)}", flush=True)

    with open(os.path.join(args.out, "per_image.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    gt = [r["true"] for r in rows]
    names = [("ours_tuned", "Ours - density (tuned)"), ("ours_all_cues", "Ours - density (all cues)"),
             ("yolo", "YOLOv8n"), ("hog", "HOG + SVM"), ("haar", "Haar face cascade")]
    md = ("| Method | MAE | MSE | RMSE | NAE | Bias | Mean predicted | Corr |\n"
          "|---|---:|---:|---:|---:|---:|---:|---:|\n")
    for key, label in names:
        m = metrics([r[key] for r in rows], gt)
        md += (f"| {label} | {m['MAE']:.2f} | {m['MSE']:.1f} | {m['RMSE']:.2f} | {m['NAE']:.3f} | "
               f"{m['bias']:+.1f} | {m['pred_mean']:.1f} | {m['corr']:.2f} |\n")
    md = (f"Computed from `per_image.csv`: {len(rows)} images, mean true count "
          f"{np.mean(gt):.1f}.\n\n" + md)
    with open(os.path.join(args.out, "metrics.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print("\n" + md)

    by_name = {f"{args.real}/images/{s.name}": s for s in test}

    def panel(r, W):
        """ground truth | ours | YOLOv8n | HOG | Haar for one CSV row."""
        s2 = by_name[r["image"]].scaled(640)
        res = tuned.estimate(s2.image)
        truth = s2.image.copy()
        for (px, py) in s2.points:
            cv2.circle(truth, (int(px), int(py)), 3, (0, 0, 255), -1)
        tiles = [tile(truth, ["ground truth (red = head dots)", f"TRUE COUNT = {r['true']}"], W),
                 tile(V.annotate_result(res, "ours: density (tuned)",
                                        [f"error = {res.total - r['true']:+.1f}"]), None, W)]
        for k, label in (("yolo", "YOLOv8n"), ("hog", "HOG + SVM"), ("haar", "Haar faces")):
            boxes, _ = dets[k].detect(s2.image)
            tiles.append(tile(dets[k].draw(s2.image, boxes),
                              [label, f"count = {len(boxes)}   error = {len(boxes) - r['true']:+d}"], W))
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                 for t in tiles]
        return np.hstack(tiles)

    # one panel per crowd-size band, image with the median true count in that band
    for lo, hi, lab in BANDS:
        band = sorted((r for r in rows if lo <= r["true"] < hi), key=lambda r: r["true"])
        if not band:
            continue
        r = band[len(band) // 2]
        out = os.path.join(args.out, f"showcase_{lab.replace('+', 'plus')}.jpg")
        cv2.imwrite(out, panel(r, args.tile_width), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{lab:>6}: {r['image']}  true={r['true']}  ours={r['ours_tuned']}  -> {out}")

    # gallery: per dataset, the images at the 25th / 50th / 75th percentile of true count
    gdir = os.path.join(args.out, "gallery")
    os.makedirs(gdir, exist_ok=True)
    md = ("| Dataset | Position | Image | True | Ours | YOLOv8n | HOG + SVM | Haar |\n"
          "|---|---|---|---:|---:|---:|---:|---:|\n")
    for src in sorted({r["source"] for r in rows}):
        group = sorted((r for r in rows if r["source"] == src), key=lambda r: r["true"])
        for q, qlab in ((0.25, "quieter"), (0.5, "typical"), (0.75, "busier")):
            r = group[int(round(q * (len(group) - 1)))]
            out = os.path.join(gdir, f"{src}_{qlab}.jpg")
            cv2.imwrite(out, panel(r, 400), [cv2.IMWRITE_JPEG_QUALITY, 85])
            md += (f"| {src} | {qlab} | `{os.path.basename(r['image'])}` | {r['true']} | "
                   f"{float(r['ours_tuned']):.1f} | {r['yolo']} | {r['hog']} | {r['haar']} |\n")
            print(f"gallery {src:<15} {qlab:<8} true={r['true']:>4} ours={float(r['ours_tuned']):6.1f} "
                  f"yolo={r['yolo']:>3} hog={r['hog']:>3} haar={r['haar']:>3}")
    with open(os.path.join(gdir, "gallery.md"), "w", encoding="utf-8") as fh:
        fh.write(md)

    # every model on the test image used in the "counted once" figure
    for name in SAME_IMAGES:
        r = next(r for r in rows if r["image"].endswith("/" + name))
        out = os.path.join(args.out, f"{os.path.splitext(name)[0]}_all_models.jpg")
        cv2.imwrite(out, panel(r, args.tile_width), [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"same image {name}: true={r['true']} ours={float(r['ours_tuned']):.1f} yolo={r['yolo']} "
              f"hog={r['hog']} haar={r['haar']}")

    # every model on the online photos (no ground truth: behaviour only)
    odir = os.path.join(args.out, "online")
    os.makedirs(odir, exist_ok=True)
    md = ("| Photo | Ours | YOLOv8n | HOG + SVM | Haar |" + NL +
          "|---|---:|---:|---:|---:|" + NL)
    for name in ONLINE_IMAGES:
        path = os.path.join(args.online, name)
        if not os.path.exists(path):
            continue
        img = cv2.imread(path)
        img = cv2.resize(img, (640, round(img.shape[0] * 640 / img.shape[1])), interpolation=cv2.INTER_AREA)
        res = tuned.estimate(img)
        tiles = [tile(img, ["input photo", "no ground truth"], args.tile_width),
                 tile(V.annotate_result(res, "ours: density (tuned)"), None, args.tile_width)]
        counts = {}
        for k, label in (("yolo", "YOLOv8n"), ("hog", "HOG + SVM"), ("haar", "Haar faces")):
            boxes, _ = dets[k].detect(img)
            counts[k] = len(boxes)
            tiles.append(tile(dets[k].draw(img, boxes), [label, f"count = {len(boxes)}"], args.tile_width))
        h = max(t.shape[0] for t in tiles)
        tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, 4, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                 for t in tiles]
        stem = os.path.splitext(name)[0][:44]
        cv2.imwrite(os.path.join(odir, f"{stem}_all_models.jpg"), np.hstack(tiles),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])
        md += (f"| `{name}` | {res.total:.1f} | {counts['yolo']} | {counts['hog']} | {counts['haar']} |" + NL)
        print(f"online {stem:<46} ours={res.total:6.1f} yolo={counts['yolo']:>3} hog={counts['hog']:>3} "
              f"haar={counts['haar']:>3}")
    with open(os.path.join(odir, "online.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
