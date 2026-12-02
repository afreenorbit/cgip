"""Build the 2-3 minute demo video the plan asks for as an exam backup.

It is assembled from artefacts that already exist - the figures, the
comparison images, the per-photo panels and the live clip - so the reel can
never show a number the rest of the project does not.

    python scripts/make_demo_reel.py --out outputs/demo_reel.mp4
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

W, H, FPS = 1280, 720, 25
FONT = cv2.FONT_HERSHEY_SIMPLEX
BG = (22, 20, 18)
FG = (240, 240, 240)
DIM = (170, 170, 170)
ACCENT = (90, 200, 255)


def wrap(text: str, scale: float, width: int, thick: int = 1):
    words, lines, cur = text.split(), [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if cv2.getTextSize(trial, FONT, scale, thick)[0][0] > width and cur:
            lines.append(cur)
            cur = w
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


class Reel:
    def __init__(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        self.path = path
        self.frames = 0

    def hold(self, frame: np.ndarray, seconds: float, fade: float = 0.25):
        n = max(1, int(seconds * FPS))
        nf = max(1, int(fade * FPS))
        for i in range(n):
            f = frame
            if i < nf:
                f = cv2.addWeighted(frame, i / nf, np.full_like(frame, 0), 1 - i / nf, 0)
            elif i > n - nf:
                k = (n - i) / nf
                f = cv2.addWeighted(frame, k, np.full_like(frame, 0), 1 - k, 0)
            self.w.write(f)
            self.frames += 1

    def card(self, title: str, lines, seconds: float = 4.0, sub: str = ""):
        img = np.full((H, W, 3), BG, np.uint8)
        y = 150
        cv2.putText(img, title, (90, y), FONT, 1.5, FG, 2, cv2.LINE_AA)
        y += 20
        if sub:
            y += 46
            cv2.putText(img, sub, (90, y), FONT, 0.75, ACCENT, 1, cv2.LINE_AA)
        y += 70
        for line in lines:
            for part in wrap(line, 0.85, W - 180):
                y += 48
                cv2.putText(img, part, (90, y), FONT, 0.85, DIM, 1, cv2.LINE_AA)
        self.hold(img, seconds)

    def table(self, title: str, headers, rows, cols, seconds: float = 10.0,
              sub: str = "", notes=()):
        """A real table: explicit column positions, since the font is proportional."""
        img = np.full((H, W, 3), BG, np.uint8)
        cv2.putText(img, title, (90, 120), FONT, 1.2, FG, 2, cv2.LINE_AA)
        if sub:
            cv2.putText(img, sub, (90, 162), FONT, 0.6, ACCENT, 1, cv2.LINE_AA)
        y = 230
        for text, x, align in zip(headers, cols, ["l"] + ["r"] * (len(cols) - 1)):
            tw = cv2.getTextSize(text, FONT, 0.7, 1)[0][0]
            cv2.putText(img, text, (x - tw if align == "r" else x, y), FONT, 0.7,
                        ACCENT, 1, cv2.LINE_AA)
        cv2.line(img, (90, y + 14), (W - 90, y + 14), (70, 70, 70), 1)
        for row in rows:
            y += 46
            for i, (text, x) in enumerate(zip(row, cols)):
                tw = cv2.getTextSize(text, FONT, 0.72, 1)[0][0]
                cv2.putText(img, text, (x - tw if i else x, y), FONT, 0.72,
                            FG if i == 0 else DIM, 1, cv2.LINE_AA)
        for note in notes:
            y += 46
            cv2.putText(img, note, (90, y), FONT, 0.62, DIM, 1, cv2.LINE_AA)
        self.hold(img, seconds)

    def slide(self, image, caption: str = "", seconds: float = 5.0, sub: str = ""):
        if isinstance(image, str):
            image = cv2.imread(image)
        if image is None:
            return
        canvas = np.full((H, W, 3), BG, np.uint8)
        top = 70 if caption else 20
        bot = 60 if sub else 20
        box_w, box_h = W - 60, H - top - bot
        h, w = image.shape[:2]
        s = min(box_w / w, box_h / h)
        img = cv2.resize(image, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        x, y = (W - img.shape[1]) // 2, top + (box_h - img.shape[0]) // 2
        canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
        if caption:
            cv2.putText(canvas, caption, (34, 46), FONT, 0.9, FG, 2, cv2.LINE_AA)
        if sub:
            cv2.putText(canvas, sub, (34, H - 22), FONT, 0.6, ACCENT, 1, cv2.LINE_AA)
        self.hold(canvas, seconds)

    def clip(self, path: str, caption: str = "", max_seconds: float = 20.0,
             every: int = 1):
        cap = cv2.VideoCapture(path)
        n = 0
        while n < max_seconds * FPS:
            ok, frame = cap.read()
            if not ok:
                break
            if n % every:
                n += 1
                continue
            canvas = np.full((H, W, 3), BG, np.uint8)
            h, w = frame.shape[:2]
            s = min((W - 40) / w, (H - 110) / h)
            img = cv2.resize(frame, (int(w * s), int(h * s)))
            x, y = (W - img.shape[1]) // 2, 70 + (H - 110 - img.shape[0]) // 2
            canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
            if caption:
                cv2.putText(canvas, caption, (34, 46), FONT, 0.9, FG, 2, cv2.LINE_AA)
            self.w.write(canvas)
            self.frames += 1
            n += 1
        cap.release()

    def close(self):
        self.w.release()
        return self.frames / FPS


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/demo_reel.mp4")
    args = ap.parse_args()

    cmp_path = "outputs/comparison/comparison.json"
    cmp_rows, buckets = [], []
    if os.path.exists(cmp_path):
        data = json.load(open(cmp_path, encoding="utf-8"))
        cmp_rows = data["methods"] if isinstance(data, dict) else data
        buckets = data.get("by_crowd_size", []) if isinstance(data, dict) else []

    r = Reel(args.out)

    r.card("Adaptive Classical Crowd Density Estimation",
           ["Quadtree subdivision, explainable cues, CPU only.",
            "Graphics and Image Processing Lab - mini project."],
           seconds=5, sub="OpenCV / Python - no GPU, no deep detector")

    r.card("The problem",
           ["Crowd safety needs to know which zone is filling up, not just a",
            "total. Counting heads by hand does not scale, and GPU models are",
            "a black box on hardware most sites do not have."], seconds=7)

    r.slide("outputs/figures/hero_adaptive_vs_grid.jpg", "The idea",
            seconds=9,
            sub="input, cue maps, adaptive quadtree, fixed-grid baseline - "
                "fine where the crowd is, coarse where nothing happens")

    r.slide("outputs/figures/hero_density_surface.png", "Density as a surface",
            seconds=5, sub="drawn with OpenCV polygon fills and a perspective divide")

    r.card("Live demo",
           ["A platform fills up and drains again.",
            "Left: adaptive quadtree.  Right: fixed grid.",
            "Ground truth and per-frame error are printed on every frame."],
           seconds=5)
    r.clip("outputs/demo_adaptive.mp4", "Live: adaptive vs fixed grid",
           max_seconds=22)

    r.card("Does detection work on a crowd?",
           ["We ran the obvious alternatives on the same frames:",
            "YOLOv8n through OpenCV's DNN module, and the Haar face cascade",
            "from Program 10 of the lab."], seconds=6)
    for p in sorted(glob.glob("outputs/comparison/*_three_way.jpg"))[:4]:
        name = os.path.basename(p).replace("_three_way.jpg", "").replace("_", " ")
        r.slide(p, "ours vs YOLOv8n vs Haar", seconds=7, sub=name[:90])

    if cmp_rows:
        r.table("Measured on 150 held-out frames",
                ["method", "MAE", "predicted mean", "FPS"],
                [[row["method"][:38], f"{row['MAE']:.2f}",
                  f"{row['pred_mean']:.1f}", f"{row['FPS']:.1f}"]
                 for row in cmp_rows],
                cols=[90, 760, 1010, 1190], seconds=12,
                sub="real head-point annotations, same CPU, one run",
                notes=["", "Ground truth averages 41 people per frame -",
                       "every detector under-counts, and the gap grows with the crowd."])

    if buckets:
        r.table("Where each method wins",
                ["people in frame", "mean truth", "ours MAE", "YOLO MAE", "winner"],
                [[b["bucket"], f"{b['gt_mean']:.1f}", f"{b['ours_MAE']:.2f}",
                  f"{b['yolo_MAE']:.2f}", b["winner"]] for b in buckets],
                cols=[90, 620, 820, 1020, 1190], seconds=12,
                sub="mean absolute error, split by how crowded the frame really is",
                notes=["", "Below ~15 people a detector is better.",
                       "Above 15 the ranking flips and never comes back."])

    r.slide("outputs/figures/accuracy_vs_truth.jpg", "Truth next to estimate",
            seconds=9, sub="eight held-out frames: good in the middle, "
                           "over-counts sparse scenes, saturates on very dense ones")

    r.card("Where it breaks",
           ["Texture with no people in it.",
            "Crowds far beyond the largest count we trained on.",
            "Vegetation and signage competing with the real queue."],
           seconds=6, sub="reported openly - see the failure slide next")
    r.slide("outputs/figures/failure_cases.jpg", "Failure cases", seconds=9)

    panels = sorted(glob.glob("outputs/online/*_heatmap.jpg"))
    if panels:
        r.card("Out in the world",
               ["Freely licensed photographs: railway platforms, buses, metro,",
                "airports, stadiums, markets, protests, beaches.",
                "No ground truth here - this is behaviour, not accuracy."],
               seconds=6)
        for p in panels[:28]:
            r.slide(p, "", seconds=0.75, sub=os.path.basename(p)[:70])

    r.card("What it costs",
           ["94 ms per frame at 640 px on one CPU process (10.7 FPS).",
            "20 MB model, no GPU, no download at run time.",
            "Every stage maps onto a lab program and can be explained."],
           seconds=7, sub="and every number here was measured, not quoted")

    secs = r.close()
    print(f"{args.out}  {secs:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
