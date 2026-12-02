"""Baseline (c): counting people by *detecting* them, three ways.

  * ``haar``  - Haar cascade face detection (Program 10 of the syllabus),
    counting faces as a proxy for people.
  * ``hog``   - OpenCV's HOG + linear-SVM pedestrian detector: the classical
    full-body detector, ships with OpenCV, no download.
  * ``onnx``  - a YOLO-style deep detector read through cv2.dnn (class 0 =
    person).  Tested with YOLOv8n; pass the weights with ``--yolo-onnx``.

All three answer the same question as our density model - how many people
are in this frame - so they can be put in one table with it.
"""
from __future__ import annotations

import time
from typing import List, Optional, Tuple

import cv2
import numpy as np

Box = Tuple[int, int, int, int]


def letterbox(bgr: np.ndarray, size: int) -> Tuple[np.ndarray, float, int, int]:
    """Resize keeping the aspect ratio and pad to a square, YOLO style."""
    h, w = bgr.shape[:2]
    r = min(size / w, size / h)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, np.uint8)
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas[dy:dy + nh, dx:dx + nw] = resized
    return canvas, r, dx, dy


class DetectorBaseline:
    def __init__(self, mode: str = "hog", onnx_path: Optional[str] = None,
                 conf: float = 0.25, nms: float = 0.45, input_size: int = 640,
                 cascade: str = "haarcascade_frontalface_default.xml"):
        self.mode = mode
        self.conf = conf
        self.nms = nms
        self.input_size = input_size

        if mode == "onnx":
            if not onnx_path:
                raise ValueError("onnx mode needs a weights path")
            self.net = cv2.dnn.readNetFromONNX(onnx_path)
            self.name = "YOLOv8n (ONNX, cv2.dnn)"
        elif mode == "haar":
            self.clf = cv2.CascadeClassifier(cv2.data.haarcascades + cascade)
            if self.clf.empty():
                raise RuntimeError(f"cannot load cascade {cascade}")
            self.name = "Haar face cascade"
        else:
            self.hog = cv2.HOGDescriptor()
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.name = "HOG+SVM pedestrian detector"

    # ------------------------------------------------------------------
    def detect(self, bgr: np.ndarray) -> Tuple[List[Box], float]:
        t0 = time.perf_counter()
        if self.mode == "onnx":
            boxes = self._onnx(bgr)
        elif self.mode == "haar":
            boxes = self._haar(bgr)
        else:
            boxes = self._hog(bgr)
        return boxes, time.perf_counter() - t0

    def count(self, bgr: np.ndarray) -> Tuple[int, float]:
        boxes, dt = self.detect(bgr)
        return len(boxes), dt

    # ------------------------------------------------------------------
    def _haar(self, bgr: np.ndarray) -> List[Box]:
        gray = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        dets = self.clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4,
                                         minSize=(12, 12))
        return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in dets]

    def _hog(self, bgr: np.ndarray) -> List[Box]:
        rects, weights = self.hog.detectMultiScale(
            bgr, winStride=(8, 8), padding=(8, 8), scale=1.05)
        out = []
        for (x, y, w, h), s in zip(rects, np.asarray(weights).reshape(-1)):
            if s >= 0.3:
                out.append((int(x), int(y), int(w), int(h)))
        return out

    def _onnx(self, bgr: np.ndarray) -> List[Box]:
        s = self.input_size
        canvas, r, dx, dy = letterbox(bgr, s)
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (s, s), swapRB=True,
                                     crop=False)
        self.net.setInput(blob)
        out = np.squeeze(self.net.forward())
        if out.ndim == 2 and out.shape[0] < out.shape[1]:
            out = out.T                                   # (N, 4 + classes)
        person = out[:, 4]                                # class 0 = person
        keep = person >= self.conf
        out, scores = out[keep], person[keep]
        if not len(out):
            return []
        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x = (cx - bw / 2 - dx) / r
        y = (cy - bh / 2 - dy) / r
        boxes = np.stack([x, y, bw / r, bh / r], axis=1).astype(int).tolist()
        idx = cv2.dnn.NMSBoxes(boxes, scores.astype(float).tolist(),
                               self.conf, self.nms)
        idx = np.asarray(idx).reshape(-1)
        return [tuple(int(v) for v in boxes[i]) for i in idx]

    # ------------------------------------------------------------------
    def draw(self, bgr: np.ndarray, boxes, color=(255, 180, 40)) -> np.ndarray:
        out = bgr.copy()
        for (x, y, w, h) in boxes:
            cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
        return out
