"""Obtain yolov8n.onnx, the detector baseline used in the three-way comparison.

The weights are third-party and ~13 MB, so they are gitignored rather than
committed. This script produces them in the path the other scripts expect:

    python scripts/fetch_yolo.py                 # -> models/external/yolov8n.onnx

It tries two routes, in order:

  1. `ultralytics` is installed -> load yolov8n.pt and export it to ONNX at
     640x640 with opset 12, which is what cv2.dnn reads reliably.
  2. otherwise -> print the manual instructions and exit non-zero.

The exported graph is read through `cv2.dnn.readNetFromONNX` by
`crowdq/detector_baseline.py`, class 0 = person.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

MANUAL = """
Could not export automatically. Either install the exporter:

    python -m pip install ultralytics
    python scripts/fetch_yolo.py

or produce the file yourself and drop it at models/external/yolov8n.onnx:

    python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').export(format='onnx', imgsz=640, opset=12)"

Any YOLO-style ONNX graph whose class 0 is `person` works; pass a different
path with --out and then point the comparison at it:

    python scripts/compare_methods.py --yolo <your-model>.onnx
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="models/external/yolov8n.onnx")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=12)
    args = ap.parse_args()

    if os.path.exists(args.out) and os.path.getsize(args.out) > 0:
        print(f"{args.out} already present ({os.path.getsize(args.out)/1e6:.1f} MB)")
        return 0

    try:
        from ultralytics import YOLO
    except Exception:
        print(MANUAL.strip())
        return 2

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    print(f"exporting yolov8n -> ONNX (imgsz={args.imgsz}, opset={args.opset})")
    produced = YOLO("yolov8n.pt").export(
        format="onnx", imgsz=args.imgsz, opset=args.opset)
    produced = str(produced)
    if produced != os.path.abspath(args.out):
        shutil.move(produced, args.out)
    print(f"wrote {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB)")

    try:
        import cv2
        cv2.dnn.readNetFromONNX(args.out)
        print("cv2.dnn can read it")
    except Exception as exc:
        print(f"! cv2.dnn could not read the graph: {exc}")
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
