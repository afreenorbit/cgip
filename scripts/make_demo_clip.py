"""Render a synthetic walking-crowd clip with exact per-frame ground truth.

It gives the video path (MOG2 background subtraction) something to run on
without a camera, and the counts are known, so the demo can show error per
frame rather than just a pretty heatmap.

    python scripts/make_demo_clip.py --frames 150 --out data/demo_clip.mp4
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crowdq import datasets as D


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo_clip.mp4")
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--people", type=int, default=70)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--swell", type=float, default=1.4,
                    help="how much the crowd builds up and drains again")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    writer, counts = None, []
    for frame, pts in D.synth_video(args.frames, n_people=args.people,
                                    swell=args.swell):
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"),
                                     args.fps, (w, h))
        writer.write(frame)
        counts.append(int(len(pts)))
    writer.release()
    with open(os.path.splitext(args.out)[0] + "_gt.json", "w", encoding="utf-8") as fh:
        json.dump({"counts": counts}, fh)
    print(f"{len(counts)} frames -> {args.out} (ground truth beside it)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
