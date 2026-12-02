"""Minimal live baseline: detect visible frontal faces and show a count."""

import argparse
from pathlib import Path

import cv2


IMAGES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def annotate(frame, cascade, medium, high):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(cv2.GaussianBlur(gray, (5, 5), 0))
    faces = cascade.detectMultiScale(gray, 1.1, 5, minSize=(28, 28))

    count = len(faces)
    level = "HIGH" if count >= high else "MEDIUM" if count >= medium else "LOW"
    color = {"LOW": (40, 180, 40), "MEDIUM": (30, 190, 230),
             "HIGH": (30, 60, 220)}[level]

    for x, y, w, h in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 55), (25, 25, 25), -1)
    cv2.putText(frame, f"Visible faces: {count} | {level}", (12, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    return frame, count


def main():
    parser = argparse.ArgumentParser(description="Simple Haar face-count baseline")
    parser.add_argument("source", nargs="?", default="0",
                        help="camera number, video, or image")
    parser.add_argument("--medium", type=int, default=2)
    parser.add_argument("--high", type=int, default=5)
    parser.add_argument("--output", help="save an annotated image or MP4")
    parser.add_argument("--no-display", action="store_true")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()
    if args.medium < 1 or args.high <= args.medium or args.max_frames < 0:
        parser.error("need 1 <= --medium < --high and --max-frames >= 0")

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )
    if cascade.empty():
        raise SystemExit("OpenCV's Haar face cascade could not be loaded")

    image = Path(args.source).suffix.lower() in IMAGES
    source = int(args.source) if args.source.isdecimal() else args.source
    cap = None if image else cv2.VideoCapture(source)
    if cap is not None and not cap.isOpened():
        raise SystemExit(f"Could not open camera or video: {args.source}")
    frame = cv2.imread(args.source) if image else None
    if image and frame is None:
        raise SystemExit(f"Could not open image: {args.source}")

    writer = None
    frames = 0
    try:
        while True:
            if cap is not None:
                ok, frame = cap.read()
                if not ok:
                    break
            if frame.shape[1] > 800:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (800, round(h * 800 / w)))
            view, count = annotate(frame, cascade, args.medium, args.high)
            frames += 1
            if args.no_display:
                print(f"Frame {frames}: {count} visible face(s)")

            if args.output:
                output = Path(args.output)
                output.parent.mkdir(parents=True, exist_ok=True)
                if image:
                    if not cv2.imwrite(str(output), view):
                        raise SystemExit(f"Could not save image: {output}")
                else:
                    if writer is None:
                        fps = cap.get(cv2.CAP_PROP_FPS)
                        fps = fps if 0 < fps <= 120 else 25.0
                        writer = cv2.VideoWriter(
                            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                            (view.shape[1], view.shape[0]))
                        if not writer.isOpened():
                            raise SystemExit(f"Could not save video: {output}")
                    writer.write(view)

            if not args.no_display:
                cv2.imshow("Visible face count", view)
                if cv2.waitKey(0 if image else 1) & 0xFF in (ord("q"), 27):
                    break
            if image or (args.max_frames and frames >= args.max_frames):
                break
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
