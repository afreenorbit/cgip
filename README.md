# Crowd counting: a simple demo and a three-method pitch

**Pitch in one line:** Person detectors work well when people are clearly visible. In dense scenes, a density model can estimate the crowd that individual boxes miss.

![Same platform viewed through three methods](pitch_assets/platform_three_way.jpg)

The image shows one platform through the original study's density model, YOLOv8n, and Haar face detector. It is an illustration, not a labeled accuracy test. See [PITCH.md](PITCH.md) for the measured comparison and a short presentation script.

## Measured comparison

The archived study evaluated these three methods on the **same 150 held-out images** from ShanghaiTech B, Mall, FDST, and Beijing-BRT. Mean ground-truth count: **41 people per image**. Frames were resized to 640 pixels and run on one CPU. Lower mean absolute error (MAE) is better.

| Method | What it counts | MAE (people) | Average prediction | Speed |
|---|---|---:|---:|---:|
| Density model (tuned) | Estimates people from image regions | **9.39** | 43.7 | 10.7 FPS |
| YOLOv8n | Detects visible people | 23.81 | 17.5 | 16.8 FPS |
| Haar cascade | Detects visible frontal faces | 40.13 | 0.9 | 21.9 FPS |

**The honest takeaway:** YOLO has the lowest error on sparse scenes with fewer than 15 people (3.44 MAE versus 6.30 for density). The density model leads in the more crowded groups. These are results from the archived study, not a fresh benchmark of the simplified demo. Its models, data split, scripts, and full comparison are in `legacy_crowd_project.zip` (`outputs/comparison/comparison.md` and `scripts/compare_methods.py`).

## Run the simple live baseline

`face_crowd.py` is a small, explainable **Haar face detector** for a classroom demo. It reads a camera, video, or image; detects frontal faces; then displays a count and LOW / MEDIUM / HIGH label. It does **not** run the archived density model or YOLO.

```powershell
py -m pip install -r requirements.txt
py face_crowd.py                    # webcam
py face_crowd.py photo.jpg          # image
py face_crowd.py video.mp4          # video
py face_crowd.py 0 --medium 3 --high 7
py face_crowd.py photo.jpg --output annotated.jpg --no-display
```

Press **Q** or **Esc** to close the window. Use `--max-frames 100` to limit a video run. No file is saved unless `--output` is given.

The live count is a count of **detected frontal faces**, not everyone present. Side-facing, covered, distant, and overlapping people may be missed. LOW / MEDIUM / HIGH are thresholds on detections, not a safety or capacity assessment.
