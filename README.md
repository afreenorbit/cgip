# Counting a crowd when you cannot see the people

**Detectors count the people they can resolve. Crowds do not provide
resolvable people.** On a packed platform, a person detector reports a half-
empty scene — and a count based on detections makes a dangerous place look
calm. This project builds a classical, GPU-free **density estimator** that
counts by regression instead of by detection, and measures it head-to-head
against two detectors on the same 150 labelled images.

![The same platform through three methods](pitch_assets/platform_three_way.jpg)

*One railway platform, three methods. The Haar cascade finds **0** faces.
YOLOv8n boxes the **20** nearest commuters and misses the queue behind them.
The density model estimates **86** and puts its heat band on the crowd.
(Wikimedia Commons, CC BY 2.0 — no ground truth for this image; it shows
behaviour, not which number is right.)*

| Start here | |
|---|---|
| **How the three models perform** | [RESULTS.md](RESULTS.md) |
| **How it was built and measured** | [METHODOLOGY.md](METHODOLOGY.md) |
| **The 60-second pitch** | [PITCH.md](PITCH.md) |
| Full report, ablations, failure analysis | [docs/report.md](docs/report.md) |

---

## The result in one table

Same 150 held-out images, same 640 px width, same CPU, one run
(`scripts/compare_methods.py`). Ground truth averages **41.0 people** per
image. `bias` is the mean signed error.

| Model | What it counts | MAE ↓ | bias | predicts | corr | FPS |
|---|---|---:|---:|---:|---:|---:|
| **Density model (ours)** | people per region | **9.39** | +2.7 | 43.7 | **0.92** | 10.7 |
| YOLOv8n | visible people | 23.81 | −23.5 | 17.5 | 0.31 | 16.8 |
| Haar face cascade | frontal faces | 40.13 | −40.1 | 0.9 | 0.26 | 21.9 |

Accuracy reproduces exactly on a re-run from scratch on another machine; the
FPS column is machine- and load-dependent and should be read as relative cost
(see [RESULTS.md §7](RESULTS.md)).

Where the truth is 41, YOLOv8n says 17.5 and Haar says **0.9**. Both
detectors also fail to *rank* the frames (corr 0.31 and 0.26 against 0.92),
so they cannot even answer "which platform is busier".

**But there is a crossover, and it is the honest headline.** Below ~15 people
the detector is genuinely better (YOLO MAE **3.44** vs our 6.30). From 15
people up the ranking flips and never comes back — at 100+ people YOLO is
wrong by 83%, ours by 20%. The recommendation is *match the method to the
scene*, not "use ours". Full breakdown in [RESULTS.md](RESULTS.md).

## How it works, in six lines

1. Resize to a fixed 640 px working width, then compute every cue map once:
   edges (fine + coarse), foreground blobs, texture, fractal dimension, Haar
   faces, colour.
2. Split the frame with an **adaptive quadtree** — a node subdivides only when
   its four candidate children *disagree* about how busy they are, so sky stays
   coarse and crowds get fine.
3. Correct for **perspective**, so a distant person is not measured in the same
   pixels as a near one.
4. Describe each leaf with **33 features** and map it to a count with a small
   **random forest**.
5. Sum the leaves for the frame count; the per-leaf density gives a **heatmap**
   and LOW / MEDIUM / HIGH **per zone** — not just *how many*, but *where*.
6. Score all three models in one process on the same frames, and report `bias`
   and `corr` alongside MAE so a blind method cannot hide.

Per-region statistics come from integral images at half scale, so one more
region costs ~20 table lookups. That is why the partition can be as fine as
the scene deserves. Details: [METHODOLOGY.md](METHODOLOGY.md).

## Quickstart

```powershell
python -m pip install -r requirements.txt
```

Verify the library with no data and no trained model — **24 invariant checks**
(leaves tile the frame exactly once, labels sum to the frame count, a straight
line has fractal dimension 1, a saved model reloads identically, …):

```powershell
python scripts/selftest.py
```

Reproduce the full study from scratch:

```powershell
python scripts/fetch_dataset.py --out data/real
```

```powershell
python scripts/fetch_yolo.py
```

```powershell
python scripts/train.py --real data/real
```

```powershell
python scripts/compare_methods.py
```

Run the density model on your own images, with heatmap and quadtree overlay:

```powershell
python scripts/run_image.py my_photo.jpg --out outputs/mine --surface
```

Run the tiny Haar baseline live on a webcam — the detect → count → alert loop,
in one file and ~100 lines:

```powershell
python face_crowd.py
```

`face_crowd.py` takes a camera index, a video or an image, draws boxes and
shows a LOW / MEDIUM / HIGH label. Press **Q** or **Esc** to close. It is
**only** the Haar baseline — it does not run the density model or YOLO. Its
count is *detected frontal faces*, not everyone present.

| Script | What it does |
|---|---|
| `scripts/selftest.py` | 24 invariant checks, no data or model needed |
| `scripts/fetch_dataset.py` | downloads 750 annotated images (ShanghaiTech B, Mall, FDST, Beijing-BRT) |
| `scripts/fetch_images.py` | downloads freely licensed crowd photos + `credits.json` |
| `scripts/fetch_yolo.py` | exports `yolov8n.onnx` for the detector baseline |
| `scripts/train.py` | trains the fusion regressor (`--real` for real data, else synthetic) |
| `scripts/benchmark.py` | baselines, ablations, adaptive-vs-grid controls |
| `scripts/compare_methods.py` | **the three-way comparison** |
| `scripts/run_image.py` | heatmap, quadtree overlay, adaptive-vs-grid panel, 3D surface |
| `scripts/run_video.py` | live video path with MOG2 foreground and per-frame error |
| `scripts/make_figures.py` | report figures |
| `scripts/make_demo_clip.py` | synthetic clip whose crowd swells and drains, with exact counts |
| `scripts/supplementary.py` | the follow-up study behind the tuned configuration |

## What is in the repository

```
crowdq/            the library
  config.py        every knob in one dataclass (ablations are Config variants)
  cues.py          preprocessing, cue maps, integral images, region features
  quadtree.py      adaptive recursive split + the fixed-grid control
  perspective.py   linear depth weight and homography weight map
  model.py         fusion regressor wrapper + untrained heuristic fallback
  forest.py        NumPy random forest / ridge (used when sklearn is absent)
  datasets.py      synthetic scenes, synthetic video, real dataset loaders
  training.py      per-region supervision from head points
  evaluate.py      MAE / MSE / RMSE / NAE / FPS, baselines, ablations
  detector_baseline.py  Haar faces, HOG+SVM, and any YOLO-style ONNX
  visualize.py     heatmap, zone colours, panels, 3D density surface
scripts/           command-line entry points (table above)
docs/              full report, data requirement specification
outputs/           measured results, figures, and comparison images
data/              annotated images and head points, manifest, photo credits
models/            trained fusion models and YOLOv8n ONNX weights
report/            project reports and their figures
face_crowd.py      standalone Haar webcam demo
```

The repository includes the available datasets, annotations, trained models,
comparison outputs, figures, and reports. `data/real_index.json` is the frozen
manifest of the exact 600/150 split behind the published numbers. The fetch
and training scripts above can still regenerate the data and models.

## Honest positioning

Every individual cue here is established work, and adaptive quadtrees already
exist in deep crowd counting. **The contribution is not a new method** — it is
a controlled, reproducible comparison: does variance-driven recursive
splitting beat a fixed grid at equal compute, and what does a fully classical
pipeline cost and deliver on a CPU?

What this is **not** good for:

- **Safety or capacity decisions.** It is an estimate with a ±9-person average
  error and a documented ceiling. LOW / MEDIUM / HIGH are thresholds on an
  estimate, not a safety assessment.
- **Sparse scenes under ~15 people.** Use a detector — faster *and* more
  accurate there.
- **Counts far outside 3–198 people.** The training pool tops out at 198, so
  denser crowds are extrapolation and come out low.
- **Accuracy parity with the state of the art.** A deep crowd-*counting*
  network (MCNN, CSRNet) would beat MAE 9.39, likely by 2–3×. The claim is
  explainable, GPU-free, and better than every detector we could run —
  including a real deep one.

Known negative results (a hybrid switch does not work; adaptivity buys less
than granularity) are recorded in [RESULTS.md](RESULTS.md) §6 rather than
buried.

## Notes

- **`scikit-learn` is required to load the shipped models.** The
  `fusion_*.joblib` files pickle sklearn estimators, so unpickling them needs
  sklearn installed. `crowdq/forest.py` is a pure-NumPy histogram random forest
  and ridge regressor with the same API and saved-model format — it is the
  fallback for *training* where sklearn will not import, but it cannot unpickle
  a model sklearn produced. To run entirely without sklearn, retrain with
  `scripts/train.py`.
- **Run a model at the width it was trained at.** Blob counts, corner density
  and ground area are resolution dependent — the 640 px model run on 960 px
  frames scores MAE 22.95 instead of 9.39. Every model is saved with a
  `_config.json` recording its working width, and the scripts load it
  automatically, so this cannot happen by accident.
- The still-image foreground cue is a spatial stand-in for MOG2. Train on the
  same kind of source you will deploy on.

Platform photo: [Nori Norisa, Wikimedia Commons, CC BY 2.0](https://commons.wikimedia.org/wiki/File:Kumagaya_Station_platform_2017-07-05.jpg).
The four-panel comparison figure was generated by `scripts/compare_methods.py`.
