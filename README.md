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

## Every model, side by side, on labelled test images

All five models below were run on the **same 150 held-out images**, which none
of them was trained on. The images come from four public datasets:

| Dataset | Test images |
|---|---:|
| FDST | 45 |
| ShanghaiTech B | 45 |
| Mall | 40 |
| Beijing-BRT | 20 |

Every image has a dot on every head, so the true count is known. Each image
was resized to 640 px wide and every model ran on the same CPU. The images are
in `data/real/images/`; the train/test split is the `split` field of
`data/real/index.json` ("val" = test).

| Model | What it is | Where in the code | MAE ↓ | MSE | RMSE | NAE | Bias | Mean predicted | Corr |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Ours, density (tuned)** | Classical cues + adaptive quadtree + random forest | `crowdq/` | **9.39** | 238.0 | 15.43 | 0.229 | +2.7 | 43.7 | **0.92** |
| Ours, density (all cues) | Same pipeline with every cue on | `crowdq/` | 12.27 | 380.0 | 19.49 | 0.299 | +4.9 | 45.8 | 0.87 |
| YOLOv8n | Pre-trained deep person detector (ONNX, run with `cv2.dnn`) | `crowdq/detector_baseline.py` | 23.81 | 1860.0 | 43.13 | 0.581 | −23.5 | 17.5 | 0.31 |
| HOG + SVM | OpenCV's built-in pedestrian detector | `crowdq/detector_baseline.py` | 37.27 | 2800.9 | 52.92 | 0.909 | −37.3 | 3.7 | 0.09 |
| Haar cascade | OpenCV's frontal-face detector (Lab 10) | `crowdq/detector_baseline.py` | 40.13 | 3008.7 | 54.85 | 0.979 | −40.1 | 0.9 | 0.26 |

The true count averages **41.0**. For each image, *error = predicted − true*:

| Measure | Definition |
|---|---|
| MAE | Mean of \|error\| |
| MSE | Mean of error² |
| RMSE | √MSE |
| NAE | MAE ÷ mean true count |
| Bias | Mean of error: + over-counts, − under-counts |
| Corr | Pearson correlation between predicted and true counts |

Every number in the table is recomputed from
[`outputs/showcase/per_image.csv`](outputs/showcase/per_image.csv). That file
has one row per image: path, dataset, true count, every model's count, and
our error and YOLO's error.

### Step by step: from one image to a count

One test image (`Mall__seq_000895.jpg`, 36 people) going through our method:

![Our pipeline, step by step](outputs/walkthrough/ours_steps.jpg)

| Step | What happens | Tool |
|---|---|---|
| 1 | Resize to 640 px wide | `cv2.resize` |
| 2 | Greyscale, then 5×5 Gaussian blur to remove noise | `cvtColor`, `GaussianBlur` |
| 3–8 | Compute the cue maps once for the whole frame: <br>• Canny edges at full and half size<br>• Sobel gradient strength<br>• Laplacian detail<br>• FAST corners<br>• colour (HSV saturation, excess green) | OpenCV |
| 9 | Foreground mask (median background → absdiff → Otsu → open/close). The all-cues model only; the tuned model turns it off | OpenCV |
| — | Turn every map into an integral image (18 of them), so any rectangle's sum takes 4 look-ups | `cv2.integral` |
| 10 | Adaptive quadtree: split a box into 4 when its quarters disagree about edge density | our code, `crowdq/quadtree.py` |
| 11 | 33 numbers per region → random forest → predicted people in that region | our code + scikit-learn |
| 12 | Add the regions = total. Colour each region by density = heatmap and LOW / MEDIUM / HIGH | our code, `crowdq/visualize.py` |

The three detectors on the same image. Each finds objects and counts its boxes:

![How the detectors get their boxes](outputs/walkthrough/detector_steps.jpg)

- **YOLOv8n:**
  1. The image is letterboxed to 640×640.
  2. One pass of the neural network outputs **8400 candidate boxes**. Each has 4 numbers for the box and 80 class scores.
  3. 173 have a "person" score ≥ 0.25.
  4. **Non-maximum suppression** deletes every box that overlaps a better one by more than 45%.
  5. 20 boxes remain, so YOLO's answer is 20.
- **HOG + SVM:** slides a 64×128 window over the image at many scales. For each window it measures a histogram of edge directions, and a linear SVM decides "full-body pedestrian or not". It finds 7.
- **Haar:** slides a window and runs a chain of quick light/dark rectangle tests tuned to frontal faces. It finds 0, because the camera looks down on the tops of heads.

Reproduce: `python scripts/make_walkthrough.py` (any test image with `--image NAME.jpg`).

### What each model outputs

The panels are not hand-picked. Images are grouped into bands by true count:
1–15, 15–30, 30–60 and 60+ people. In each band, the panel shows the image
with the median true count. Every panel is laid out the same way:

1. Ground truth (red dot = one annotated head)
2. Ours (heatmap + quadtree regions)
3. YOLOv8n boxes
4. HOG boxes
5. Haar face boxes

| Crowd size | Image | True | **Ours** | YOLOv8n | HOG + SVM | Haar |
|---|---|---:|---:|---:|---:|---:|
| 1–15 | `Beijing_BRT__2-20170505101410.jpg` | 11 | 24.7 | **9** | 2 | 0 |
| 15–30 | `FDST__82__041.jpg` | 23 | **24.1** | 21 | 5 | 1 |
| 30–60 | `Mall__seq_000895.jpg` | 36 | **32.3** | 20 | 7 | 0 |
| 60+ | `ShanghaiTech_B__IMG_205.jpg` | 103 | **110.4** | 19 | 1 | 0 |

**60+ people.** YOLO boxes 19 of 103 people. HOG and Haar find almost none.
Ours is off by 7.

![60+ people](outputs/showcase/showcase_60plus.jpg)

**30–60 people.**

![30-60 people](outputs/showcase/showcase_30-60.jpg)

**15–30 people.**

![15-30 people](outputs/showcase/showcase_15-30.jpg)

**1–15 people.** Here YOLO wins: 9 against a true 11. Ours over-counts
(24.7). This is the sparse-scene weakness reported above: when there are few
people, the model over-counts.

![1-15 people](outputs/showcase/showcase_1-15.jpg)

### More examples: three test images from each dataset

These aren't hand-picked either. In each dataset, the images are sorted by
true count, and the images at the 25th ("quieter"), 50th ("typical") and 75th
("busier") percentile are used. Each image has the same five tiles: truth, ours,
YOLOv8n, HOG, Haar. The true count is in the first tile.

| Dataset | Position | Image | True | Ours | YOLOv8n | HOG + SVM | Haar |
|---|---|---|---:|---:|---:|---:|---:|
| Beijing_BRT | quieter | `Beijing_BRT__2-20170505100719.jpg` | 9 | 12.6 | 7 | 2 | 5 |
| Beijing_BRT | typical | `Beijing_BRT__2-20170505101344.jpg` | 10 | 18.7 | 6 | 5 | 3 |
| Beijing_BRT | busier | `Beijing_BRT__1-20160620091411.jpg` | 14 | 16.4 | 4 | 4 | 2 |
| FDST | quieter | `FDST__33__106.jpg` | 17 | 20.7 | 8 | 1 | 0 |
| FDST | typical | `FDST__16__020.jpg` | 20 | 20.9 | 20 | 0 | 0 |
| FDST | busier | `FDST__72__106.jpg` | 35 | 31.6 | 20 | 2 | 0 |
| Mall | quieter | `Mall__seq_001878.jpg` | 26 | 26.1 | 14 | 3 | 0 |
| Mall | typical | `Mall__seq_001620.jpg` | 30 | 30.3 | 18 | 3 | 2 |
| Mall | busier | `Mall__seq_001913.jpg` | 35 | 35.2 | 20 | 6 | 1 |
| ShanghaiTech_B | quieter | `ShanghaiTech_B__IMG_236.jpg` | 37 | 40.2 | 23 | 6 | 1 |
| ShanghaiTech_B | typical | `ShanghaiTech_B__IMG_345.jpg` | 77 | 71.8 | 22 | 10 | 2 |
| ShanghaiTech_B | busier | `ShanghaiTech_B__IMG_317.jpg` | 108 | 122.9 | 18 | 4 | 5 |

Read honestly:
- On **Mall** and **ShanghaiTech B**, ours is close and the detectors fall far
  short. YOLO finds 22 of 77 and 18 of 108.
- On the sparse **Beijing-BRT** bus stops (9–14 people), YOLO is as good or
  better, and ours over-counts.
- On FDST "typical", YOLO is exact (20) and ours is 20.9.

![Mall quieter](outputs/showcase/gallery/Mall_quieter.jpg)
![Mall typical](outputs/showcase/gallery/Mall_typical.jpg)
![Mall busier](outputs/showcase/gallery/Mall_busier.jpg)

![FDST quieter](outputs/showcase/gallery/FDST_quieter.jpg)
![FDST typical](outputs/showcase/gallery/FDST_typical.jpg)
![FDST busier](outputs/showcase/gallery/FDST_busier.jpg)

![ShanghaiTech_B quieter](outputs/showcase/gallery/ShanghaiTech_B_quieter.jpg)
![ShanghaiTech_B typical](outputs/showcase/gallery/ShanghaiTech_B_typical.jpg)
![ShanghaiTech_B busier](outputs/showcase/gallery/ShanghaiTech_B_busier.jpg)

![Beijing_BRT quieter](outputs/showcase/gallery/Beijing_BRT_quieter.jpg)
![Beijing_BRT typical](outputs/showcase/gallery/Beijing_BRT_typical.jpg)
![Beijing_BRT busier](outputs/showcase/gallery/Beijing_BRT_busier.jpg)

### Photos without ground truth: all four models

These are the free-licence photos used in the figures (`data/online/`). No
one has marked the heads, so the photos show **how each model behaves**, not
which number is right.

| Photo | Ours | YOLOv8n | HOG + SVM | Haar |
|---|---:|---:|---:|---:|
| Railway platform (Kumagaya) | 86.4 | 20 | 0 | 0 |
| Busy street crossing | 151.2 | 13 | 4 | 0 |
| Stadium seats (1904) | 167.4 | 4 | 0 | 0 |
| Empty platform with a train (Cardiff) | 28.8 | **0** | **0** | **0** |

- On the **platform** and the **stadium**, the detectors see only a handful of
  people, while ours spreads its estimate over the whole crowd.
- On the **street**, 151 is probably too high: a lot of the heat sits on shop
  signs and building fronts, which are textured like a crowd.
- The **Cardiff** photo is a clear failure for ours. There is nobody on the
  platform, the three detectors correctly say 0, and ours says 28.8 because the
  train and station roof are full of edges. Empty but textured scenes are the
  main weakness of density estimation (see the failure cases in
  [docs/report.md](docs/report.md)).

![Platform: all models](outputs/showcase/online/Kumagaya_Station_platform_2017_07_05_all_models.jpg)
![Street: all models](outputs/showcase/online/Pedestrians_crossing_the_a_busy_street_all_models.jpg)
![Stadium: all models](outputs/showcase/online/Crowd_in_the_stadium_seats_watching_the_1904_all_models.jpg)
![Empty platform: all models](outputs/showcase/online/Cardiff_Central_railway_station_MMB_26_15336_all_models.jpg)

### Why a person is counted once, even though regions cut through bodies

![Regions, head dots and per-region predictions](outputs/showcase/regions_and_head_dots.jpg)

Each head is labelled with **one dot**, and the regions never overlap, so each
dot falls in exactly one region. For training, a region's label is the number
of dots inside it. A region that holds only legs or a torso therefore has
label 0, and the forest learns that "legs-like texture without heads" adds
little. When predicting, the forest outputs fractions (0.3, 1.8, 5.4), and the
fractions across the regions add up to the frame total. On this test image
(`FDST__17__039.jpg`) there are 34 dots in 52 regions, the region labels sum
to exactly 34, and the predictions sum to 30.9.

The same image through all four models (true count 34): ours 30.9, YOLOv8n 22,
HOG 0, Haar 0. Seen from above, there are no upright full bodies for HOG and
no frontal faces for Haar.

![Same image, all models](outputs/showcase/FDST__17__039_all_models.jpg)

Reproduce everything in this section (a few minutes):

```powershell
python scripts/make_showcase.py
```

```powershell
python scripts/make_walkthrough.py
```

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
| `scripts/make_showcase.py` | per-image table and side-by-side outputs of all five models on labelled test images |
| `scripts/make_walkthrough.py` | step-by-step pictures: our 12 stages, and how YOLO / HOG / Haar get their boxes |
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
