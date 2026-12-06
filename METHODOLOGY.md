# Methodology

How the three counting methods are implemented, and how they were compared.
The short version: **two of the three models are off-the-shelf detectors we
wrapped; the third is a classical density estimator we built.** All three are
scored on the same images, at the same working width, on the same CPU, in a
single run, so the numbers are directly comparable.

- Deep dive, ablations and failure analysis: [docs/report.md](docs/report.md)
- Data specification: [docs/data_requirement_spec.md](docs/data_requirement_spec.md)
- Headline numbers: [RESULTS.md](RESULTS.md)

---

## 1. The question the design answers

A counting method has to decide *what* it counts.

- A **detector** counts objects it can resolve. It needs a separable person
  per output box. Its count is a by-product of localisation.
- A **density estimator** counts by regression. It never localises anybody;
  it maps image statistics in a region to "how many people are in this
  region" and sums the regions.

These fail in opposite directions, so the comparison is the experiment. We
did not expect one winner, and we did not get one — see the crossover in
[RESULTS.md](RESULTS.md).

---

## 2. Model A — Haar face cascade (the simple baseline)

`crowdq/detector_baseline.py` (`mode="haar"`), and standalone in
[face_crowd.py](face_crowd.py).

| Step | Implementation |
|---|---|
| Greyscale | `cv2.cvtColor(..., COLOR_BGR2GRAY)` |
| Denoise + normalise | `GaussianBlur(5x5)` then `equalizeHist` — the cascade is sensitive to contrast |
| Detect | `haarcascade_frontalface_default.xml`, `scaleFactor=1.1`, `minNeighbors=5`, `minSize=(28,28)` |
| Count | number of surviving rectangles |

Why include something this weak? Because it is the method a first attempt
reaches for, it needs no training and no weights, and it sets the floor the
other two have to beat. It also makes the failure mode visible rather than
theoretical: it counts **frontal faces**, so a crowd seen from behind or
above counts as zero.

## 3. Model B — YOLOv8n person detector (the strong off-the-shelf baseline)

`crowdq/detector_baseline.py` (`mode="onnx"`). Weights via
`python scripts/fetch_yolo.py`.

| Step | Implementation |
|---|---|
| Weights | `yolov8n.pt` exported to ONNX at 640x640, opset 12 |
| Runtime | `cv2.dnn.readNetFromONNX` — CPU only, no GPU, no PyTorch at inference |
| Preprocess | letterbox to 640x640, scale to `[0,1]`, RGB, NCHW blob |
| Decode | transposed `(1, 84, 8400)` output; keep **class 0 = person**, `conf >= 0.25` |
| Suppress | `cv2.dnn.NMSBoxes`, IoU `0.45` |
| Count | number of surviving boxes |

This is the honest competitor. It is a modern, well-trained deep detector,
and it is run through the same OpenCV runtime as everything else so the FPS
column means something. Any YOLO-style ONNX graph with `person` as class 0
can be swapped in with `--yolo`.

## 4. Model C — adaptive classical density estimator (ours)

The contribution. No deep network, no GPU — classical image processing plus a
small random forest. Five stages:

### 4.1 Cue maps, computed once per frame — `crowdq/cues.py`

The frame is resized to a fixed **640 px working width** (this matters, see
§7) and turned into a stack of full-resolution cue maps:

- **Edges** — Gaussian blur, then Canny and Sobel; plus a *coarse* edge map
  from a lower pyramid level. Crowds are edge-dense at a characteristic scale,
  so the fine/coarse ratio separates people from foliage and railings.
- **Foreground** — MOG2 background subtraction on video; on stills, a
  large-median background estimate as a spatial stand-in, then morphology and
  connected components (blob count, mean area, area fraction).
- **Texture** — Laplacian energy, intensity mean/std, FAST corner density.
- **Fractal dimension** — box-counting dimension of the edge map. A crowd's
  edge set fills space differently from a texture's.
- **Faces** — the Haar cue from Model A, reused as *one feature among many*
  rather than as the answer.
- **Colour** — saturation, excess-green, chroma spread. Foliage and sky are
  edge-rich but never crowded; colour is what tells the model so.

Every map is summarised through **integral images built at half scale**, so
asking for one more region costs ~20 table lookups, not another pass over the
pixels. This is why the partition below can be as fine as the scene deserves.

### 4.2 Adaptive quadtree partition — `crowdq/quadtree.py`

Instead of a fixed grid, the frame is split recursively, and a node splits
only when its four candidate children *disagree* about how busy they are:

```
score(node) = std(weighted edge density of the 4 children) / frame mean density
split if score >= threshold, stopping at max_depth = 6 or a 12 px region
```

Two design notes:

- Normalising by the **frame mean** makes one threshold work across
  resolutions and scenes — without it the threshold needs retuning per camera.
- Testing a split costs four integral-image lookups, so the test is nearly
  free compared to the features.

The result: empty sky and bare platform stay as a few large leaves, the dense
band of people subdivides. `crowdq/quadtree.py` also provides the **fixed
grid** used as the control condition.

The published tuned model uses `split_threshold = 0.6`; its saved
`models/fusion_tuned_config.json` records the exact inference settings.

### 4.3 Perspective correction — `crowdq/perspective.py`

A person far from the camera occupies fewer pixels, so raw area is the wrong
denominator. Two options: a **linear depth weight** or a
**ground-plane homography** weight map when four reference points are
available. Every area and density feature is expressed in
perspective-corrected units when the correction is enabled. The published
tuned model disables this correction and the foreground proxy, following the
cross-camera ablation results.

### 4.4 Per-region features and the fusion regressor — `crowdq/cues.py`, `crowdq/model.py`, `crowdq/forest.py`

Each leaf becomes a **33-dimensional vector**: perspective-corrected ground
area, position and depth; fine/coarse edge density and their ratio; gradient
mean and std; foreground density and blob statistics; Laplacian energy;
intensity statistics; FAST corner density; fractal dimension; Haar face
count; the three colour features; and **five frame-level context features**
that tell a region what the rest of the scene looks like.

A **random forest** maps that vector to a count for the leaf. `scikit-learn`
is used when it imports; `crowdq/forest.py` is a pure-NumPy histogram random
forest and ridge regressor with the same API and the same saved-model format,
so the project runs where sklearn's compiled extensions do not load.

### 4.5 Frame total and output — `crowdq/pipeline.py`, `crowdq/visualize.py`

The frame count is the **sum over leaves**. Per-leaf density (count per
10 000 perspective-corrected pixels) gives the heatmap and the
LOW / MEDIUM / HIGH zone levels — which is the part a detector cannot provide
at all: not just *how many*, but *where*.

### 4.6 Supervision — `crowdq/training.py`

Ground truth is head **points**, not boxes, so a region's label is the number
of annotated heads whose point falls inside it. That makes per-region
supervision exact and is why head-point datasets were chosen over
box-annotated ones.

---

## 5. Data — `crowdq/datasets.py`, `scripts/fetch_dataset.py`

**750 real annotated images**, 600 train / 150 held-out test, pooled from four
standard benchmarks so no single camera geometry dominates:

| Source | Character | train | test |
|---|---|---:|---:|
| ShanghaiTech part B | street scenes, dense | 75 | 45 |
| Mall | indoor shopping-mall CCTV, fixed camera | 185 | 40 |
| FDST | fixed-camera surveillance | 180 | 45 |
| Beijing-BRT | bus rapid-transit platforms, tiny heads | 160 | 20 |

Test counts range **3 to 198 people, mean 41.0**. Every image carries
`(x, y, head_size)` head points, so both the frame count and the per-region
count are exact ground truth.

`data/real_index.json` is the **frozen manifest of the exact split** behind
the published numbers (its test mean is 40.98, matching the results files).
The images and head-point annotations are included in `data/real`.
`scripts/fetch_dataset.py` can re-download them for an independent reproduction.

Qualitative testing adds **42 freely licensed Wikimedia Commons photographs**
(platforms, buses, metro, airports, stadiums, markets, protests, beaches)
with author and licence recorded in `data/online_credits.json`. These have no
ground truth and are used only to show behaviour — never for accuracy claims.

---

## 6. The comparison protocol — `scripts/compare_methods.py`

The point of the script is that it removes every excuse for a difference
other than the method:

1. **Same images.** The 150 held-out test images. No method sees the training
   split.
2. **Same working width.** Every frame resized to 640 px before any method
   touches it.
3. **Same machine, same run.** All methods scored in one process on one CPU,
   so `ms/frame` and `FPS` are comparable rather than quoted from different
   sessions.
4. **Same metrics**, computed by one function for all methods:

| Metric | Meaning |
|---|---|
| **MAE** | mean absolute error in people — the headline |
| **RMSE** | penalises large misses, so it exposes dense-scene collapse |
| **NAE** | MAE / mean truth — error as a fraction of the crowd |
| **bias** | mean *signed* error — says whether a method over- or under-counts |
| **corr** | correlation with truth — does it at least *rank* frames correctly |
| **ms/frame, FPS** | measured cost on the benchmark CPU |

`bias` and `corr` are the two that make the result interpretable. MAE alone
would let a method look mediocre when it is in fact blind.

5. **Stratified by crowd size.** The same 150 frames are re-scored in buckets
   (1-15, 15-30, 30-60, 60+) because a single average hides the crossover
   that is the actual finding.

Run it:

```powershell
python scripts/compare_methods.py --yolo models/external/yolov8n.onnx
```

It writes `outputs/comparison/comparison.{md,json}`, per-image predictions to
`per_image.json`, and the four-panel qualitative figures.

## 7. Controls, and one defect worth recording

- **Adaptive vs fixed grid at a matched region budget.** The honest control
  for "is the quadtree worth it" is not a detector, it is a uniform grid with
  the same number of regions. `scripts/benchmark.py` runs both, plus
  per-cue-group ablations. Conclusion: adaptive beats a matched grid by ~8%,
  but coarser partitions give lower *count* error regardless — at the cost of
  a heatmap too coarse to act on.
- **Resolution coupling (a real defect).** Blob counts, corner density and
  ground area are resolution dependent. The 640 px model run on 960 px frames
  scores MAE 22.95 instead of 9.39. Fix: every model is saved with a
  `_config.json` beside it recording its working width, and the scripts load
  it automatically, so a model can no longer be run under settings it was not
  trained with.
- **A sparse/dense hybrid does not work (negative result).** Switching on
  YOLO's own count gives MAE 9.34 vs 9.39 — and that threshold was tuned on
  the test set, so the real gain is zero. YOLO reports a low count both when a
  scene is genuinely sparse *and* when it fails on a dense one, so its output
  carries no information about which case you are in. Reported rather than
  buried.

## 8. Reproducing it

```powershell
python -m pip install -r requirements.txt
python scripts/selftest.py                         # 24 invariant checks, no data needed
python scripts/fetch_dataset.py --out data/real    # 750 annotated images
python scripts/fetch_yolo.py                       # yolov8n.onnx
python scripts/train.py --real data/real           # trains the fusion regressor
python scripts/benchmark.py --real data/real       # baselines + ablations
python scripts/compare_methods.py                  # the three-way comparison
```

`scripts/selftest.py` is the one to run first: 24 checks on invariants
(leaves tile the frame exactly once, labels sum to the frame count, downscaled
integral features match full-resolution ones, a straight line has fractal
dimension 1, a saved model reloads identically, …) with no dataset and no
trained model required.
