# Results: three ways of counting a crowd

All numbers below come from one run of
`scripts/compare_methods.py` on the **same 150 held-out images**, at the
**same 640 px working width**, on the **same CPU**, in the **same process**.
Ground truth is head points; the test set averages **41.0 people per image**
and ranges from 3 to 198.

Raw output: [`outputs/comparison/comparison.md`](outputs/comparison/comparison.md),
[`comparison.json`](outputs/comparison/comparison.json),
per-image predictions in [`per_image.json`](outputs/comparison/per_image.json).
How it was measured: [METHODOLOGY.md](METHODOLOGY.md).

---

## 1. The headline

Lower MAE is better. `bias` is the mean **signed** error — the column that
explains everything else.

| Model | What it counts | MAE ↓ | NAE | bias | predicts | corr | FPS |
|---|---|---:|---:|---:|---:|---:|---:|
| **Density model (ours, tuned)** | estimates people per region | **9.39** | 0.229 | **+2.7** | 43.7 | **0.92** | 10.7 |
| Density model (ours, all cues) | same, no cue selection | 12.27 | 0.299 | +4.9 | 45.8 | 0.87 | 8.4 |
| **YOLOv8n** (ONNX, cv2.dnn) | detects visible people | 23.81 | 0.581 | **−23.5** | 17.5 | 0.31 | 16.8 |
| HOG+SVM pedestrians | detects visible pedestrians | 37.27 | 0.909 | −37.3 | 3.7 | 0.09 | 20.6 |
| **Haar face cascade** | detects frontal faces | 40.13 | 0.979 | −40.1 | **0.9** | 0.26 | 21.9 |

**Read the `predicts` column against the truth of 41.**

- The density model says **43.7**. It is slightly over-counting, and it is in
  the right neighbourhood.
- YOLOv8n says **17.5**. It is seeing fewer than half the people present.
- The Haar cascade says **0.9** — *less than one face per image*, on images
  holding dozens of people.

The `corr` column is the second half of the story. Correlation with truth is
0.92 for the density model but 0.31, 0.09 and 0.26 for the three detectors.
The detectors are not merely miscalibrated — **they cannot even rank the
frames**. Told "which of these two platforms is busier", they guess.

**This is not a claim that YOLOv8n is a bad model.** It is a *detector*: it
needs a separable, resolvable person per output box, and at 640 px on a
platform of a hundred commuters most heads are 10–20 px and half of them are
occluded. It is answering a harder question than it is being scored on. The
comparison that matters is **detection vs density**, and on dense scenes
density wins.

## 2. The crossover — the finding worth quoting

A single average hides the real result. Split the same 150 frames by how many
people are actually in them:

| True count | n | mean truth | Ours MAE | YOLOv8n MAE | Winner |
|---|---:|---:|---:|---:|---|
| 1–15 | 25 | 10.3 | 6.30 | **3.44** | **YOLO** |
| 15–30 | 50 | 22.5 | **6.31** | 7.56 | ours |
| 30–60 | 49 | 37.6 | **7.02** | 14.33 | ours |
| 60+ | 26 | 112.3 | **22.75** | 92.54 | ours |
| **all** | 150 | 41.0 | **9.39** | 23.81 | ours |

- **Below ~15 people, the detector is genuinely better.** It localises
  individuals, needs no camera-matched training set, and its error does not
  grow with the scene. Our density model carries a floor of roughly 6 people
  of error even on near-empty frames, because it mistakes some textures for
  people.
- **From 15 people up the ranking flips and never comes back.** At 100+
  people YOLOv8n is wrong by **83%**; the density model by **20%**.

So the honest recommendation is not "use ours". It is **match the method to
the scene** — and know that the sparse case is exactly where a detector is
cheap and correct.

This also explains our weakest data source: Beijing-BRT is our worst result
precisely because it is the sparsest (mean 11.9 people), which is detector
territory.

## 3. Where the density model is strong and weak

Per source, same 150 images, shipped tuned model:

| Source | What it is | n | mean truth | MAE | NAE | corr |
|---|---|---:|---:|---:|---:|---:|
| Mall | indoor mall CCTV | 40 | 30.0 | **2.91** | 0.097 | 0.870 |
| FDST | fixed-camera surveillance | 45 | 24.6 | 4.80 | 0.195 | 0.818 |
| ShanghaiTech B | street scenes | 45 | 80.0 | 21.47 | 0.268 | 0.854 |
| Beijing-BRT | bus platforms, tiny heads | 20 | 11.9 | 6.88 | 0.576 | 0.372 |
| **all** | | 150 | 41.0 | **9.39** | 0.229 | **0.916** |

Plainly: **within 3–5 people on fixed-camera scenes of 20–40 people**, within
**~27% on dense street scenes**, and weak where heads are a few pixels across.

The error has a consistent shape (see `outputs/figures/accuracy_vs_truth.jpg`
after running `scripts/make_figures.py`): sparse frames are over-counted,
very dense ones under-counted — truth 198 comes out as 126. That is
regression toward the mean plus a hard ceiling: the training pool tops out at
198 people, so the forest has no leaf value above that to predict. Deeper
forests (200 trees at depth 18, 300 at depth 24) and both one- and
two-parameter frame calibrations moved MAE by less than 0.3, so **the limit is
the data and the cue set, not the regressor's capacity**.

## 4. Cost

| Model | ms/frame | FPS | Needs |
|---|---:|---:|---|
| Haar cascade | 45.8 | 21.9 | nothing — ships with OpenCV |
| HOG+SVM | 48.6 | 20.6 | nothing — ships with OpenCV |
| YOLOv8n | 59.6 | 16.8 | 13 MB ONNX download |
| Density model (ours) | 93.8 | 10.7 | 20 MB model, trained on matched data |

The detectors are **1.5–2× faster per frame** and answer an easier question
badly. Everything runs on one CPU-bound process with **no GPU**.

Timings move with machine load — the same code measured 120–200 ms/frame
while sharing the CPU with the benchmark, and an independent re-run on another
machine measured 149.9 ms/frame for the density model (see §7). Every number
in the table is from one quiet run. **Read these as relative cost on one
machine, not absolute throughput.**

## 5. What this is good for

The density model does not just produce a better number; it produces a
**different output**. Because it estimates per region, it yields a heatmap and
LOW / MEDIUM / HIGH levels **per zone** — not just *how many*, but *where*.
A detector that has missed 24 of 41 people cannot tell you which end of the
platform to open.

Useful today:
- **Fixed-camera scenes of 20–60 people** — mall, concourse, surveillance —
  where it lands within 3–5 people and ranks busyness reliably.
- **Relative load over time on one camera** — correlation 0.92 means "busier
  than an hour ago" is trustworthy even where the absolute count is not.
- **Zone-level crowding signals**, which is what the heatmap is for.

Not suitable for:
- **Safety or capacity decisions.** It is an estimate with a known ±9-person
  average error and a documented ceiling.
- **Counts far outside 3–198 people.** Extrapolation comes out low — shown,
  not hidden, in the failure analysis.
- **Sparse scenes under ~15 people.** Use a detector; it is both faster and
  more accurate there.

## 6. Negative results we are keeping

Reported because they constrain what anyone should try next.

1. **A sparse/dense hybrid does not work.** Switching between YOLO and the
   density model on **YOLO's own count** gives MAE 9.34 vs 9.39 — and that
   threshold was tuned *on the test set*, so the honest gain is zero. Blends
   are worse (30/70 → 9.77, 50/50 → 12.66). The reason: **YOLO reports a low
   count both when a scene is genuinely sparse and when it fails on a dense
   one**, so its output carries no information about which case you are in. A
   working hybrid needs an *independent* sparsity signal — mean blob size, or
   a calibrated head-size estimate.
2. **Adaptivity buys less than granularity.** At a matched region budget the
   adaptive quadtree beats a uniform grid by ~8% (11.77 vs 12.74; 9.28 vs
   10.10), but *coarser* partitions give lower count error regardless — a
   4×4 grid scores 8.37. The adaptive partition earns its place by producing
   an actionable heatmap at a given count accuracy, not by minimising MAE.
3. **Two cue groups cost accuracy.** The fixed perspective weight *costs*
   **1.07 MAE** and the still-image foreground proxy **0.64 MAE** across a pool
   of four cameras, because one fixed depth weight cannot fit four different
   camera geometries. Texture is worth **1.96 MAE** and colour **1.14**, while
   fractal (0.09) and the face cue (0.05) barely register. All six figures
   reproduced exactly on re-run — see §7.

## 7. Reproduction check (2026-12-02)

The comparison was re-run from scratch on a **different machine**, after
re-downloading all 750 images with `scripts/fetch_dataset.py` and reloading the
shipped `fusion_tuned` model. **Every accuracy figure reproduced exactly** —
to the last floating-point digit:

| Model | MAE (published) | MAE (re-run) | corr (published) | corr (re-run) |
|---|---:|---:|---:|---:|
| Density (tuned) | 9.39 | **9.39** | 0.9156008 | **0.9156008** |
| Density (all cues) | 12.27 | **12.27** | 0.8679933 | **0.8679933** |
| YOLOv8n | 23.81 | **23.81** | 0.3064075 | **0.3064075** |
| HOG+SVM | 37.27 | **37.27** | 0.0859613 | **0.0859613** |
| Haar faces | 40.13 | **40.13** | 0.2628786 | **0.2628786** |

The crossover table reproduced identically too (6.30 / 3.44, 6.31 / 7.56,
7.02 / 14.33, 22.75 / 92.54). That the frozen split in
`data/real_index.json` yields a test mean of 40.98 — matching the published
`gt_mean` — confirms the same 150 images were scored.

**The timings did not reproduce, and should not be read as hardware-independent.**
The re-run measured 149.9 ms/frame for the density model, 140.7 for YOLOv8n,
46.1 for Haar; the published table says 93.8 / 59.6 / 45.8. Two reasons: a
different CPU, and the re-run shared the machine with other work, which
inflates the heavier methods most (YOLO more than doubled while Haar barely
moved). The committed `outputs/comparison/` keeps the original quiet-run
timings. **Treat the accuracy columns as reproducible and the FPS columns as
indicative of relative cost on one machine**, not as absolute throughput.

The qualitative platform figure reproduced too. Regenerated from the
re-downloaded Wikimedia photo, `scripts/compare_methods.py` again reported
**density 86.4, YOLOv8n 20 detections, Haar 0 detections** — the three numbers
the pitch leads with.

### The full benchmark reproduced too

`scripts/benchmark.py --real data/real` was re-run on the same machine (600
train / 150 test, 80 trees, 640 px). **All 20 accuracy rows reproduced
exactly** — MAE, MSE, RMSE, NAE and mean regions per frame, every baseline and
every ablation. The three results the argument rests on:

| Claim | Published | Re-run |
|---|---:|---:|
| adaptive, all cues | 11.77 | **11.77** |
| fixed grid 16x16 (matched budget) | 12.74 | **12.74** |
| fixed grid 4x4 | 8.37 | **8.37** |
| split threshold 0.6 | 9.28 (77.1 regions) | **9.28 (77.1)** |
| max depth 4 / 5 / 7 | 11.78 / 11.77 / 11.77 | **11.78 / 11.77 / 11.77** |

Cue values, as (ablated MAE − full MAE), so positive means the cue **helps**:

| Cue group | Worth |
|---|---:|
| texture | **+1.96** |
| colour | **+1.14** |
| fractal | +0.09 |
| face | +0.05 |
| foreground (still-image proxy) | **−0.64** (costs accuracy) |
| perspective (fixed weight) | **−1.07** (costs accuracy) |

The depth sweep is worth reading carefully: depth 5 and 7 give *identical*
MAE **and identical region counts** (240.8), so the variance criterion stops
the tree well before the depth cap — the cap is not what is binding. Depth 4
does bind (100.9 regions) and still scores 11.78, which is the granularity
point again.

### Why the timing columns of that re-run are not usable

They are not reported here, because the run contains its own disproof:
`full` and `split thr 0.35` are **the same configuration** (0.35 is the
default), and they measured **151.6** and **389.6** ms/frame in the same run —
2.6x apart. On the published quiet run the same pair came out at 121.7 and
122.8.

One row recorded an absurd **73,942 ms/frame** for `cue: texture+fractal
only`. That is a measurement artifact, not a slow configuration: the machine
suspended mid-run and the sleep time was attributed to the frame being timed.
Re-timing that exact config directly gives a **103.9 ms median — faster than
`full` at 140.4 ms**, which is what you would expect, since it *disables* two
cue groups. Nothing can be concluded from timings taken on a machine that may
sleep; use a quiet, pinned run.

A practical note for anyone re-running it: `scikit-learn` must be installed to
load the shipped `fusion_*.joblib` models — they pickle sklearn estimators.
See [requirements.txt](requirements.txt).

## 8. Honest limits on the whole comparison

- A modern deep crowd-**counting** network (MCNN, CSRNet) would beat MAE 9.39
  on this data, probably by 2–3×. The claim here is **not** parity with the
  state of the art. It is that a fully explainable, GPU-free classical
  pipeline reaches NAE 0.23 and correlation 0.92 across a four-dataset mix
  while showing its reasoning region by region — and beats every detector we
  could run, including a real deep one.
- Only YOLOv8n was tested as the deep detector, at one confidence threshold
  (0.25) and one input size (640).
- 150 test images is enough to separate 9.39 from 23.81; it is not enough to
  split the two density variants with confidence.
- The qualitative platform figures have **no ground truth**. They show what
  each method does, not which number is right.
