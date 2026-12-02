# When the crowd grows, the boxes disappear

## 1. The hook

> Show the platform figure. Ask: **"How many people are on this platform?"**
> Then: *"A face detector says zero. A state-of-the-art person detector says
> twenty. There are about eighty-six."*

![One platform, three methods](pitch_assets/platform_three_way.jpg)

That gap is not a bug in anyone's model. It is **what detection does when a
scene stops providing resolvable people** — and it means a count built on
detections reports a packed platform as half empty. The failure is silent,
and it fails in the direction that matters: it makes a crowded place look
safe.

## 2. The problem, stated once

A detector counts what it can **localise**. It needs a separable, resolvable
person per output box. At 640 px on a crowded platform, heads are 10–20 px
and half of them are occluded, so most people never produce a box.

So we stopped asking *"where is each person?"* and asked **"how many people
are in this region?"** — counting by regression instead of by detection. That
is the whole idea, and the rest is measuring whether it works.

## 3. Three models, one question, one run

**How many people are in the frame?** All three scored on the **same 150
labelled images**, same 640 px width, same CPU, same process. Ground truth
averages **41.0 people** per image.

| Model | Counts | MAE ↓ | It predicts | Ranks frames (corr) |
|---|---|---:|---:|---:|
| Haar faces | frontal faces | 40.13 | **0.9** | 0.26 |
| YOLOv8n | visible people | 23.81 | 17.5 | 0.31 |
| **Density model (ours)** | people per region | **9.39** | **43.7** | **0.92** |

**Read the third column against 41.** Haar finds *less than one face per
image*. YOLOv8n sees fewer than half the people. Ours says 43.7 — an error of
about 23%, and **60% lower MAE than YOLOv8n**.

**The fourth column is the one that lands.** Correlation with truth is 0.92
for ours and ~0.3 for the detectors. Asked "which of these two platforms is
busier", the detectors *guess*. That is the difference between a number you
can act on and a number you cannot.

Cost: ours runs at **10.7 FPS** against YOLO's 16.8 — on **one CPU, no GPU**.
We are ~1.5× slower per frame and answer a question the detectors cannot.
(Throughput is machine-dependent; the accuracy figures reproduce exactly, the
FPS figures do not — [RESULTS.md §7](RESULTS.md).)

## 4. The crossover — lead with this, it is what makes the pitch credible

A single average would be a half-truth. Split the same frames by how crowded
they actually are:

| True count | n | Ours | YOLOv8n | Winner |
|---|---:|---:|---:|---|
| 1–15 | 25 | 6.30 | **3.44** | **YOLO** |
| 15–30 | 50 | **6.31** | 7.56 | ours |
| 30–60 | 49 | **7.02** | 14.33 | ours |
| 60+ (mean 112) | 26 | **22.75** | 92.54 | ours |

**Below about 15 people, the detector wins and we say so.** It localises
individuals, needs no camera-matched training data, and its error does not
grow with the scene. **From 15 people up the ranking flips and never comes
back** — at 100+ people YOLO is wrong by 83%, we are wrong by 20%.

The conclusion is not "use ours". It is **match the method to the scene** —
and the scenes where counting is hardest and matters most are the ones
detection abandons.

## 5. Why it is useful, beyond a better number

The density model estimates **per region**, so it returns a **heatmap and
LOW / MEDIUM / HIGH per zone** — not just *how many*, but **where**. A
detector that missed 24 of 41 people cannot tell you which end of the
platform to open.

Concretely useful today:

- **Fixed-camera scenes of 20–60 people** — mall, concourse, surveillance:
  within **3–5 people** (Mall MAE 2.91).
- **Relative load over time on one camera** — correlation 0.92 makes "busier
  than an hour ago" trustworthy even where the absolute count is not.
- **Zone-level crowding signals** for where to direct attention.

And it is **explainable and cheap**: classical image processing plus a small
random forest, on a CPU, with every cue's contribution measured in the
ablations. You can point at a region and say which cue drove its count.

## 6. What we will not claim

Saying this out loud is what makes the rest believable:

- **A deep crowd-*counting* network (MCNN, CSRNet) would beat our 9.39**,
  probably by 2–3×. Our claim is not state-of-the-art accuracy. It is
  explainable, GPU-free, and better than **every detector we could run —
  including a real deep one**.
- **Not for safety or capacity decisions.** ±9 people average error, with a
  documented ceiling: the training pool tops out at 198 people, so denser
  crowds come out low.
- **The contribution is not a new method.** Every cue is established work.
  What is ours is the **controlled, reproducible comparison**: does
  variance-driven splitting beat a fixed grid at equal compute, and what does
  a classical pipeline really cost and deliver?
- **A hybrid switch does not work, and we report it.** Switching on YOLO's own
  count gives 9.34 vs 9.39 with the threshold tuned *on the test set* — a real
  gain of zero. YOLO reports a low count both when a scene is sparse and when
  it fails on a dense one, so its output cannot tell you which case you are
  in.

## 7. 60-second talk track

> "How many people are on this platform? A face detector says zero. YOLOv8n
> says twenty. There are about eighty-six.
>
> That is not a broken model — it is what detection does when a scene stops
> giving you resolvable people. And it fails in the dangerous direction: a
> packed platform looks empty.
>
> So we stopped asking *where is each person* and asked *how many are in this
> region*. We split the frame with an adaptive quadtree — it gets fine where
> the image is busy and stays coarse where it is uniform — describe each region
> with cheap classical cues, correct for perspective, and let a small random
> forest turn that into a count.
>
> On 150 labelled images, averaging 41 people: the face detector was off by 40,
> YOLOv8n by 24, and ours by **9.4**. More telling, our correlation with the
> truth is 0.92 against YOLO's 0.31 — the detectors cannot even tell you which
> platform is busier.
>
> One honest caveat, and it is the interesting part: **under about 15 people,
> YOLO beats us** — 3.4 against 6.3. Above 15 the ranking flips and never comes
> back. So the real lesson is to match the method to the scene.
>
> And because we estimate per region, we return a heatmap — not just how many,
> but *where*. On a CPU, with no GPU, fully explainable. Everything is
> reproducible: one script scores all three models on the same frames in the
> same run."

## 8. Demo order

1. **Platform figure.** Ask which count they trust. Let the zero land.
2. **Three-model table.** Point at the `predicts` column against 41, then at
   correlation. One sentence on MAE.
3. **The crossover table.** Concede the sparse case out loud — this is where
   you earn the room.
4. **The heatmap** (`scripts/run_image.py <photo> --surface`): *where*, not
   just *how many*.
5. **Live baseline** (`python face_crowd.py`): the detect → count → alert loop
   in ~100 lines, and a visible demonstration of the failure mode that started
   the talk.

## 9. If they ask

| Question | Answer |
|---|---|
| "Why not just use a deep counting model?" | It would be more accurate. We wanted a CPU-only, explainable pipeline and a controlled measurement of what that costs. Numbers are in [RESULTS.md](RESULTS.md). |
| "Is the quadtree actually worth it?" | At a matched region budget it beats a uniform grid by ~8%. But coarser partitions give lower *count* error regardless — the quadtree earns its place by producing an actionable heatmap at a given accuracy, not by minimising MAE. |
| "How do we know it is not overfitted?" | 150 held-out images from four different benchmarks, no training overlap. Per-source results are reported separately, including our worst source. |
| "What is the error shape?" | Sparse frames over-counted, very dense under-counted (truth 198 → 126). Regression to the mean plus a training ceiling. Deeper forests moved MAE < 0.3, so the limit is the data and cues, not the regressor. |
| "Can we trust it for safety?" | No. It is an estimate with ±9 average error. LOW/MEDIUM/HIGH are thresholds on an estimate, not a safety assessment. |

---

**Sources.** All numbers from `scripts/compare_methods.py` on the 150-image
held-out split; raw output in
[`outputs/comparison/comparison.md`](outputs/comparison/comparison.md) and
`comparison.json`. Method: [METHODOLOGY.md](METHODOLOGY.md). Full analysis:
[docs/report.md](docs/report.md).

Platform photo: [Nori Norisa, Wikimedia Commons, CC BY 2.0](https://commons.wikimedia.org/wiki/File:Kumagaya_Station_platform_2017-07-05.jpg).
The platform image has **no ground truth** — it shows what each method does,
not which number is correct.
