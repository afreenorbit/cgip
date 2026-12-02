# Domain knowledge and data requirement specification

*Deliverable 1 of the mini-project plan (the syllabus asks for this explicitly).*

## 1. Domain

Crowd density estimation supports crowd-safety decisions: platform and
concourse management at stations, gate control at stadiums, queue management
at bus terminals, and event monitoring. The operational question is rarely
"exactly how many people are here" but "which zone is getting dangerous, and
is it getting worse". That is why the system outputs **a per-zone density
level (LOW / MEDIUM / HIGH) and a heatmap**, with the count as a supporting
number.

Domain facts that drive the design:

| Fact | Consequence for the method |
|---|---|
| Cameras look along the ground, so people far away are small and dense in pixels | a perspective weight per pixel (`crowdq/perspective.py`) |
| Crowds are clumped: most of a frame is empty floor, sky or wall | spend computation only where the image is ambiguous → adaptive quadtree |
| Heads occlude each other above ~2-3 people/m²; bodies do not stay separable | counting by detection fails in dense zones; density regression degrades gracefully |
| Deployment is on existing CCTV hardware / an ordinary CPU | classical cues, integral images, no GPU |
| Operators must justify an alarm | every cue is explainable (edges, foreground, blobs, texture, faces) |

## 2. What the system needs as input

| Requirement | Value used here |
|---|---|
| Input | single images or video frames, colour or grey, ≥ 360 px wide |
| Working resolution | resized to `work_width` (default 640 for evaluation, 960 for stills) |
| Camera | static or slowly moving; a fixed camera additionally enables the MOG2 foreground cue |
| View | oblique view of a ground plane (the usual CCTV geometry) |
| Calibration | optional. Without it, a linear depth weight (`far_gain`); with four ground points, a homography weight map |
| Frame rate | any; the background model needs ~50 frames to settle |

## 3. Ground-truth requirement

Training the fusion regressor needs **per-region** counts, so the annotation
format must be *head points*, not just a total:

```
image.jpg      ->  N x 2 (or N x 3 with head size) array of head positions
```

A region's label is then the number of annotated heads inside it. A dataset
that provides only a frame total can still be used for evaluation, and for
training a linear fusion model, but not for per-region supervision.

Quantities needed:

* ≥ 300 annotated images for training, covering the density range of the
  target site (here: 600 train / 150 validation).
* Scenes from more than one camera and more than one density level, otherwise
  the regressor memorises one scene.
* For evaluation: images unseen in training, from the same domain.

## 4. Data actually used in this repository

| Set | What it is | Source | Ground truth |
|---|---|---|---|
| `data/real` (750 images) | mixed pool of four standard benchmarks: **ShanghaiTech part B** (streets), **Mall** (indoor mall CCTV), **FDST** (surveillance scenes), **Beijing-BRT** (bus rapid-transit platforms) | Hugging Face `Bach8/crowd-counting-mixed-dataset`, `data/mixed/pool_900`, fetched by `scripts/fetch_dataset.py` | exact head points (`.npy`, x, y, head size) |
| `data/online` (~42 images) | freely licensed photographs of real crowds: railway platforms, buses and bus stops, metro, airports, stadiums, markets, protests, beaches | Wikimedia Commons, fetched by `scripts/fetch_images.py`; licence and author stored in `credits.json` | none — used for qualitative and speed testing only |
| `data/demo_clip.mp4` | synthetic walking crowd, fixed camera | `scripts/make_demo_clip.py` | exact per-frame counts |
| synthetic scenes | generated crowds with perspective and clustering | `crowdq.datasets.synth_dataset` | exact head points |

The Mall and ShanghaiTech part B sets named in the project plan are both
inside `data/real`; Beijing-BRT adds the transport scenario, and FDST adds
fixed-camera surveillance.

## 5. Pre-processing requirements

1. Resize to the working width (keeps cue scales comparable between datasets).
2. Gaussian or median blur (kernel 5) before edge detection, to stop sensor
   noise being counted as texture.
3. Canny (60/150) for the fine edge map, Canny on a half-scale pyramid level
   for the coarse map; their ratio is the only scale cue the system has.
4. Foreground: MOG2 for video; for a still image, a large-median background
   estimate with the same morphology clean-up.

## 6. Privacy and ethics

The method produces counts and densities, never identities: no face
recognition, no tracking of individuals, no storage of crops. The Haar cue
only counts face-like patterns and keeps centres, which are discarded with
the frame. All test imagery is either synthetic, a public research dataset,
or freely licensed with attribution recorded in `data/online/credits.json`.

## 7. Known data gaps (stated openly)

* No annotated video from the deployment site, so the MOG2 path is validated
  on a synthetic clip rather than on real CCTV.
* No images of extremely dense crowds (> ~600 people per frame) with ground
  truth in the pool, so counts in that range are extrapolation - this shows
  up directly in the failure cases.
* Night, rain and heavy backlight are under-represented.
