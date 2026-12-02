# Pitch guide (7 slides, 5-7 minutes)

Lead with the problem, not the algorithm. Everything below maps to something
this repository can actually show on screen.

## 30-second opener

> "Crowd safety systems usually need a GPU and a black-box deep model. We
> built a crowd density estimator that runs on an ordinary laptop CPU, shows
> exactly why it made each decision, and spends computation only where the
> crowd is complicated. It reuses the core techniques from this course: edge
> detection, geometric transforms, recursive subdivision, and graphics
> visualisation."

## Slide flow

| # | Show | Asset in this repo | Why it lands |
|---|---|---|---|
| 1. Problem | a packed railway platform, then ask "how many, and which end is dangerous?" | `data/online/Kumagaya_Station_platform_2017_07_05.jpg` | creates a need |
| 2. Idea | one diagram: frame -> adaptive quadrants -> cues per region -> heatmap | `outputs/figures/hero_adaptive_vs_grid.jpg` (panel: input, cues, adaptive, grid) | makes the idea visible in 10 seconds |
| 3. Live demo | the clip with the crowd building up and draining, heatmap and LOW/MEDIUM/HIGH moving, adaptive next to fixed grid | `outputs/demo_adaptive.mp4` (`scripts/run_video.py --side-by-side`) | proof beats claims |
| 3b. Three-way | the same platform through ours, YOLOv8n and Haar | `outputs/comparison/*_three_way.jpg` | one picture kills the "why not YOLO" question |
| 4. Results | one table: ours 9.39 MAE against YOLOv8n 23.81, HOG 37.27, Haar 40.13 on the same 150 frames; and ours 11.77 against 12.74 for a fixed grid of the same size | `outputs/comparison/comparison.md`, `outputs/benchmark_real/results.md` | shows rigour and an honest trade-off |
| 5. Ablation + failures | what each cue contributes; the three failure images | `results.md` ablation table, `outputs/figures/failure_cases.jpg` | signals maturity |
| 6. Syllabus link | the stage-to-program table | `README.md` section 2 | answers "how does this relate to the course" |
| 7. Future work | learned split criterion, per-site calibration, edge deployment | - | shows direction |

Keep the 3D density surface (`outputs/figures/hero_density_surface.png`) as
the closing image: it is drawn with nothing but OpenCV polygon fills and a
perspective divide, which is exactly the 3D graphics part of the syllabus.

## Likely questions and the answers this project can defend

| Question | Answer |
|---|---|
| Is this novel? | No single cue is. Edge/texture density, perspective normalisation, fractal dimension, background subtraction and Haar cues are all established, and adaptive quadtrees already appear in deep crowd counting. What we contribute is a controlled comparison: adaptive splitting versus a fixed grid at matched region budgets, with the cost measured on a CPU, plus an ablation of every cue. |
| Why not just use YOLO? | We ran it. YOLOv8n through OpenCV's DNN module scores MAE 23.81 against our 9.39 on the same 150 ground-truth frames, and reports 17.5 people where there are 41 - detection needs a resolvable person per box and a crowd does not give you one. The Haar cascade from Program 10 scores 40.13, finding fewer than one face per frame. A deep *counting* network (not a detector) would beat us; it would also need a GPU and would not explain itself region by region. |
| When would you use YOLO instead? | Below about 15 people per frame, and we measured it: YOLOv8n scores MAE 3.44 there against our 6.30. From 15 up we win, and by 100+ people it is 22.75 against 92.54. We also tried switching between the two on YOLO's own count and it gained nothing, because YOLO reports a low count both when a scene is sparse and when it fails on a dense one. |
| Where does it fail? | Three documented cases: dense texture with no people (an empty carriage interior scores ~25), crowds far outside the training range (a stadium audience of thousands is reported as ~320), and vegetation or signage competing with the real queue. All three are in `failure_cases.jpg`, and all three are shown openly. |
| How did you get ground truth? | 750 images from four standard benchmarks with head-point annotations (ShanghaiTech B, Mall, FDST, Beijing-BRT). The freely licensed web photographs have no ground truth and are used only for behaviour and speed. |
| What does each cue add? | Measured by retraining without it: texture is worth 1.96 MAE, colour 1.14, fractal 0.09, the Haar face cue 0.05. The fixed perspective weight and the still-image foreground proxy each *cost* about 1 MAE on a mix of four cameras, which is an argument for per-site calibration, and we say so. |
| What did each member do? | Use the module split in the plan; every member should be able to walk the whole pipeline at a high level: `cues.py` -> `quadtree.py` -> `model.py` -> `visualize.py`. |

## Rules we kept

* No number appears that was not produced by a run on this machine
  (`scripts/benchmark.py` regenerates every table).
* Every test photograph is freely licensed, with author and licence recorded
  in `data/online/credits.json`.
* The demo video is recorded and in the repository, in case the live demo
  fails during the examination.
