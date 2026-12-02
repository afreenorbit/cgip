"""Metrics, baselines and ablations.

Metrics follow the plan: MAE and MSE/RMSE on the frame count, FPS on CPU,
and the mean number of regions evaluated per frame (where adaptive
splitting is supposed to save work).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np

from .config import Config
from .datasets import Sample
from .model import DensityRegressor
from .pipeline import CrowdDensityEstimator
from .training import train_model


@dataclass
class Metrics:
    name: str
    mae: float
    mse: float
    rmse: float
    nae: float          # normalised absolute error (MAE / mean GT)
    fps: float
    ms_per_frame: float
    mean_regions: float
    n_images: int

    def row(self) -> str:
        return (f"{self.name:<28} {self.mae:>7.2f} {self.mse:>9.1f} {self.rmse:>7.2f} "
                f"{self.nae:>7.3f} {self.mean_regions:>8.1f} {self.ms_per_frame:>8.1f} "
                f"{self.fps:>7.1f}")

    @staticmethod
    def header() -> str:
        head = (f"{'method':<28} {'MAE':>7} {'MSE':>9} {'RMSE':>7} {'NAE':>7} "
                f"{'regions':>8} {'ms/frm':>8} {'FPS':>7}")
        return head + "\n" + "-" * len(head)


def evaluate(samples: List[Sample], cfg: Config, model, name: str,
             warmup: int = 1) -> Metrics:
    est = CrowdDensityEstimator(cfg, model=model)
    preds, gts, regions, times = [], [], [], []
    for i, s in enumerate(samples):
        s = s.scaled(cfg.work_width)
        t0 = time.perf_counter()
        res = est.estimate(s.image)
        dt = time.perf_counter() - t0
        if i >= warmup:
            times.append(dt)
        preds.append(res.total)
        gts.append(float(getattr(s, "known_count", s.count)))
        regions.append(res.n_regions)
    p = np.asarray(preds, float)
    g = np.asarray(gts, float)
    err = p - g
    ms = float(np.mean(times) * 1000) if times else 0.0
    return Metrics(
        name=name,
        mae=float(np.mean(np.abs(err))),
        mse=float(np.mean(err ** 2)),
        rmse=float(np.sqrt(np.mean(err ** 2))),
        nae=float(np.mean(np.abs(err)) / max(1e-6, g.mean())),
        fps=(1000.0 / ms) if ms > 0 else float("inf"),
        ms_per_frame=ms,
        mean_regions=float(np.mean(regions)),
        n_images=len(samples),
    )


# ----------------------------------------------------------------------
# baselines and ablations
# ----------------------------------------------------------------------
def baseline_configs(base: Config) -> Dict[str, Config]:
    """(a) fixed grids at matched compute, (b) each cue alone."""
    out: Dict[str, Config] = {
        "ours (adaptive, all cues)": base.variant(adaptive=True, ablation_tag="full"),
    }
    # 32x32 and finer is left out on purpose: 1024 cells per image means
    # ~770k training regions, where fitting the forest costs hours and adds
    # nothing the 4/8/16 trend does not already show
    for d in (2, 3, 4):
        out[f"fixed grid {2**d}x{2**d}"] = base.variant(
            adaptive=False, fixed_depth=d, ablation_tag=f"grid{d}")
    out["cue: edges only"] = base.variant(
        use_foreground=False, use_fractal=False, use_texture=False,
        use_face=False, ablation_tag="edges_only")
    out["cue: foreground only"] = base.variant(
        use_fractal=False, use_texture=False, use_face=False,
        ablation_tag="fg_only")       # edges stay: they drive the split
    out["cue: texture+fractal only"] = base.variant(
        use_foreground=False, use_face=False, ablation_tag="tex_only")
    return out


def ablation_configs(base: Config) -> Dict[str, Config]:
    out = {
        "full": base,
        "no perspective": base.variant(use_perspective=False, ablation_tag="no_persp"),
        "no fractal": base.variant(use_fractal=False, ablation_tag="no_fractal"),
        "no texture": base.variant(use_texture=False, ablation_tag="no_texture"),
        "no face cue": base.variant(use_face=False, ablation_tag="no_face"),
        "no foreground": base.variant(use_foreground=False, ablation_tag="no_fg"),
        "no colour": base.variant(use_colour=False, ablation_tag="no_colour"),
    }
    for thr in (0.20, 0.35, 0.60):
        out[f"split thr {thr}"] = base.variant(split_threshold=thr,
                                               ablation_tag=f"thr{thr}")
    for d in (4, 5, 7):
        out[f"max depth {d}"] = base.variant(max_depth=d, ablation_tag=f"depth{d}")
    return out


def run_study(train_samples: List[Sample], test_samples: List[Sample],
              configs: Dict[str, Config], verbose: bool = True,
              max_rows: int = 250_000) -> List[Metrics]:
    """Train one regressor per configuration, then evaluate it."""
    rows: List[Metrics] = []
    for name, cfg in configs.items():
        if verbose:
            print(f"[study] {name}", flush=True)
        model = train_model(train_samples, cfg, verbose=False, max_rows=max_rows)
        rows.append(evaluate(test_samples, cfg, model, name))
        if verbose:
            print("        " + rows[-1].row(), flush=True)
    return rows


def table(rows: List[Metrics]) -> str:
    return Metrics.header() + "\n" + "\n".join(r.row() for r in rows)


def to_dicts(rows: List[Metrics]) -> List[dict]:
    return [asdict(r) for r in rows]
