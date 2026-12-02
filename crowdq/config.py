"""Configuration for the whole pipeline (single place to run ablations from)."""
from dataclasses import dataclass, field, asdict, replace
from typing import List
import json


@dataclass
class Config:
    # ---- preprocessing -------------------------------------------------
    work_width: int = 960          # frames are resized to this width (0 = native)
    blur: str = "gaussian"         # 'gaussian' | 'median' | 'none'
    blur_ksize: int = 5
    edge: str = "canny"            # 'canny' | 'sobel'
    canny_lo: int = 60
    canny_hi: int = 150
    integral_downscale: int = 2    # build the integral images at 1/k scale

    # ---- adaptive quadtree ---------------------------------------------
    min_depth: int = 2             # always split down to this depth
    max_depth: int = 6             # never split past this depth
    split_threshold: float = 0.35  # child-density spread / frame mean -> split
    min_region_px: int = 12        # a region narrower/shorter than this is a leaf
    adaptive: bool = True          # False -> uniform fixed grid at `fixed_depth`
    fixed_depth: int = 4           # grid is 4**fixed_depth cells when adaptive=False

    # ---- perspective ----------------------------------------------------
    use_perspective: bool = True
    perspective_far_gain: float = 3.0   # weight at the top row vs 1.0 at the bottom
    horizon_frac: float = 0.0           # rows above this fraction are capped at far_gain

    # ---- cues ------------------------------------------------------------
    use_foreground: bool = True    # MOG2 (video) / background-proxy (single image)
    use_fractal: bool = True       # box-counting fractal dimension of the edge map
    use_texture: bool = True       # Laplacian energy, gradient + intensity statistics
    use_face: bool = True          # Haar frontal-face / upper-body cue
    use_colour: bool = True        # saturation / excess-green / chroma spread
    face_scale: float = 1.15
    face_min_neighbors: int = 5
    face_detect_width: int = 320   # Haar runs on a width-capped copy (0 = native)
    use_upperbody: bool = False    # add the Haar upper-body cascade (slower)

    # ---- fusion -----------------------------------------------------------
    regressor: str = "rf"          # 'rf' | 'ridge'
    rf_trees: int = 150
    rf_max_depth: int = 12

    # ---- density levels ----------------------------------------------------
    # persons per 10k perspective-corrected pixels
    low_medium: float = 0.8
    medium_high: float = 2.5

    ablation_tag: str = "full"

    # ------------------------------------------------------------------
    def cue_flags(self) -> List[str]:
        on = ["edges"]
        if self.use_foreground:
            on.append("foreground")
        if self.use_fractal:
            on.append("fractal")
        if self.use_texture:
            on.append("texture")
        if self.use_face:
            on.append("face")
        if self.use_colour:
            on.append("colour")
        if self.use_perspective:
            on.append("perspective")
        return on

    def variant(self, **kw) -> "Config":
        return replace(self, **kw)

    def to_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(asdict(self), fh, indent=2)

    @staticmethod
    def from_json(path: str) -> "Config":
        with open(path, encoding="utf-8") as fh:
            return Config(**json.load(fh))
