"""Adaptive Classical Crowd Density Estimation.

Classical (non-deep) crowd density estimation built from lab-syllabus
primitives: blur/edges, recursive quadrant subdivision, 2D geometric
(perspective) weighting, background subtraction, Haar face cues, a small
regressor for fusion, and OpenCV heatmap visualisation.
"""
from .config import Config
from .pipeline import CrowdDensityEstimator, Region, Result

__all__ = ["Config", "CrowdDensityEstimator", "Region", "Result"]
__version__ = "1.0.0"
