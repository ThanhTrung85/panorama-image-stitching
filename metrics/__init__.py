"""
Evaluation Metrics Package for Panorama Image Stitching
"""

from .metrics_calculator import (
    normalize_homography,
    homography_frobenius_error,
    project_points,
    corner_reprojection_error,
    grid_reprojection_error,
    compute_psnr,
    compute_ssim,
)
from .synthetic_generator import generate_synthetic_pair, build_synthetic_homography

__all__ = [
    "normalize_homography",
    "homography_frobenius_error",
    "project_points",
    "corner_reprojection_error",
    "grid_reprojection_error",
    "compute_psnr",
    "compute_ssim",
    "generate_synthetic_pair",
    "build_synthetic_homography",
]
