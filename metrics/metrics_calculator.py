"""
metrics_calculator.py
Core quantitative evaluation metrics for Panorama Image Stitching:
1. Corner Mean Reprojection Error (MRE) in pixels
2. Grid Dense Reprojection Error (MRE_dense)
3. Normalized Homography Matrix Frobenius Error
4. Overlap Image Quality: PSNR (Peak Signal-to-Noise Ratio) & SSIM (Structural Similarity)
"""

import numpy as np
from PIL import Image


def normalize_homography(H: np.ndarray) -> np.ndarray:
    """Normalize 3x3 Homography so that H[2, 2] == 1.0 (projective equivalence)."""
    H = np.asarray(H, dtype=np.float64).reshape((3, 3))
    if abs(H[2, 2]) > 1e-12:
        return H / H[2, 2]
    # Fallback to Frobenius norm normalization if H[2, 2] is zero
    norm = np.linalg.norm(H, "fro")
    return H / (norm if norm > 1e-12 else 1.0)


def homography_frobenius_error(H_pred: np.ndarray, H_gt: np.ndarray) -> float:
    """
    Computes || H_pred_norm - H_gt_norm ||_F
    Both matrices are normalized so H[2, 2] = 1.0 before comparison.
    """
    Hp = normalize_homography(H_pred)
    Hg = normalize_homography(H_gt)
    return float(np.linalg.norm(Hp - Hg, "fro"))


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """
    Project 2D points (N, 2) using 3x3 Homography matrix H.
    p' = H * [x, y, 1]^T
    Returns projected 2D points (N, 2).
    """
    H = normalize_homography(H)
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts.reshape(1, 2)
    N = pts.shape[0]

    # Convert to homogeneous coordinates (3, N)
    ones = np.ones((N, 1), dtype=np.float64)
    homogeneous = np.hstack([pts, ones]).T  # (3, N)

    proj = H @ homogeneous  # (3, N)
    w = proj[2, :]
    # Avoid division by zero
    w = np.where(np.abs(w) < 1e-9, 1e-9, w)
    x_proj = proj[0, :] / w
    y_proj = proj[1, :] / w

    return np.vstack([x_proj, y_proj]).T


def corner_reprojection_error(H_pred: np.ndarray, H_gt: np.ndarray, width: int, height: int) -> dict:
    """
    Computes Euclidean error between projected 4 corners of Image B using H_pred vs H_gt.
    Corners: (0, 0), (W-1, 0), (W-1, H-1), (0, H-1).
    Returns:
        {
            'mean_corner_error_px': float,
            'max_corner_error_px': float,
            'corner_errors_px': list[float]
        }
    """
    corners = np.array([
        [0.0, 0.0],
        [float(width - 1), 0.0],
        [float(width - 1), float(height - 1)],
        [0.0, float(height - 1)],
    ], dtype=np.float64)

    proj_gt = project_points(H_gt, corners)
    proj_pred = project_points(H_pred, corners)

    errors = np.linalg.norm(proj_pred - proj_gt, axis=1)
    return {
        "mean_corner_error_px": float(np.mean(errors)),
        "max_corner_error_px": float(np.max(errors)),
        "corner_errors_px": [float(e) for e in errors],
    }


def grid_reprojection_error(H_pred: np.ndarray, H_gt: np.ndarray, width: int, height: int, step: int = 40) -> dict:
    """
    Computes Mean Reprojection Error across a dense uniform grid of points.
    """
    xs = np.arange(0, width, step, dtype=np.float64)
    ys = np.arange(0, height, step, dtype=np.float64)
    grid_x, grid_y = np.meshgrid(xs, ys)
    grid_pts = np.vstack([grid_x.ravel(), grid_y.ravel()]).T

    proj_gt = project_points(H_gt, grid_pts)
    proj_pred = project_points(H_pred, grid_pts)

    errors = np.linalg.norm(proj_pred - proj_gt, axis=1)
    return {
        "mean_grid_error_px": float(np.mean(errors)),
        "median_grid_error_px": float(np.median(errors)),
        "p90_grid_error_px": float(np.percentile(errors, 90)),
        "max_grid_error_px": float(np.max(errors)),
        "num_grid_points": len(errors),
    }


def compute_psnr(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray | None = None) -> float:
    """
    Computes Peak Signal-to-Noise Ratio (PSNR) in dB between two images (RGB uint8 or float [0, 255]).
    If mask is provided (boolean or uint8 > 0), only computes over mask.
    """
    arr1 = np.asarray(img1, dtype=np.float64)
    arr2 = np.asarray(img2, dtype=np.float64)

    if mask is not None:
        valid = (mask > 0)
        if not np.any(valid):
            return 0.0
        mse = np.mean((arr1[valid] - arr2[valid]) ** 2)
    else:
        mse = np.mean((arr1 - arr2) ** 2)

    if mse < 1e-10:
        return 100.0  # Identical images
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def compute_ssim(img1: np.ndarray, img2: np.ndarray, mask: np.ndarray | None = None) -> float:
    """
    Computes Mean Structural Similarity Index (SSIM) between two images.
    Pure NumPy implementation without requiring external OpenCV or SciPy.
    """
    arr1 = np.asarray(img1, dtype=np.float64)
    arr2 = np.asarray(img2, dtype=np.float64)

    # Convert to grayscale if RGB
    if arr1.ndim == 3 and arr1.shape[2] == 3:
        arr1 = 0.299 * arr1[:, :, 0] + 0.587 * arr1[:, :, 1] + 0.114 * arr1[:, :, 2]
    if arr2.ndim == 3 and arr2.shape[2] == 3:
        arr2 = 0.299 * arr2[:, :, 0] + 0.587 * arr2[:, :, 1] + 0.114 * arr2[:, :, 2]

    if mask is not None:
        valid = (mask > 0)
        if not np.any(valid):
            return 0.0
        x = arr1[valid]
        y = arr2[valid]
    else:
        x = arr1.ravel()
        y = arr2.ravel()

    mu_x = np.mean(x)
    mu_y = np.mean(y)
    sigma_x2 = np.var(x)
    sigma_y2 = np.var(y)
    sigma_xy = np.cov(x, y)[0, 1] if len(x) > 1 else 0.0

    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2

    numerator = (2 * mu_x * mu_y + C1) * (2 * sigma_xy + C2)
    denominator = (mu_x ** 2 + mu_y ** 2 + C1) * (sigma_x2 + sigma_y2 + C2)

    if denominator < 1e-12:
        return 1.0 if abs(numerator) < 1e-12 else 0.0
    return float(numerator / denominator)
