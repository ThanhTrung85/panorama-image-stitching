"""
synthetic_generator.py
Generates Synthetic Image Pairs with Mathematically Exact Ground Truth Homography (H_gt).

Workflow:
1. Load a high-quality reference photo (Image A).
2. Construct a known projective transformation matrix H_gt (mapping Image B -> Image A).
3. Warp Image A using H_gt_inv to generate Image B.
4. Save Image A (left.jpg), Image B (right.jpg), H_gt (H_ground_truth.txt), and ground truth panorama.
"""

import json
import math
from pathlib import Path
import numpy as np
from PIL import Image


def build_synthetic_homography(
    difficulty: str = "medium",
    width: int = 1280,
    height: int = 720,
) -> np.ndarray:
    """
    Constructs a 3x3 projective transformation matrix H_gt mapping points from Image B to Image A:
        p_A ~ H_gt * p_B
    """
    center_x = width / 2.0
    center_y = height / 2.0

    if difficulty == "easy":
        # Pure translation + very minor rotation (< 1.5 deg)
        theta = math.radians(1.2)
        scale = 1.0
        tx = float(int(width * 0.12))  # ~12% horizontal shift
        ty = float(int(height * 0.02))
        h31, h32 = 0.0, 0.0

    elif difficulty == "medium":
        # Realistic rotation (~2.5 deg) + scale + translation + subtle perspective tilt
        theta = math.radians(2.5)
        scale = 0.98
        tx = float(int(width * 0.18))  # ~18% horizontal shift
        ty = float(int(height * 0.04))
        h31 = 3.5e-5
        h32 = 1.8e-5

    elif difficulty == "hard":
        # Larger rotation (~4.5 deg) + scale variation + tilt
        theta = math.radians(4.5)
        scale = 0.96
        tx = float(int(width * 0.25))  # ~25% horizontal shift
        ty = float(int(height * 0.06))
        h31 = 7.0e-5
        h32 = 4.0e-5
    else:
        raise ValueError(f"Unknown difficulty: {difficulty}. Choose 'easy', 'medium', or 'hard'.")

    # Transformation centered at image center:
    # H = T(cx, cy) * H_core * T(-cx, -cy)
    cos_t = math.cos(theta) * scale
    sin_t = math.sin(theta) * scale

    # Core affine + perspective
    H_core = np.array([
        [cos_t, -sin_t, tx],
        [sin_t,  cos_t, ty],
        [h31,    h32,   1.0],
    ], dtype=np.float64)

    # Center translation
    T_to_origin = np.array([
        [1.0, 0.0, -center_x],
        [0.0, 1.0, -center_y],
        [0.0, 0.0,  1.0],
    ], dtype=np.float64)

    T_from_origin = np.array([
        [1.0, 0.0, center_x],
        [0.0, 1.0, center_y],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    H_gt = T_from_origin @ H_core @ T_to_origin
    H_gt /= H_gt[2, 2]
    return H_gt


def warp_image_pil(img: Image.Image, H: np.ndarray, out_size: tuple[int, int]) -> Image.Image:
    """
    Warps a PIL image with a 3x3 homography matrix H.
    PIL's transform with PERSPECTIVE expects the coefficients for the INVERSE transform:
        source_coords = H_inv * target_coords
    """
    H = H / H[2, 2]
    # For PIL transform: provide coefficients [a, b, c, d, e, f, g, h] where source = H_inv * target
    # Here, to produce Image B from Image A, Image B coords are mapped to Image A coords via H_gt.
    # Therefore the coefficients directly come from H_gt:
    coeffs = [
        H[0, 0], H[0, 1], H[0, 2],
        H[1, 0], H[1, 1], H[1, 2],
        H[2, 0], H[2, 1]
    ]
    return img.transform(out_size, Image.Transform.PERSPECTIVE, coeffs, Image.Resampling.BICUBIC)


def generate_synthetic_pair(
    source_image_path: str | Path,
    output_dir: str | Path,
    difficulty: str = "medium",
    target_size: tuple[int, int] | None = None,
) -> dict:
    """
    Generates a synthetic left/right pair from a single base photo:
    - left.jpg (Image A)
    - right.jpg (Image B, warped)
    - H_ground_truth.txt (3x3 float matrix mapping B -> A)
    - info.json (Metadata)
    """
    src_path = Path(source_image_path).resolve()
    if not src_path.exists():
        raise FileNotFoundError(f"Source image not found: {src_path}")

    out_path = Path(output_dir).resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    base_img = Image.open(src_path).convert("RGB")
    if target_size is not None:
        base_img = base_img.resize(target_size, Image.Resampling.LANCZOS)

    w, h = base_img.size

    # Build H_gt mapping: p_A ~ H_gt * p_B
    H_gt = build_synthetic_homography(difficulty=difficulty, width=w, height=h)

    # Generate Image B:
    # A pixel in Image B at (x_b, y_b) samples from Image A at (x_a, y_a) = H_gt * [x_b, y_b, 1]^T
    img_b = warp_image_pil(base_img, H_gt, (w, h))
    img_a = base_img

    # Save images
    left_file = out_path / "left.jpg"
    right_file = out_path / "right.jpg"
    h_file = out_path / "H_ground_truth.txt"
    info_file = out_path / "info.json"

    img_a.save(left_file, quality=95)
    img_b.save(right_file, quality=95)

    np.savetxt(h_file, H_gt, fmt="%.8f")

    metadata = {
        "source_image": str(src_path),
        "difficulty": difficulty,
        "width": w,
        "height": h,
        "H_ground_truth": H_gt.tolist(),
        "left_image": "left.jpg",
        "right_image": "right.jpg",
    }
    with open(info_file, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    return metadata


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate Synthetic Image Pairs with Ground Truth Homography")
    parser.add_argument("--src", type=str, required=True, help="Path to source reference photo")
    parser.add_argument("--out", type=str, default="synthetic_output", help="Output directory")
    parser.add_argument("--difficulty", choices=["easy", "medium", "hard"], default="medium")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    args = parser.parse_args()

    meta = generate_synthetic_pair(args.src, args.out, difficulty=args.difficulty, target_size=(args.width, args.height))
    print(f"Generated synthetic pair ({args.difficulty}) in: {args.out}")
    print(f"Ground Truth Homography saved to: {args.out}/H_ground_truth.txt")
