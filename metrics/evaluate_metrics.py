"""
evaluate_metrics.py
-------------------
Danh gia chat luong anh panorama bang 3 metric thuan toan hoc (khong dung model):

  1. PSNR (dB) - so voi anh trai (left.jpg) tai vung anh A trong panorama.   CAO hon = tot hon.
  2. SSIM      - Gaussian window 11x11, sigma 1.5 (Wang et al. 2004).       CAO hon = tot hon.
  3. Blur      - Crete-Roffet no-reference blur metric (SPIE 2007), thang 0..1,
                 do do nhoe / rung cua toan bo panorama (bo qua vien den).  THAP hon = net hon.
                 ~0.2-0.3: net | ~0.4: hoi mo | >0.5: nhoe/rung ro.
                 Cot blur_ref = blur cua chinh anh goc left.jpg (de doi chieu).

Cau truc thu muc dau vao (vi du raw/output_1_3):
    <output_dir>/<group>/<site>/<size>/panorama.jpg
Anh tham chieu:
    <dataset_dir>/<group>/<site>/<size>/left.jpg

Vi tri anh A trong panorama duoc tu dong do tim (coarse-to-fine), nen cac phien ban
co dich canvas (offset_x/offset_y > 0) van duoc so sanh cong bang.

Su dung:
    python metrics/evaluate_metrics.py ../output_1_3
    python metrics/evaluate_metrics.py ../output_1_3 --dataset ../../data/dataset --out ket_qua.csv
Mac dinh ket qua luu tai: <output_dir>/<ten_thu_muc>.csv  (vd: output_1_3/output_1_3.csv)
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

CURRENT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = CURRENT_DIR.parents[2] / "data" / "dataset"

FIELDS = [
    "group", "site", "size",
    "pano_w", "pano_h", "ref_w", "ref_h",
    "offset_x", "offset_y",
    "psnr_db", "ssim", "blur", "blur_ref",
    "status",
]


# ----------------------------------------------------------------------------
# Basic helpers
# ----------------------------------------------------------------------------
def load_gray(path: Path) -> np.ndarray:
    """Load image as float64 grayscale (ITU-R BT.601 luma)."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def compute_psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12:
        return float("inf")
    return float(10.0 * np.log10(255.0 ** 2 / mse))


def compute_ssim(a: np.ndarray, b: np.ndarray, sigma: float = 1.5) -> float:
    """Mean SSIM with Gaussian window (truncate=3.5 -> 11x11 for sigma 1.5)."""
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    f = lambda x: ndimage.gaussian_filter(x, sigma, truncate=3.5)
    mu_a, mu_b = f(a), f(b)
    s_aa = f(a * a) - mu_a ** 2
    s_bb = f(b * b) - mu_b ** 2
    s_ab = f(a * b) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * s_ab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (s_aa + s_bb + c2)
    return float(np.mean(num / den))


def compute_blur(gray: np.ndarray, h_size: int = 11, black_thr: float = 10.0) -> float:
    """Crete-Roffet blur metric (0 = sharp, 1 = fully blurred).

    Idea: re-blur the image with a strong 1-D box filter. A sharp image loses a lot of
    neighbouring-pixel variation when re-blurred; an already blurred / shaken image
    barely changes. blur = 1 - (variation lost) / (original variation), taken as the
    max over the horizontal and vertical directions (motion blur is often directional).

    Black canvas pixels are excluded (mask eroded by h_size so the box filter never
    touches the border), otherwise the content/black edge would bias the result.
    """
    valid = ndimage.binary_erosion(gray > black_thr, iterations=h_size)
    if not valid.any():
        return float("nan")

    scores = []
    for axis in (0, 1):
        blurred = ndimage.uniform_filter1d(gray, size=h_size, axis=axis)
        d_f = np.abs(np.diff(gray, axis=axis))
        d_b = np.abs(np.diff(blurred, axis=axis))
        m = valid[1:, :] & valid[:-1, :] if axis == 0 else valid[:, 1:] & valid[:, :-1]
        s_f = d_f[m].sum()
        if s_f <= 0:
            scores.append(1.0)
            continue
        s_v = np.maximum(0.0, d_f - d_b)[m].sum()
        scores.append((s_f - s_v) / s_f)
    return float(max(scores))


# ----------------------------------------------------------------------------
# Locate reference image A inside panorama
# ----------------------------------------------------------------------------
def _mse_at(pano: np.ndarray, ref: np.ndarray, x: int, y: int, step: int = 1) -> float:
    h, w = ref.shape
    d = pano[y:y + h:step, x:x + w:step] - ref[::step, ::step]
    return float(np.mean(d * d))


def locate_reference(pano: np.ndarray, ref: np.ndarray) -> tuple[int, int]:
    """Find (x, y) of the top-left corner of ref inside pano minimizing MSE."""
    H, W = pano.shape
    h, w = ref.shape
    max_x, max_y = W - w, H - h
    if max_x <= 0 and max_y <= 0:
        return 0, 0

    # Coarse search at 1/s scale
    s = 8
    p_s = pano[::s, ::s]
    r_s = ref[::s, ::s]
    rh, rw = r_s.shape
    best, bx, by = np.inf, 0, 0
    for y in range(0, max_y // s + 1):
        for x in range(0, max_x // s + 1):
            if y + rh > p_s.shape[0] or x + rw > p_s.shape[1]:
                continue
            d = p_s[y:y + rh, x:x + rw] - r_s
            e = np.mean(d * d)
            if e < best:
                best, bx, by = e, x * s, y * s

    # Fine search +- s px at full resolution (pixel-subsampled MSE for speed)
    best, fx, fy = np.inf, bx, by
    for y in range(max(0, by - s), min(max_y, by + s) + 1):
        for x in range(max(0, bx - s), min(max_x, bx + s) + 1):
            e = _mse_at(pano, ref, x, y, step=2)
            if e < best:
                best, fx, fy = e, x, y
    return fx, fy


# ----------------------------------------------------------------------------
# Evaluate
# ----------------------------------------------------------------------------
def evaluate_one(pano_path: Path, left_path: Path) -> dict:
    pano = load_gray(pano_path)
    ref = load_gray(left_path)
    H, W = pano.shape
    h, w = ref.shape
    row = {"pano_w": W, "pano_h": H, "ref_w": w, "ref_h": h}

    blur = compute_blur(pano)
    blur_ref = compute_blur(ref)

    if H < h or W < w:
        # Panorama smaller than reference: compare the common top-left area only
        ch, cw = min(H, h), min(W, w)
        ox, oy = 0, 0
        pa, ra = pano[:ch, :cw], ref[:ch, :cw]
        status = "partial_overlap"
    else:
        ox, oy = locate_reference(pano, ref)
        pa, ra = pano[oy:oy + h, ox:ox + w], ref
        status = "ok"

    row.update({
        "offset_x": ox,
        "offset_y": oy,
        "psnr_db": round(compute_psnr(pa, ra), 4),
        "ssim": round(compute_ssim(pa, ra), 4),
        "blur": round(blur, 4),
        "blur_ref": round(blur_ref, 4),
        "status": status,
    })
    return row


def evaluate_folder(output_dir: Path, dataset_dir: Path) -> list[dict]:
    panos = sorted(output_dir.glob("*/*/*/panorama.jpg"))
    if not panos:
        print(f"[!] Khong tim thay panorama.jpg nao trong {output_dir}")
        return []

    results = []
    for i, pano_path in enumerate(panos, 1):
        size_dir = pano_path.parent
        group, site, size = size_dir.parts[-3:]
        left_path = dataset_dir / group / site / size / "left.jpg"
        base = {"group": group, "site": site, "size": size}

        if not left_path.exists():
            row = {**base, **{k: "" for k in FIELDS[3:-1]}, "status": "missing_reference"}
        else:
            row = {**base, **evaluate_one(pano_path, left_path)}
        results.append(row)

        print(f"[{i:2d}/{len(panos)}] {group}/{site}/{size:<6} "
              f"PSNR={row['psnr_db']!s:>8} SSIM={row['ssim']!s:>7} "
              f"Blur={row['blur']!s:>7} (ref {row['blur_ref']!s:>6}) "
              f"offset=({row['offset_x']},{row['offset_y']}) [{row['status']}]")
    return results


def main():
    ap = argparse.ArgumentParser(description="PSNR / SSIM / Blur for a panorama output folder")
    ap.add_argument("output_dir", type=str, help="Thu muc output (vd: ../output_1_3)")
    ap.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET), help="Thu muc dataset goc chua left.jpg")
    ap.add_argument("--out", type=str, default=None, help="File CSV ket qua (mac dinh <output_dir>/<ten_thu_muc>.csv)")
    args = ap.parse_args()

    output_dir = Path(args.output_dir).resolve()
    dataset_dir = Path(args.dataset).resolve()
    out_csv = Path(args.out).resolve() if args.out else output_dir / f"{output_dir.name}.csv"

    print(f"Output : {output_dir}\nDataset: {dataset_dir}\n")
    results = evaluate_folder(output_dir, dataset_dir)
    if not results:
        sys.exit(1)

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(results)

    ok = [r for r in results if r["status"] != "missing_reference"]
    if ok:
        print(f"\nAVERAGE  PSNR={np.mean([r['psnr_db'] for r in ok]):.2f} dB  "
              f"SSIM={np.mean([r['ssim'] for r in ok]):.4f}  "
              f"Blur={np.mean([r['blur'] for r in ok]):.4f} (ref {np.mean([r['blur_ref'] for r in ok]):.4f})")
    print(f"Saved -> {out_csv}")


if __name__ == "__main__":
    main()
