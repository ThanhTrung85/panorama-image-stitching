"""
compare_stage6.py
So sánh kết quả Stage 6 giữa:
  - panorama_legacy.jpg (Tạo từ Homography cũ - USE_LEGACY_PENALTY=1)
  - panorama_new.jpg    (Tạo từ Homography mới - USE_LEGACY_PENALTY=0)
"""

import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR

LEGACY_PATH = REPO_ROOT / "panorama_legacy.jpg"
NEW_PATH = REPO_ROOT / "panorama_new.jpg"
LEFT_PATH = REPO_ROOT.parents[1] / "data" / "dataset" / "standard" / "site_01" / "large" / "left.jpg"
RIGHT_PATH = REPO_ROOT.parents[1] / "data" / "dataset" / "standard" / "site_01" / "large" / "right.jpg"

def load_rgb(p):
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float64)

def load_gray(p):
    rgb = load_rgb(p)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]

def compute_psnr(a, b):
    mse = np.mean((a - b) ** 2)
    if mse <= 1e-12: return float("inf")
    return 10.0 * np.log10((255.0 ** 2) / mse)

def compute_ssim(a, b):
    # Standard SSIM
    k1, k2, L = 0.01, 0.03, 255.0
    c1, c2 = (k1 * L) ** 2, (k2 * L) ** 2
    mu_a = np.mean(a)
    mu_b = np.mean(b)
    sigma_a2 = np.var(a)
    sigma_b2 = np.var(b)
    sigma_ab = np.mean((a - mu_a) * (b - mu_b))
    return float(((2.0 * mu_a * mu_b + c1) * (2.0 * sigma_ab + c2)) /
                 ((mu_a ** 2 + mu_b ** 2 + c1) * (sigma_a2 + sigma_b2 + c2)))

def main():
    print("=" * 80)
    print("SO SANH KET QUA STAGE 6: PANORAMA LEGACY VS PANORAMA MOI")
    print("=" * 80)

    if not LEGACY_PATH.exists() or not NEW_PATH.exists():
        print(f"Loi: khong tim thay file anh panorama!")
        return

    img_leg = Image.open(LEGACY_PATH)
    img_new = Image.open(NEW_PATH)
    ref_left = Image.open(LEFT_PATH)

    w_leg, h_leg = img_leg.size
    w_new, h_new = img_new.size
    w_ref, h_ref = ref_left.size

    print(f"Kich thuoc canvas:")
    print(f"  - Panorama Legacy : {w_leg} x {h_leg} px (Dung luong file: {LEGACY_PATH.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  - Panorama Moi    : {w_new} x {h_new} px (Dung luong file: {NEW_PATH.stat().st_size / (1024*1024):.2f} MB)")
    print(f"  - Anh goc Left    : {w_ref} x {h_ref} px")

    # 1. So sanh vung anh A (0..wA) voi left.jpg
    arr_leg_gray = np.asarray(img_leg.convert("L"), dtype=np.float64)
    arr_new_gray = np.asarray(img_new.convert("L"), dtype=np.float64)
    arr_ref_gray = np.asarray(ref_left.convert("L"), dtype=np.float64)

    # Vung khong trung lap (anh A thuan tuy x: 0..2700)
    sub_ref = arr_ref_gray[:, :2700]
    sub_leg = arr_leg_gray[:, :2700]
    sub_new = arr_new_gray[:, :2700]

    psnr_leg_pure = compute_psnr(sub_leg, sub_ref)
    psnr_new_pure = compute_psnr(sub_new, sub_ref)

    # 2. Vung chong lap (Overlap Region: x tu 2700 den 3840)
    ovl_ref = arr_ref_gray[:, 2700:3840]
    ovl_leg = arr_leg_gray[:, 2700:3840]
    ovl_new = arr_new_gray[:, 2700:3840]

    ssim_leg_ovl = compute_ssim(ovl_leg, ovl_ref)
    ssim_new_ovl = compute_ssim(ovl_new, ovl_ref)

    print("\nChi so chat luong tai vung chong lap (Overlap Region x in [2700, 3840]):")
    print(f"  - SSIM Legacy vs Anh goc Left: {ssim_leg_ovl:.4f}")
    print(f"  - SSIM Moi    vs Anh goc Left: {ssim_new_ovl:.4f}")

    # 3. Kiem tra do bien dang (Perspective Distortion) cua anh B:
    # Ma tran H_leg:
    # H_leg = [0.61777, 0.03269, 2845.677; -0.14413, 0.95733, 38.711; -0.0001182, 0.0000062, 1]
    # Ma tran H_new:
    # H_new = [1.17355, -0.10320, 2793.531; 0.01285, 0.97832, -39.041; 0.0000149, -0.0000308, 1]
    
    # 4. Tao anh crop vung bien ghep noi (Seam Inspection) de quan sat truc quan
    crop_x1, crop_x2 = 3200, 3800
    crop_y1, crop_y2 = 800, 1400

    crop_leg = img_leg.crop((crop_x1, crop_y1, crop_x2, crop_y2))
    crop_new = img_new.crop((crop_x1, crop_y1, crop_x2, crop_y2))

    comp_w = (crop_x2 - crop_x1) * 2 + 30
    comp_h = (crop_y2 - crop_y1) + 60
    comp_img = Image.new("RGB", (comp_w, comp_h), (25, 25, 30))
    comp_img.paste(crop_leg, (10, 50))
    comp_img.paste(crop_new, ((crop_x2 - crop_x1) + 20, 50))

    d = ImageDraw.Draw(comp_img)
    d.text((15, 15), "LEGACY HOMOGRAPHY (USE_LEGACY_PENALTY=1)", fill=(255, 100, 100))
    d.text(((crop_x2 - crop_x1) + 25, 15), "NEW PIPELINE HOMOGRAPHY (USE_LEGACY_PENALTY=0)", fill=(100, 255, 150))

    comp_path = REPO_ROOT / "viz_stage6_seam_comparison.jpg"
    comp_img.save(comp_path, quality=95)
    print(f"\nDa xuat anh so sanh truc quan vung ghep noi (Seam): {comp_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()
