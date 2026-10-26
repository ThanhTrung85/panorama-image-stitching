import os
import re
import sys
import csv
import cv2
import numpy as np
from pathlib import Path
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim

DATASET_ROOT = Path(r"D:\University\fourth_year\LtSS\doan\data\dataset")
RAW_GT_ROOT = Path(r"D:\University\fourth_year\LtSS\doan\data\raw_photos\ground_truth")
OUTPUT_MID = Path(r"D:\University\fourth_year\LtSS\doan\raw\output_mid")
CSV_INPUT = OUTPUT_MID / "benchmark_results.csv"
CSV_OUTPUT = OUTPUT_MID / "quality_evaluation_metrics.csv"

def compute_opencv_homography(imgA, imgB):
    """
    Teacher guideline:
    OpenCV SIFT Feature Matching + RANSAC Homography
    https://docs.opencv.org/4.13.0/d1/de0/tutorial_py_feature_homography.html
    Maps points from Image B to Image A.
    """
    hA, wA = imgA.shape[:2]
    hB, wB = imgB.shape[:2]
    
    sA = min(1.0, 1600.0 / max(hA, wA))
    sB = min(1.0, 1600.0 / max(hB, wB))
    
    smallA = cv2.resize(imgA, (int(wA * sA), int(hA * sA))) if sA < 1.0 else imgA
    smallB = cv2.resize(imgB, (int(wB * sB), int(hB * sB))) if sB < 1.0 else imgB
    
    grayA = cv2.cvtColor(smallA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(smallB, cv2.COLOR_BGR2GRAY)
    
    sift = cv2.SIFT_create(nfeatures=2500)
    kpA, descA = sift.detectAndCompute(grayA, None)
    kpB, descB = sift.detectAndCompute(grayB, None)
    
    if descA is None or descB is None or len(kpA) < 4 or len(kpB) < 4:
        return None, 0, 0
        
    bf = cv2.BFMatcher(cv2.NORM_L2)
    raw_matches = bf.knnMatch(descB, descA, k=2)
    
    good = []
    for m, n in raw_matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
            
    if len(good) < 4:
        return None, len(good), 0
        
    src_pts = (np.float32([kpB[m.queryIdx].pt for m in good]) / sB).reshape(-1, 1, 2)
    dst_pts = (np.float32([kpA[m.trainIdx].pt for m in good]) / sA).reshape(-1, 1, 2)
    
    H_cv, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    return H_cv, len(good), inliers

def compute_corner_error(H_our, H_cv, wB, hB):
    """
    Calculates average reprojection error (in pixels) across the 4 corners of Image B.
    """
    if H_our is None or H_cv is None:
        return float('nan')
        
    corners = np.array([
        [0.0, 0.0],
        [float(wB), 0.0],
        [float(wB), float(hB)],
        [0.0, float(hB)]
    ], dtype=np.float32).reshape(-1, 1, 2)
    
    proj_our = cv2.perspectiveTransform(corners, H_our)
    proj_cv = cv2.perspectiveTransform(corners, H_cv)
    
    diff = proj_our - proj_cv
    dists = np.sqrt(diff[:, 0, 0]**2 + diff[:, 0, 1]**2)
    return float(np.mean(dists))

def compute_overlap_psnr_ssim(imgA, imgB, H):
    """
    Warps Image B to Image A coordinate frame using H.
    Computes PSNR and SSIM exclusively in the valid overlap region.
    """
    hA, wA = imgA.shape[:2]
    hB, wB = imgB.shape[:2]
    
    if H is None:
        return float('nan'), float('nan')
        
    # Warp imgB to frame A
    warpedB = cv2.warpPerspective(imgB, H, (wA, hA), flags=cv2.INTER_LINEAR)
    
    # Compute mask of valid transformed pixels
    mask_ones = np.ones((hB, wB), dtype=np.uint8) * 255
    warped_mask = cv2.warpPerspective(mask_ones, H, (wA, hA), flags=cv2.INTER_NEAREST)
    
    overlap_mask = (warped_mask > 200)
    overlap_count = int(np.count_nonzero(overlap_mask))
    
    if overlap_count < 100:
        return float('nan'), float('nan')
        
    # Crop to bounding box of overlap region for efficient and valid SSIM computation
    y_indices, x_indices = np.where(overlap_mask)
    y_min, y_max = y_indices.min(), y_indices.max()
    x_min, x_max = x_indices.min(), x_indices.max()
    
    cropA = imgA[y_min:y_max+1, x_min:x_max+1]
    cropB = warpedB[y_min:y_max+1, x_min:x_max+1]
    cropMask = overlap_mask[y_min:y_max+1, x_min:x_max+1]
    
    # PSNR on overlap pixels
    mse = np.mean((cropA[cropMask].astype(np.float64) - cropB[cropMask].astype(np.float64)) ** 2)
    if mse < 1e-10:
        psnr_val = 100.0
    else:
        psnr_val = float(10.0 * np.log10((255.0 ** 2) / mse))
        
    # SSIM on cropped RGB (converted to grayscale for standard metric)
    grayA = cv2.cvtColor(cropA, cv2.COLOR_BGR2GRAY)
    grayB = cv2.cvtColor(cropB, cv2.COLOR_BGR2GRAY)
    
    if max(grayA.shape) > 1200:
        scale_s = 1200.0 / max(grayA.shape)
        sA = cv2.resize(grayA, (int(grayA.shape[1] * scale_s), int(grayA.shape[0] * scale_s)))
        sB = cv2.resize(grayB, (int(grayB.shape[1] * scale_s), int(grayB.shape[0] * scale_s)))
    else:
        sA, sB = grayA, grayB
        
    win_size = min(7, sA.shape[0], sA.shape[1])
    if win_size % 2 == 0: win_size -= 1
    if win_size < 3:
        ssim_val = float('nan')
    else:
        ssim_val = float(compute_ssim(sA, sB, win_size=win_size, data_range=255))
        
    return psnr_val, ssim_val

def compare_with_raw_ground_truth(pano_path, raw_gt_path):
    """
    Compares our stitched panorama with raw camera ground-truth photo.
    Uses SIFT feature matching to align and calculate PSNR / SSIM.
    """
    if not pano_path.exists() or not raw_gt_path.exists():
        return float('nan'), float('nan'), float('nan')
        
    pano = cv2.imread(str(pano_path))
    gt = cv2.imread(str(raw_gt_path))
    
    if pano is None or gt is None:
        return float('nan'), float('nan'), float('nan')
        
    hP, wP = pano.shape[:2]
    hG, wG = gt.shape[:2]

    # Resize images to safe dimension (max 1600) to prevent OOM in SIFT
    max_d = 1600
    scaleP = min(1.0, max_d / max(hP, wP))
    scaleG = min(1.0, max_d / max(hG, wG))
    
    pano_small = cv2.resize(pano, (int(wP * scaleP), int(hP * scaleP))) if scaleP < 1.0 else pano
    gt_small = cv2.resize(gt, (int(wG * scaleG), int(hG * scaleG))) if scaleG < 1.0 else gt
    
    # SIFT Feature Matching on downscaled images
    sift = cv2.SIFT_create(nfeatures=2000)
    kpP, descP = sift.detectAndCompute(pano_small, None)
    kpG, descG = sift.detectAndCompute(gt_small, None)
    
    if descP is None or descG is None or len(kpP) < 10 or len(kpG) < 10:
        return float('nan'), float('nan'), float('nan')
        
    bf = cv2.BFMatcher(cv2.NORM_L2)
    matches = bf.knnMatch(descG, descP, k=2)
    
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append(m)
            
    if len(good) < 10:
        return float('nan'), float('nan'), float('nan')
        
    # Scale points back to original image dimensions
    src_pts = np.float32([kpG[m.queryIdx].pt for m in good]) / scaleG
    dst_pts = np.float32([kpP[m.trainIdx].pt for m in good]) / scaleP
    src_pts = src_pts.reshape(-1, 1, 2)
    dst_pts = dst_pts.reshape(-1, 1, 2)
    
    H_align, inlier_mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H_align is None:
        return float('nan'), float('nan'), float('nan')
        
    # Warp GT to Pano canvas
    warped_gt = cv2.warpPerspective(gt, H_align, (wP, hP))
    mask_gt = cv2.warpPerspective(np.ones((hG, wG), dtype=np.uint8)*255, H_align, (wP, hP))
    
    # Discard white border background (255, 255, 255) from pano
    pano_content = ~((pano[:, :, 0] > 250) & (pano[:, :, 1] > 250) & (pano[:, :, 2] > 250))
    valid_overlap = (mask_gt > 200) & pano_content
    
    if np.count_nonzero(valid_overlap) < 1000:
        return float('nan'), float('nan'), float('nan')
        
    y_idx, x_idx = np.where(valid_overlap)
    cropP = pano[y_idx.min():y_idx.max()+1, x_idx.min():x_idx.max()+1]
    cropG = warped_gt[y_idx.min():y_idx.max()+1, x_idx.min():x_idx.max()+1]
    cropM = valid_overlap[y_idx.min():y_idx.max()+1, x_idx.min():x_idx.max()+1]
    
    mse = np.mean((cropP[cropM].astype(np.float64) - cropG[cropM].astype(np.float64)) ** 2)
    psnr_gt = float(10.0 * np.log10((255.0 ** 2) / mse)) if mse > 1e-10 else 100.0
    
    grayP = cv2.cvtColor(cropP, cv2.COLOR_BGR2GRAY)
    grayG = cv2.cvtColor(cropG, cv2.COLOR_BGR2GRAY)
    if max(grayP.shape) > 1200:
        scale_s = 1200.0 / max(grayP.shape)
        sP = cv2.resize(grayP, (int(grayP.shape[1] * scale_s), int(grayP.shape[0] * scale_s)))
        sG = cv2.resize(grayG, (int(grayG.shape[1] * scale_s), int(grayG.shape[0] * scale_s)))
    else:
        sP, sG = grayP, grayG
    win_size = min(7, sP.shape[0], sP.shape[1])
    if win_size % 2 == 0: win_size -= 1
    ssim_gt = float(compute_ssim(sP, sG, win_size=win_size, data_range=255))
    
    inliers = int(inlier_mask.sum())
    return psnr_gt, ssim_gt, float(inliers)

def main():
    if not CSV_INPUT.exists():
        print(f"Error: {CSV_INPUT} not found!")
        return

    rows = []
    with open(CSV_INPUT, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)
            
    print(f"Loaded {len(rows)} rows from {CSV_INPUT}")
    
    out_fields = [
        "category", "site", "scale", "relative_path",
        "our_total_time_ms", "our_matches",
        "opencv_matches", "opencv_inliers",
        "homography_corner_error_px",
        "overlap_psnr_db", "overlap_ssim",
        "gt_photo_psnr_db", "gt_photo_ssim",
        "homography_evaluation_verdict"
    ]
    
    eval_results = []
    
    for idx, r in enumerate(rows, 1):
        rel_path = r["relative_path"]
        category = r["category"]
        site = r["site"]
        scale = r["scale"]
        
        pair_dir = DATASET_ROOT / rel_path.replace("/", "\\")
        left_img_path = pair_dir / "left.jpg"
        right_img_path = pair_dir / "right.jpg"
        pano_img_path = OUTPUT_MID / rel_path.replace("/", "\\") / "panorama.jpg"
        
        print(f"\n[{idx}/{len(rows)}] Evaluating {rel_path} ...")
        
        if not left_img_path.exists() or not right_img_path.exists():
            print(f"  Missing image files for {rel_path}")
            continue
            
        imgA = cv2.imread(str(left_img_path))
        imgB = cv2.imread(str(right_img_path))
        hB, wB = imgB.shape[:2]
        
        # Parse our H
        our_H_str = r.get("estimated_H", "")
        our_H = None
        if our_H_str:
            vals = [float(x) for x in our_H_str.split()]
            if len(vals) == 9:
                our_H = np.array(vals, dtype=np.float64).reshape(3, 3)
                
        # 1. OpenCV Homography
        H_cv, cv_matches, cv_inliers = compute_opencv_homography(imgA, imgB)
        
        # 2. Corner reprojection error
        corner_err = compute_corner_error(our_H, H_cv, wB, hB)
        
        # 3. PSNR & SSIM in Overlap region
        psnr_val, ssim_val = compute_overlap_psnr_ssim(imgA, imgB, our_H)
        
        # 4. Compare with raw camera Ground-Truth photo (if in ground_truth category)
        gt_psnr, gt_ssim = float('nan'), float('nan')
        if category == "ground_truth":
            raw_gt_name = "image1.jpg" if site == "site_01" else "image2.jpg"
            raw_gt_file = RAW_GT_ROOT / raw_gt_name
            gt_psnr, gt_ssim, _ = compare_with_raw_ground_truth(pano_img_path, raw_gt_file)
            
        # Teacher verdict: "Nếu lệch nhiều, nghĩa là phương pháp hiện tại bị sai"
        if np.isnan(corner_err):
            verdict = "INCOMPARABLE"
        elif corner_err <= 3.0:
            verdict = f"EXCELLENT (<3px error: {corner_err:.2f}px)"
        elif corner_err <= 10.0:
            verdict = f"ACCURATE (<10px error: {corner_err:.2f}px)"
        elif corner_err <= 25.0:
            verdict = f"ACCEPTABLE (<25px error: {corner_err:.2f}px)"
        else:
            verdict = f"DEVIATED (>25px error: {corner_err:.2f}px)"
            
        res_row = {
            "category": category,
            "site": site,
            "scale": scale,
            "relative_path": rel_path,
            "our_total_time_ms": r.get("total_time_ms", ""),
            "our_matches": r.get("matches", ""),
            "opencv_matches": cv_matches,
            "opencv_inliers": cv_inliers,
            "homography_corner_error_px": f"{corner_err:.3f}" if not np.isnan(corner_err) else "NaN",
            "overlap_psnr_db": f"{psnr_val:.2f}" if not np.isnan(psnr_val) else "NaN",
            "overlap_ssim": f"{ssim_val:.4f}" if not np.isnan(ssim_val) else "NaN",
            "gt_photo_psnr_db": f"{gt_psnr:.2f}" if not np.isnan(gt_psnr) else "N/A",
            "gt_photo_ssim": f"{gt_ssim:.4f}" if not np.isnan(gt_ssim) else "N/A",
            "homography_evaluation_verdict": verdict
        }
        eval_results.append(res_row)
        
        print(f"  -> Corner Error vs OpenCV: {res_row['homography_corner_error_px']} px | Verdict: {verdict}")
        print(f"  -> Overlap PSNR: {res_row['overlap_psnr_db']} dB | SSIM: {res_row['overlap_ssim']}")
        if category == "ground_truth":
            print(f"  -> vs Raw GT Photo: PSNR={res_row['gt_photo_psnr_db']} dB | SSIM={res_row['gt_photo_ssim']}")
            
    with open(CSV_OUTPUT, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(eval_results)
        
    print(f"\n==========================================")
    print(f"Quality & Homography evaluation finished!")
    print(f"Results saved to: {CSV_OUTPUT}")
    print(f"==========================================")

if __name__ == "__main__":
    main()
