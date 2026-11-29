import cv2
import os
import numpy as np
import time
from concurrent.futures import ThreadPoolExecutor

try:
    from cnn_segmentation import (
        is_cnn_available,
        segment_brain_unet,
        apply_cnn_overlay,
    )
    _CNN_IMPORT_OK = True
except ImportError:
    _CNN_IMPORT_OK = False
    def is_cnn_available(): return False
    def segment_brain_unet(img, threshold=0.5): return None, None, None
    def apply_cnn_overlay(img, mask): return img


def load_images(img_paths):
    data = []
    for path in img_paths:
        img = cv2.imread(path)
        if img is not None:
            data.append((path, img))
        else:
            print(f"Error: Could not load {path}")
    return data


def save_images(results):
    for path, final_img, *_ in results:
        output_path = f"output_images/auto_final_{os.path.basename(path)}"
        os.makedirs("output_images", exist_ok=True)
        cv2.imwrite(output_path, final_img)


def estimate_noise_mad(img):
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    coeffs = np.abs(laplacian.flatten())
    mad = np.median(coeffs)

    return mad / 0.6745


def calculate_global_noise_thresholds(image_data_list):
    """
    Calculate global noise thresholds from already-loaded images.
    Accepts list of (path, img) tuples — no longer re-reads from disk.
    """
    sigmas = []
    for path, img in image_data_list:
        sigma = estimate_noise_mad(img)
        if sigma is not None:
            sigmas.append(sigma)

    if not sigmas:
        return 5.0, 10.0

    sigmas_arr = np.array(sigmas)
    median_sigma = np.median(sigmas_arr)
    std_sigma = np.std(sigmas_arr)

    lower_threshold = max(5.0, median_sigma - 0.5 * std_sigma)
    upper_threshold = median_sigma + 0.75 * std_sigma

    return lower_threshold, upper_threshold


# ──────────────────────────────────────────────────────────────
#  Phase 2: Modality-aware detection
# ──────────────────────────────────────────────────────────────

def detect_image_type(img):
    """
    Detect modality: brain_mri, brain_ct, chest_ct, natural, or unknown.
    Uses histogram shape, mean intensity, and aspect ratio heuristics.
    """
    h, w = img.shape[:2]
    c = img.shape[2] if len(img.shape) == 3 else 1

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        means = np.mean(img, axis=(0, 1))
    else:
        gray = img
        means = np.array([np.mean(img)])

    # Natural color image: channels differ significantly
    if c == 3 and np.max(means) - np.min(means) >= 5:
        color_std = np.std(img)
        if color_std > 30:
            return "natural"

    # Grayscale / near-grayscale — classify medical sub-type
    mean_intensity = np.mean(gray)
    aspect_ratio = w / h if h > 0 else 1.0

    # Histogram analysis
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / hist.sum()

    # Dark fraction (pixels < 30) — CT tends to have more black background
    dark_fraction = hist[:30].sum()
    # Bright fraction (pixels > 200)
    bright_fraction = hist[200:].sum()

    # Chest CT heuristics: wider aspect ratio, large dark regions (air in lungs)
    if dark_fraction > 0.35 and aspect_ratio > 1.1:
        return "chest_ct"

    # Brain CT: typically brighter overall than MRI, large dark background
    if dark_fraction > 0.25 and mean_intensity < 80 and bright_fraction < 0.05:
        return "brain_ct"

    # Brain MRI: moderate intensity, more uniform histogram
    if c == 3 and np.max(means) - np.min(means) < 5:
        return "brain_mri"

    if c == 1 or (c == 3 and np.max(means) - np.min(means) < 15):
        return "brain_mri"

    return "unknown"


# ──────────────────────────────────────────────────────────────
#  Phase 2: Skull stripping for brain scans
# ──────────────────────────────────────────────────────────────

def strip_skull(gray):
    """
    Remove skull/bone from brain MRI or CT using morphological operations.
    Returns a mask of the brain interior only (skull excluded).
    """
    # Threshold to get foreground (brain + skull)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Fill holes
    kernel_large = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large, iterations=3)

    # Find the largest contour (brain mass including skull)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.ones_like(gray, dtype=np.uint8) * 255

    largest = max(contours, key=cv2.contourArea)
    brain_mask = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(brain_mask, [largest], -1, 255, -1)

    # Erode to remove skull ring (skull is typically 5-10 pixels thick)
    kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    brain_interior = cv2.erode(brain_mask, kernel_erode, iterations=2)

    return brain_interior


def apply_mask_overlay(img, mask):
    red_layer = np.zeros_like(img, dtype=np.uint8)
    if len(mask.shape) == 2:
        mask_gray = mask
    else:
        mask_gray = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)

    red_layer[mask_gray > 0] = [0, 0, 255]
    overlay_img = cv2.addWeighted(img, 1.0, red_layer, 0.4, 0)
    return overlay_img


def segment_mri_robust(image, modality="brain_mri"):
    """
    Improved segmentation with skull stripping.
    For brain_mri: strips skull before K-Means so bone isn't picked as tumor.
    For brain_ct: looks for hyperdense (hemorrhage) or hypodense (infarct) regions.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape
    roi_bbox = None

    if modality in ("brain_mri", "brain_ct"):
        # Strip skull first
        brain_mask = strip_skull(gray)
        # Only analyze interior brain pixels
        masked_gray = cv2.bitwise_and(gray, gray, mask=brain_mask)
    else:
        brain_mask = np.ones_like(gray, dtype=np.uint8) * 255
        masked_gray = gray

    # Get pixels inside the brain mask for K-Means
    brain_pixels = masked_gray[brain_mask > 0].reshape(-1, 1)
    if len(brain_pixels) < 100:
        return np.zeros_like(gray, dtype=np.uint8), None

    pixel_values = np.float32(brain_pixels)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    k = 3
    _, labels, centers = cv2.kmeans(pixel_values, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)

    centers = np.uint8(centers)

    if modality == "brain_ct":
        # For CT: look for the brightest cluster (potential hemorrhage)
        # but also consider that infarct is dark — pick cluster farthest from median
        median_val = np.median(brain_pixels)
        distances = np.abs(centers.flatten().astype(float) - float(median_val))
        target_cluster = int(np.argmax(distances))
    else:
        # For MRI: pick brightest cluster (enhanced tissue / tumor)
        target_cluster = int(np.argmax(centers))

    # Reconstruct full-size label map
    full_labels = np.zeros(gray.shape, dtype=np.int32) - 1
    brain_coords = np.where(brain_mask > 0)
    flat_labels = labels.flatten()
    full_labels[brain_coords[0], brain_coords[1]] = flat_labels

    binary_mask = np.zeros_like(gray, dtype=np.uint8)
    binary_mask[full_labels == target_cluster] = 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(gray)

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest_contour)
        if area > 50:
            cv2.drawContours(final_mask, [largest_contour], -1, 255, -1)
            x, y, bw, bh = cv2.boundingRect(largest_contour)
            roi_bbox = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)}

    return final_mask, roi_bbox


def segment_chest_ct(image):
    """
    Segment lung fields in chest CT using threshold-based extraction.
    Returns mask of abnormal regions within lungs.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    h, w = gray.shape

    # Lungs appear dark in CT (air-filled)
    # Threshold to find dark lung regions
    _, lung_mask = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)

    # Remove background (borders)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    lung_mask = cv2.morphologyEx(lung_mask, cv2.MORPH_OPEN, kernel, iterations=2)
    lung_mask = cv2.morphologyEx(lung_mask, cv2.MORPH_CLOSE, kernel, iterations=3)

    # Find contours — keep only the two largest (left and right lung)
    contours, _ = cv2.findContours(lung_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) < 1:
        return np.zeros_like(gray, dtype=np.uint8), None

    # Sort by area, keep top 2
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:2]
    lung_only = np.zeros_like(gray, dtype=np.uint8)
    cv2.drawContours(lung_only, contours, -1, 255, -1)

    # Within lung fields, find bright abnormalities (nodules, opacities)
    lung_interior = cv2.bitwise_and(gray, gray, mask=lung_only)
    lung_pixels = lung_interior[lung_only > 0]
    if len(lung_pixels) < 100:
        return np.zeros_like(gray, dtype=np.uint8), None

    mean_lung = np.mean(lung_pixels)
    std_lung = np.std(lung_pixels)
    threshold = mean_lung + 1.5 * std_lung

    abnormal_mask = np.zeros_like(gray, dtype=np.uint8)
    abnormal_mask[(lung_interior > threshold) & (lung_only > 0)] = 255

    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    abnormal_mask = cv2.morphologyEx(abnormal_mask, cv2.MORPH_OPEN, kernel_small)

    roi_bbox = None
    contours_ab, _ = cv2.findContours(abnormal_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours_ab:
        largest = max(contours_ab, key=cv2.contourArea)
        if cv2.contourArea(largest) > 20:
            x, y, bw, bh = cv2.boundingRect(largest)
            roi_bbox = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)}

    return abnormal_mask, roi_bbox


# ──────────────────────────────────────────────────────────────
#  Denoising
# ──────────────────────────────────────────────────────────────

def auto_denoise(img, lower_threshold, upper_threshold):
    sigma = estimate_noise_mad(img)
    if sigma is None:
        return img, "Error", sigma

    denoised_image = img.copy()
    action = ""

    if sigma < lower_threshold:
        action = "Skip"
    elif sigma < upper_threshold:
        action = "Mild Bilateral"
        filter_sigma = int(sigma)
        denoised_image = cv2.bilateralFilter(img, d=9, sigmaColor=filter_sigma, sigmaSpace=filter_sigma)
    else:
        action = "Strong NLM"
        h_parameter = 10
        denoised_image = cv2.fastNlMeansDenoisingColored(
            img, None, h=h_parameter, hColor=h_parameter, templateWindowSize=7, searchWindowSize=21
        )

    return denoised_image, action, sigma


def auto_enhance(img):
    lab_image = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_channel_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge((l_channel_enhanced, a_channel, b_channel))
    enhanced_image = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    blurred = cv2.GaussianBlur(enhanced_image, (5, 5), 1.0)
    unsharp_mask = cv2.addWeighted(enhanced_image, 1.0, blurred, -1.0, 0)
    final_enhanced_image = cv2.addWeighted(enhanced_image, 1.0, unsharp_mask, 1.5, 0)
    final_enhanced_image = np.clip(final_enhanced_image, 0, 255).astype(np.uint8)

    return final_enhanced_image


def auto_segment(image, modality="brain_mri"):
    """Modality-aware segmentation dispatcher.

    For brain_mri: uses pretrained U-Net CNN when available, falls back to K-Means.
    For chest_ct:  uses CT-specific K-Means pipeline.
    For natural:   skips segmentation.
    """
    if modality == "natural":
        return None, "skip", None

    # ── Brain MRI: prefer pretrained U-Net ──────────────────────
    if modality == "brain_mri" and _CNN_IMPORT_OK and is_cnn_available():
        mask, roi_bbox, max_prob = segment_brain_unet(image)
        if mask is not None and max_prob is not None and max_prob >= 0.5:
            total_pixels = mask.shape[0] * mask.shape[1]
            roi_pixels = int(np.sum(mask > 0))
            roi_area_pct = round((roi_pixels / total_pixels) * 100, 2) if total_pixels > 0 else 0
            return mask, "unet", {
                "roi_area_pct": roi_area_pct,
                "roi_bbox": roi_bbox,
                "cnn_confidence": round(float(max_prob), 4),
                "segment_method": "unet",
            }
        # Fallthrough to K-Means if CNN finds nothing
        mask_km, roi_bbox_km = segment_mri_robust(image, modality=modality)
        if mask_km is None or np.sum(mask_km) == 0:
            return None, "skip", None
        total_pixels = mask_km.shape[0] * mask_km.shape[1]
        roi_area_pct = round((int(np.sum(mask_km > 0)) / total_pixels) * 100, 2)
        return mask_km, "segmented", {
            "roi_area_pct": roi_area_pct,
            "roi_bbox": roi_bbox_km,
            "segment_method": "kmeans",
        }

    # ── CT / fallback K-Means ────────────────────────────────────
    if modality == "chest_ct":
        mask, roi_bbox = segment_chest_ct(image)
    else:
        mask, roi_bbox = segment_mri_robust(image, modality=modality)

    if mask is None or np.sum(mask) == 0:
        return None, "skip", None

    total_pixels = mask.shape[0] * mask.shape[1]
    roi_pixels = int(np.sum(mask > 0))
    roi_area_pct = round((roi_pixels / total_pixels) * 100, 2) if total_pixels > 0 else 0
    return mask, "segmented", {
        "roi_area_pct": roi_area_pct,
        "roi_bbox": roi_bbox,
        "segment_method": "kmeans",
    }


# ──────────────────────────────────────────────────────────────
#  Main processing functions (now return per-image metrics)
# ──────────────────────────────────────────────────────────────

def process_single_image_auto(img_path, img_data, lower_threshold, upper_threshold):
    """Process a single image in auto mode. Returns (path, result_img, metrics_dict)."""
    metrics = {}

    # Detect modality
    modality = detect_image_type(img_data)
    metrics["modality_detected"] = modality

    # Stage 1: Denoise
    t0 = time.time()
    denoised_img, filter_applied, noise_sigma = auto_denoise(img_data, lower_threshold, upper_threshold)
    t1 = time.time()
    metrics["denoise_time"] = round(t1 - t0, 4)
    metrics["noise_sigma"] = round(noise_sigma, 2) if noise_sigma else None
    metrics["filter_applied"] = filter_applied

    # Stage 2: Enhance
    enhanced_img = auto_enhance(denoised_img)
    t2 = time.time()
    metrics["enhance_time"] = round(t2 - t1, 4)

    # Stage 3: Segment
    mask, seg_status, seg_info = auto_segment(enhanced_img, modality=modality)
    t3 = time.time()
    metrics["segment_time"] = round(t3 - t2, 4)
    metrics["segmentation_status"] = seg_status

    if seg_info:
        metrics["roi_area_pct"] = seg_info.get("roi_area_pct", 0)
        metrics["roi_bbox"] = seg_info.get("roi_bbox")
        if "cnn_confidence" in seg_info:
            metrics["cnn_confidence"] = seg_info["cnn_confidence"]
        if "segment_method" in seg_info:
            metrics["segment_method"] = seg_info["segment_method"]

    if mask is None:
        return img_path, enhanced_img, metrics
    else:
        # Use CNN overlay style when U-Net was used
        if seg_status == "unet" and _CNN_IMPORT_OK:
            final_segmented_image = apply_cnn_overlay(enhanced_img, mask)
        else:
            final_segmented_image = apply_mask_overlay(enhanced_img, mask)
        return img_path, final_segmented_image, metrics


# ──────────────────────────────────────────────────────────────
#  Manual / advanced filter functions
# ──────────────────────────────────────────────────────────────

def median_filter(img, kernel_size=5):
    return cv2.medianBlur(img, kernel_size)

def gaussian_filter(img, kernel_size, sigma=1.0):
    return cv2.GaussianBlur(img, (kernel_size, kernel_size), sigma)

def bilateral_filter(img, d=9, sigma_color=75, sigma_space=75):
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)

def NLM_filter(img, h=10, template_window_size=7, search_window_size=21):
    return cv2.fastNlMeansDenoisingColored(img, None, h, h, template_window_size, search_window_size)

def apply_clahe(img, clip_limit=3.0, tile_grid_size=(8, 8)):
    lab_image = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_channel_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge((l_channel_enhanced, a_channel, b_channel))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

def apply_gamma_correction(img, gamma=1.0):
    inv_gamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(256)]).astype("uint8")
    return cv2.LUT(img, table)

def unsharp_masking(img, blur_ksize=(5, 5), alpha=1.5):
    blurred = cv2.GaussianBlur(img, blur_ksize, 1.0)
    unsharp_mask = cv2.addWeighted(img, 1.0, blurred, -1.0, 0)
    final_image = cv2.addWeighted(img, 1.0, unsharp_mask, alpha, 0)
    return np.clip(final_image, 0, 255).astype(np.uint8)

def histogram_equalization(img):
    img_yuv = cv2.cvtColor(img, cv2.COLOR_BGR2YUV)
    img_yuv[:, :, 0] = cv2.equalizeHist(img_yuv[:, :, 0])
    return cv2.cvtColor(img_yuv, cv2.COLOR_YUV2BGR)

def grabcut_segmentation(img):
    height, width, _ = img.shape
    margin_x = int(width * 0.20)
    margin_y = int(height * 0.20)
    rect = (margin_x, margin_y, width - 2 * margin_x, height - 2 * margin_y)

    mask = np.zeros(img.shape[:2], np.uint8)
    bgdModel = np.zeros((1, 65), np.float64)
    fgdModel = np.zeros((1, 65), np.float64)

    cv2.grabCut(img, mask, rect, bgdModel, fgdModel, 5, cv2.GC_INIT_WITH_RECT)
    final_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1, 0).astype('uint8')
    return final_mask * 255


def process_single_image_advanced(img_path, img_data, noise_mode="none", enhance_mode="none", segment_mode="none", lower_threshold=None, upper_threshold=None):
    """Process a single image in advanced mode. Returns (path, result_img, metrics_dict)."""
    img = img_data.copy()
    metrics = {}

    modality = detect_image_type(img)
    metrics["modality_detected"] = modality

    # Stage 1: Denoise
    t0 = time.time()
    if noise_mode == "none":
        denoised = img
        metrics["filter_applied"] = "none"
    elif noise_mode == "median":
        denoised = median_filter(img)
        metrics["filter_applied"] = "median"
    elif noise_mode == "gaussian":
        denoised = gaussian_filter(img, kernel_size=5)
        metrics["filter_applied"] = "gaussian"
    elif noise_mode == "bilateral":
        denoised = bilateral_filter(img)
        metrics["filter_applied"] = "bilateral"
    elif noise_mode == "nlm":
        denoised = NLM_filter(img)
        metrics["filter_applied"] = "nlm"
    elif noise_mode == "auto":
        denoised, action, sigma = auto_denoise(img, lower_threshold, upper_threshold)
        metrics["filter_applied"] = action
        metrics["noise_sigma"] = round(sigma, 2) if sigma else None
    else:
        denoised = img
        metrics["filter_applied"] = "none"
    t1 = time.time()
    metrics["denoise_time"] = round(t1 - t0, 4)

    # Stage 2: Enhance
    if enhance_mode == "none":
        enhanced = denoised
    elif enhance_mode == "clahe":
        enhanced = apply_clahe(denoised)
    elif enhance_mode == "gamma":
        enhanced = apply_gamma_correction(denoised, gamma=1.2)
    elif enhance_mode == "unsharp":
        enhanced = unsharp_masking(denoised)
    elif enhance_mode == "hist":
        enhanced = histogram_equalization(denoised)
    elif enhance_mode == "auto":
        enhanced = auto_enhance(denoised)
    else:
        enhanced = denoised
    t2 = time.time()
    metrics["enhance_time"] = round(t2 - t1, 4)

    # Stage 3: Segment
    if segment_mode == "none":
        metrics["segment_time"] = 0
        metrics["segmentation_status"] = "skipped"
        return img_path, enhanced, metrics
    elif segment_mode == "auto":
        mask, seg_status, seg_info = auto_segment(enhanced, modality=modality)
        t3 = time.time()
        metrics["segment_time"] = round(t3 - t2, 4)
        metrics["segmentation_status"] = seg_status
        if seg_info:
            metrics["roi_area_pct"] = seg_info.get("roi_area_pct", 0)
            metrics["roi_bbox"] = seg_info.get("roi_bbox")
            if "cnn_confidence" in seg_info:
                metrics["cnn_confidence"] = seg_info["cnn_confidence"]
            if "segment_method" in seg_info:
                metrics["segment_method"] = seg_info["segment_method"]
        if mask is None:
            return img_path, enhanced, metrics
        else:
            final_img = apply_cnn_overlay(enhanced, mask) if seg_status == "unet" and _CNN_IMPORT_OK else apply_mask_overlay(enhanced, mask)
            return img_path, final_img, metrics
    elif segment_mode == "unet":
        # Explicit U-Net request
        if _CNN_IMPORT_OK and is_cnn_available():
            mask, roi_bbox, max_prob = segment_brain_unet(enhanced)
            t3 = time.time()
            metrics["segment_time"] = round(t3 - t2, 4)
            if mask is not None and max_prob is not None and max_prob >= 0.5:
                total_pixels = mask.shape[0] * mask.shape[1]
                metrics["roi_area_pct"] = round((int(np.sum(mask > 0)) / total_pixels) * 100, 2)
                metrics["roi_bbox"] = roi_bbox
                metrics["cnn_confidence"] = round(float(max_prob), 4)
                metrics["segment_method"] = "unet"
                metrics["segmentation_status"] = "unet"
                return img_path, apply_cnn_overlay(enhanced, mask), metrics
            else:
                metrics["segmentation_status"] = "unet_no_roi"
                metrics["cnn_confidence"] = round(float(max_prob), 4) if max_prob is not None else 0.0
                metrics["segment_method"] = "unet"
                return img_path, enhanced, metrics
        else:
            # CNN not available → fall back to auto K-Means
            mask, seg_status, seg_info = auto_segment(enhanced, modality=modality)
            t3 = time.time()
            metrics["segment_time"] = round(t3 - t2, 4)
            metrics["segmentation_status"] = "kmeans_fallback"
            metrics["segment_method"] = "kmeans"
            if seg_info:
                metrics["roi_area_pct"] = seg_info.get("roi_area_pct", 0)
                metrics["roi_bbox"] = seg_info.get("roi_bbox")
            if mask is None:
                return img_path, enhanced, metrics
            return img_path, apply_mask_overlay(enhanced, mask), metrics
    elif segment_mode == "grabcut":
        mask = grabcut_segmentation(enhanced)
        t3 = time.time()
        metrics["segment_time"] = round(t3 - t2, 4)
        metrics["segmentation_status"] = "grabcut"
        final_img = apply_mask_overlay(enhanced, mask)
        return img_path, final_img, metrics
    else:
        metrics["segment_time"] = 0
        metrics["segmentation_status"] = "skipped"
        return img_path, enhanced, metrics
