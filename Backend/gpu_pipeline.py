"""
GPU-accelerated image processing using CuPy.
Uses CUDA Streams for multi-image concurrency and vectorized CuPy kernels
(including pure GPU K-Means) for pixel-level parallelism.
Falls back to CPU (NumPy/OpenCV) if CuPy is not available.
"""
import cv2
import numpy as np
import time

try:
    import cupy as cp
    from cupyx.scipy import ndimage as cp_ndimage
    GPU_AVAILABLE = True
except ImportError:
    GPU_AVAILABLE = False

from image_pipeline import (
    detect_image_type,
    segment_chest_ct,
    apply_mask_overlay,
    apply_gamma_correction,
    histogram_equalization,
    grabcut_segmentation,
    median_filter,
)

try:
    from cnn_segmentation import (
        is_cnn_available as _cnn_ok,
        segment_brain_unet,
        apply_cnn_overlay,
    )
    _GPU_CNN_IMPORT_OK = True
except ImportError:
    _GPU_CNN_IMPORT_OK = False
    def _cnn_ok(): return False
    def segment_brain_unet(img, threshold=0.5): return None, None, None
    def apply_cnn_overlay(img, mask): return img


def is_gpu_available():
    """Check if GPU processing is available."""
    return GPU_AVAILABLE


def get_gpu_name():
    """Return human-readable NVIDIA GPU name, or None."""
    if not GPU_AVAILABLE:
        return None
    try:
        props = cp.cuda.runtime.getDeviceProperties(0)
        name = props.get("name", b"NVIDIA GPU")
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="ignore")
        return name
    except Exception:
        return "NVIDIA CUDA GPU"


def warmup_gpu():
    """Warm up CuPy CUDA context & JIT kernels once at startup."""
    if not GPU_AVAILABLE:
        return
    try:
        dummy = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        gpu_estimate_noise_mad(dummy)
        gpu_denoise_gaussian(dummy, sigma=1.5)
        gpu_enhance_clahe(dummy)
        gpu_segment_kmeans(dummy, modality="brain_mri")
        cp.cuda.get_current_stream().synchronize()
    except Exception as e:
        print(f"GPU warmup warning: {e}")


def gpu_estimate_noise_mad(img):
    """GPU-accelerated noise estimation using Median Absolute Deviation."""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    gray_gpu = cp.asarray(gray, dtype=cp.float32)
    laplacian_kernel = cp.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=cp.float32)
    laplacian_gpu = cp_ndimage.convolve(gray_gpu, laplacian_kernel)

    coeffs = cp.abs(laplacian_gpu.ravel())
    mad = float(cp.median(coeffs))
    return mad / 0.6745


def gpu_denoise_bilateral(img, d=9, sigma_color=75, sigma_space=75):
    """Bilateral filter (OpenCV pip build has no CUDA bilateral)."""
    return cv2.bilateralFilter(img, d, sigma_color, sigma_space)


def gpu_denoise_gaussian(img, kernel_size=5, sigma=1.5):
    """GPU-accelerated Gaussian blur using a single 3D CuPy transfer on the current CUDA stream."""
    img_gpu = cp.asarray(img, dtype=cp.float32)
    if img_gpu.ndim == 3:
        blurred_gpu = cp_ndimage.gaussian_filter(img_gpu, sigma=(sigma, sigma, 0.0))
    else:
        blurred_gpu = cp_ndimage.gaussian_filter(img_gpu, sigma=sigma)
    blurred_gpu = cp.clip(blurred_gpu, 0, 255).astype(cp.uint8)
    return cp.asnumpy(blurred_gpu)


def gpu_auto_denoise(img, lower_threshold, upper_threshold):
    """GPU-accelerated auto denoising."""
    sigma = gpu_estimate_noise_mad(img)
    if sigma is None:
        return img, "Error", sigma

    denoised_image = img.copy()
    if sigma < lower_threshold:
        action = "Skip (GPU)"
    elif sigma < upper_threshold:
        action = "Mild Bilateral (GPU)"
        filter_sigma = max(1, int(sigma))
        denoised_image = gpu_denoise_bilateral(
            img, d=9, sigma_color=filter_sigma, sigma_space=filter_sigma
        )
    else:
        action = "Strong Gaussian (GPU)"
        denoised_image = gpu_denoise_gaussian(img, kernel_size=7, sigma=2.0)

    return denoised_image, action, sigma


def gpu_enhance_clahe(img):
    """CLAHE + GPU-accelerated unsharp masking on the current CUDA stream."""
    lab_image = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab_image)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_channel_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge((l_channel_enhanced, a_channel, b_channel))
    enhanced_image = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)

    img_gpu = cp.asarray(enhanced_image, dtype=cp.float32)
    if img_gpu.ndim == 3:
        blurred_gpu = cp_ndimage.gaussian_filter(img_gpu, sigma=(1.0, 1.0, 0.0))
    else:
        blurred_gpu = cp_ndimage.gaussian_filter(img_gpu, sigma=1.0)
    unsharp = img_gpu + 1.5 * (img_gpu - blurred_gpu)
    unsharp = cp.clip(unsharp, 0, 255).astype(cp.uint8)
    return cp.asnumpy(unsharp)


def gpu_unsharp_masking(img, alpha=1.5):
    """GPU-accelerated unsharp masking."""
    img_gpu = cp.asarray(img, dtype=cp.float32)
    sigma = (1.0, 1.0, 0.0) if img_gpu.ndim == 3 else 1.0
    blurred_gpu = cp_ndimage.gaussian_filter(img_gpu, sigma=sigma)
    unsharp = cp.clip(img_gpu + alpha * (img_gpu - blurred_gpu), 0, 255).astype(cp.uint8)
    return cp.asnumpy(unsharp)


def _gpu_kmeans_1d(pixels_gpu, k=3, max_iter=15):
    """Pure vectorized CuPy K-Means clustering running entirely on GPU CUDA cores."""
    p_min = cp.min(pixels_gpu)
    p_max = cp.max(pixels_gpu)
    centers = cp.linspace(p_min, p_max, k, dtype=cp.float32)

    labels = cp.zeros(pixels_gpu.shape[0], dtype=cp.int32)
    for _ in range(max_iter):
        dists = cp.abs(pixels_gpu[:, None] - centers[None, :])
        new_labels = cp.argmin(dists, axis=1).astype(cp.int32)
        if cp.all(new_labels == labels):
            break
        labels = new_labels
        for c_idx in range(k):
            mask_c = labels == c_idx
            if cp.any(mask_c):
                centers[c_idx] = cp.mean(pixels_gpu[mask_c])

    return labels, centers


def gpu_segment_kmeans(image, modality="brain_mri"):
    """
    GPU-accelerated K-Means segmentation with skull stripping.
    Runs skull thresholding, K-Means clustering, and mask reconstruction on GPU.
    """
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image.copy()

    gray_gpu = cp.asarray(gray, dtype=cp.float32)

    if modality in ("brain_mri", "brain_ct"):
        threshold = cp.mean(gray_gpu)
        binary_gpu = (gray_gpu > threshold).astype(cp.uint8) * 255
        binary = cp.asnumpy(binary_gpu)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=3)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            brain_mask = np.zeros_like(gray, dtype=np.uint8)
            cv2.drawContours(brain_mask, [largest], -1, 255, -1)
            kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
            brain_mask = cv2.erode(brain_mask, kernel_erode, iterations=2)
        else:
            brain_mask = np.ones_like(gray, dtype=np.uint8) * 255
    else:
        brain_mask = np.ones_like(gray, dtype=np.uint8) * 255

    brain_mask_gpu = cp.asarray(brain_mask > 0)
    brain_pixels_gpu = gray_gpu[brain_mask_gpu]
    if brain_pixels_gpu.size < 100:
        return np.zeros_like(gray, dtype=np.uint8), None

    labels_gpu, centers_gpu = _gpu_kmeans_1d(brain_pixels_gpu, k=3, max_iter=15)

    if modality == "brain_ct":
        median_val = cp.median(brain_pixels_gpu)
        distances = cp.abs(centers_gpu - median_val)
        target_cluster = int(cp.argmax(distances))
    else:
        target_cluster = int(cp.argmax(centers_gpu))

    # Reconstruct binary mask directly on GPU
    full_labels_gpu = cp.full(gray.shape, -1, dtype=cp.int32)
    full_labels_gpu[brain_mask_gpu] = labels_gpu
    binary_mask_gpu = (full_labels_gpu == target_cluster).astype(cp.uint8) * 255
    binary_mask = cp.asnumpy(binary_mask_gpu)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=2)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    final_mask = np.zeros_like(gray)
    roi_bbox = None

    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) > 50:
            cv2.drawContours(final_mask, [largest_contour], -1, 255, -1)
            x, y, bw, bh = cv2.boundingRect(largest_contour)
            roi_bbox = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)}

    return final_mask, roi_bbox


def _run_gpu_segment(enhanced_img, modality):
    if modality == "natural":
        return None, "skip", None

    # Brain MRI: prefer U-Net CNN when available
    if modality == "brain_mri" and _GPU_CNN_IMPORT_OK and _cnn_ok():
        mask, roi_bbox, max_prob = segment_brain_unet(enhanced_img)
        if mask is not None and max_prob is not None and max_prob >= 0.5:
            total_pixels = mask.shape[0] * mask.shape[1]
            roi_area_pct = round((int(np.sum(mask > 0)) / total_pixels) * 100, 2) if total_pixels > 0 else 0
            return mask, "unet", {
                "roi_area_pct": roi_area_pct,
                "roi_bbox": roi_bbox,
                "cnn_confidence": round(float(max_prob), 4),
                "segment_method": "unet",
            }
        # CNN found nothing → fall through to K-Means

    if modality == "chest_ct":
        mask, roi_bbox = segment_chest_ct(enhanced_img)
    else:
        mask, roi_bbox = gpu_segment_kmeans(enhanced_img, modality=modality)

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


def gpu_process_single_image(img_path, img_data, lower_threshold, upper_threshold, detect_type_fn=detect_image_type):
    """Full GPU-accelerated pipeline for a single image in auto mode."""
    metrics = {}
    modality = detect_type_fn(img_data)
    metrics["modality_detected"] = modality
    metrics["compute_device"] = "GPU"

    # Stage 1: Denoise
    t0 = time.time()
    denoised_img, filter_applied, noise_sigma = gpu_auto_denoise(img_data, lower_threshold, upper_threshold)
    t1 = time.time()
    metrics["denoise_time"] = round(t1 - t0, 4)
    metrics["noise_sigma"] = round(noise_sigma, 2) if noise_sigma is not None else None
    metrics["filter_applied"] = filter_applied

    # Stage 2: Enhance
    enhanced_img = gpu_enhance_clahe(denoised_img)
    t2 = time.time()
    metrics["enhance_time"] = round(t2 - t1, 4)

    # Stage 3: Segment
    mask, seg_status, seg_info = _run_gpu_segment(enhanced_img, modality)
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
    if seg_status == "unet" and _GPU_CNN_IMPORT_OK:
        final_img = apply_cnn_overlay(enhanced_img, mask)
    else:
        final_img = apply_mask_overlay(enhanced_img, mask)
    return img_path, final_img, metrics


def gpu_process_single_image_advanced(
    img_path,
    img_data,
    noise_mode="none",
    enhance_mode="none",
    segment_mode="none",
    lower_threshold=None,
    upper_threshold=None,
):
    """GPU-accelerated pipeline for advanced/manual mode."""
    img = img_data.copy()
    metrics = {"compute_device": "GPU"}
    modality = detect_image_type(img)
    metrics["modality_detected"] = modality

    # Stage 1: Denoise
    t0 = time.time()
    if noise_mode == "none":
        denoised = img
        metrics["filter_applied"] = "none (GPU)"
    elif noise_mode == "median":
        denoised = median_filter(img)
        metrics["filter_applied"] = "median"
    elif noise_mode == "gaussian":
        denoised = gpu_denoise_gaussian(img, kernel_size=5, sigma=1.0)
        metrics["filter_applied"] = "gaussian (GPU)"
    elif noise_mode == "bilateral":
        denoised = gpu_denoise_bilateral(img)
        metrics["filter_applied"] = "bilateral"
    elif noise_mode == "nlm":
        denoised = gpu_denoise_gaussian(img, kernel_size=7, sigma=2.0)
        metrics["filter_applied"] = "strong gaussian (GPU)"
    elif noise_mode == "auto":
        denoised, action, sigma = gpu_auto_denoise(img, lower_threshold, upper_threshold)
        metrics["filter_applied"] = action
        metrics["noise_sigma"] = round(sigma, 2) if sigma is not None else None
    else:
        denoised = img
        metrics["filter_applied"] = "none"
    t1 = time.time()
    metrics["denoise_time"] = round(t1 - t0, 4)

    # Stage 2: Enhance
    if enhance_mode == "none":
        enhanced = denoised
    elif enhance_mode == "clahe":
        lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l_enh = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(l)
        enhanced = cv2.cvtColor(cv2.merge((l_enh, a, b)), cv2.COLOR_LAB2BGR)
    elif enhance_mode == "gamma":
        enhanced = apply_gamma_correction(denoised, gamma=1.2)
    elif enhance_mode == "unsharp":
        enhanced = gpu_unsharp_masking(denoised)
    elif enhance_mode == "hist":
        enhanced = histogram_equalization(denoised)
    elif enhance_mode == "auto":
        enhanced = gpu_enhance_clahe(denoised)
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
        mask, seg_status, seg_info = _run_gpu_segment(enhanced, modality)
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
        final_img = apply_cnn_overlay(enhanced, mask) if seg_status == "unet" and _GPU_CNN_IMPORT_OK else apply_mask_overlay(enhanced, mask)
        return img_path, final_img, metrics
    elif segment_mode == "unet":
        # U-Net CNN inference (always CPU; PyTorch is CPU-only in this env)
        if _GPU_CNN_IMPORT_OK and _cnn_ok():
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
            # Fallback to GPU K-Means
            mask, seg_status, seg_info = _run_gpu_segment(enhanced, modality)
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
        return img_path, apply_mask_overlay(enhanced, mask), metrics
    else:
        metrics["segment_time"] = 0
        metrics["segmentation_status"] = "skipped"
        return img_path, enhanced, metrics
