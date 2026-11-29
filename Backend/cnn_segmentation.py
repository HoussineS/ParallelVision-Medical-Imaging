"""
Pretrained CNN (U-Net) Segmentation Module for Brain MRI.
Uses `mateuszbuda/brain-segmentation-pytorch` (100% free, pretrained on TCIA LGG MRI).
Gracefully falls back to disabled state if PyTorch is not installed.
"""
import threading
import cv2
import numpy as np

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

_model = None
_model_lock = threading.Lock()
_load_failed = False


def is_cnn_available() -> bool:
    """Return True if PyTorch is available and model loading has not failed."""
    return TORCH_AVAILABLE and not _load_failed


def _get_unet_model():
    """Lazy-load and cache the pretrained U-Net model thread-safely."""
    global _model, _load_failed
    if not TORCH_AVAILABLE or _load_failed:
        return None
    if _model is not None:
        return _model

    with _model_lock:
        if _model is not None:
            return _model
        try:
            model = torch.hub.load(
                "mateuszbuda/brain-segmentation-pytorch",
                "unet",
                in_channels=3,
                out_channels=1,
                init_features=32,
                pretrained=True,
                trust_repo=True,
            )
            model.eval()
            _model = model
        except Exception as e:
            print(f"CNN U-Net load warning: {e}")
            _load_failed = True
            return None
    return _model


def warmup_cnn():
    """Pre-load the U-Net model at startup so user uploads have zero hub-load delay."""
    if not TORCH_AVAILABLE:
        return
    try:
        model = _get_unet_model()
        if model is not None:
            dummy = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
            with torch.no_grad():
                model(dummy)
    except Exception as e:
        print(f"CNN warmup warning: {e}")


def segment_brain_unet(image, threshold: float = 0.5):
    """
    Run pretrained U-Net tumor segmentation on a 2D Brain MRI BGR image.
    Returns (mask_uint8, roi_bbox, max_prob_float) or (None, None, None) if unavailable.
    """
    model = _get_unet_model()
    if model is None:
        return None, None, None

    orig_h, orig_w = image.shape[:2]
    if len(image.shape) == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    mean = resized.mean(axis=(0, 1), keepdims=True)
    std = resized.std(axis=(0, 1), keepdims=True) + 1e-8
    norm = (resized - mean) / std

    tensor = torch.from_numpy(norm.transpose(2, 0, 1)).unsqueeze(0)

    # PyTorch CPU inference is thread-safe in eval mode under no_grad
    with torch.no_grad():
        out = model(tensor)

    prob_256 = out.squeeze().cpu().numpy()
    max_prob = float(np.max(prob_256))

    # Resize probability map back to original resolution
    prob_full = cv2.resize(prob_256, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    binary_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)
    binary_mask[prob_full >= threshold] = 255

    # Clean tiny single-pixel specks while keeping genuine small tumors
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_bbox = None
    final_mask = np.zeros((orig_h, orig_w), dtype=np.uint8)

    valid_contours = [c for c in contours if cv2.contourArea(c) > 20]
    if valid_contours:
        cv2.drawContours(final_mask, valid_contours, -1, 255, -1)
        largest = max(valid_contours, key=cv2.contourArea)
        x, y, bw, bh = cv2.boundingRect(largest)
        roi_bbox = {"x": int(x), "y": int(y), "w": int(bw), "h": int(bh)}

    return final_mask, roi_bbox, max_prob


def apply_cnn_overlay(img, mask):
    """Draw a semi-transparent red highlight + crisp contour outline for CNN detections."""
    red_layer = np.zeros_like(img, dtype=np.uint8)
    mask_gray = mask if len(mask.shape) == 2 else cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    red_layer[mask_gray > 0] = [0, 0, 255]
    overlay = cv2.addWeighted(img, 1.0, red_layer, 0.45, 0)

    contours, _ = cv2.findContours(mask_gray, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
    return overlay
