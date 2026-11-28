import time
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from image_pipeline import process_single_image_auto, process_single_image_advanced, detect_image_type

try:
    from gpu_pipeline import (
        gpu_process_single_image,
        gpu_process_single_image_advanced,
        is_gpu_available,
        get_gpu_name,
        warmup_gpu,
        GPU_AVAILABLE,
    )
except ImportError:
    GPU_AVAILABLE = False

    def is_gpu_available():
        return False

    def get_gpu_name():
        return None

    def warmup_gpu():
        return None


def _accumulate_stage_timings(results_with_times):
    stage_timings = {"denoise": 0.0, "enhance": 0.0, "segment": 0.0}
    per_image_times = []
    results = []
    for result, img_time in results_with_times:
        results.append(result)
        per_image_times.append(img_time)
        if len(result) == 3:
            m = result[2]
            stage_timings["denoise"] += m.get("denoise_time", 0)
            stage_timings["enhance"] += m.get("enhance_time", 0)
            stage_timings["segment"] += m.get("segment_time", 0)
    return results, stage_timings, per_image_times


def run_serial(args_list, progress_callback=None):
    """Run all images serially on CPU. Returns (results, total_time, stage_timings, per_image_times)."""
    start = time.time()
    pairs = []

    for i, args in enumerate(args_list):
        img_start = time.time()
        result = process_single(*args)
        pairs.append((result, time.time() - img_start))
        if progress_callback:
            progress_callback(i + 1)

    end = time.time()
    results, stage_timings, per_image_times = _accumulate_stage_timings(pairs)
    return results, end - start, stage_timings, per_image_times


def run_parallel(args_list, max_workers=None, progress_callback=None):
    """Run all images with ThreadPoolExecutor. Returns (results, total_time, stage_timings, per_image_times)."""
    start = time.time()
    completed = [0]

    def _process_and_track(args_tuple):
        img_start = time.time()
        result = process_single(*args_tuple)
        img_time = time.time() - img_start

        completed[0] += 1
        if progress_callback:
            progress_callback(completed[0])

        return result, img_time

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        raw_results = list(executor.map(_process_and_track, args_list))

    end = time.time()
    results, stage_timings, per_image_times = _accumulate_stage_timings(raw_results)
    return results, end - start, stage_timings, per_image_times


def run_gpu(args_list, max_workers=None, progress_callback=None):
    """
    Run all images in parallel on GPU using ThreadPoolExecutor + CUDA Streams.
    Each worker thread gets its own non-blocking CUDA stream so transfers,
    GPU kernels, and CPU post-processing overlap concurrently.
    Set max_workers=1 for serial GPU execution.
    """
    import cupy as cp

    start = time.time()
    completed = [0]
    workers = max_workers if max_workers is not None else min(4, max(1, len(args_list)))

    def _process_on_stream(args_tuple):
        gpu_args = (*args_tuple[:8], "gpu")
        img_start = time.time()
        stream = cp.cuda.Stream(non_blocking=True)
        with stream:
            result = process_single(*gpu_args)
            stream.synchronize()
        img_time = time.time() - img_start

        completed[0] += 1
        if progress_callback:
            progress_callback(completed[0])

        return result, img_time

    with ThreadPoolExecutor(max_workers=workers) as executor:
        raw_results = list(executor.map(_process_on_stream, args_list))

    end = time.time()
    results, stage_timings, per_image_times = _accumulate_stage_timings(raw_results)
    return results, end - start, stage_timings, per_image_times


def _process_single_from_path(args_tuple):
    """
    For ProcessPoolExecutor: re-reads the image from disk in the child process
    because numpy arrays are expensive to pickle across processes.
    """
    import cv2
    if len(args_tuple) == 9:
        img_path, _, mode, noise_mode, enhance_mode, segment_mode, lower, upper, compute_device = args_tuple
    else:
        img_path, _, mode, noise_mode, enhance_mode, segment_mode, lower, upper = args_tuple
        compute_device = "cpu"
    img_data = cv2.imread(img_path)
    if img_data is None:
        return img_path, None, {}
    return process_single(img_path, img_data, mode, noise_mode, enhance_mode, segment_mode, lower, upper, compute_device)


def run_process_pool(args_list, max_workers=None, progress_callback=None):
    """Run all images with ProcessPoolExecutor. Returns (results, total_time, stage_timings, per_image_times)."""
    start = time.time()
    pairs = []
    completed_count = 0

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_process_single_from_path, args) for args in args_list]

        for f in futures:
            img_start = time.time()
            result = f.result()
            pairs.append((result, time.time() - img_start))
            completed_count += 1
            if progress_callback:
                progress_callback(completed_count)

    end = time.time()
    results, stage_timings, per_image_times = _accumulate_stage_timings(pairs)
    return results, end - start, stage_timings, per_image_times


def process_single(img_path, img_data, mode, noise_mode, enhance_mode, segment_mode, lower, upper, compute_device="cpu"):
    if compute_device == "gpu" and GPU_AVAILABLE:
        if mode == "advanced":
            return gpu_process_single_image_advanced(
                img_path, img_data, noise_mode, enhance_mode, segment_mode, lower, upper
            )
        return gpu_process_single_image(img_path, img_data, lower, upper, detect_image_type)
    elif mode == "auto":
        return process_single_image_auto(img_path, img_data, lower, upper)
    elif mode == "advanced":
        return process_single_image_advanced(
            img_path, img_data, noise_mode, enhance_mode, segment_mode, lower, upper
        )
    else:
        return img_path, img_data, {}
