from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.staticfiles import StaticFiles
import os
import uuid
import shutil
import cv2
import time
from job_store import job_status, job_results, job_progress
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pathlib import Path

from image_pipeline import load_images, calculate_global_noise_thresholds
from processor import (
    run_serial,
    run_parallel,
    run_process_pool,
    run_gpu,
    is_gpu_available,
    get_gpu_name,
    warmup_gpu,
)

try:
    from cnn_segmentation import warmup_cnn, is_cnn_available as _is_cnn_available
    _CNN_AVAILABLE_FN = _is_cnn_available
    _CNN_WARMUP_FN = warmup_cnn
except ImportError:
    _CNN_AVAILABLE_FN = lambda: False
    _CNN_WARMUP_FN = lambda: None

app = FastAPI(title="Parallel Image Processing Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Configure directories for both local and Hugging Face Spaces environments
if os.environ.get('HUGGINGFACE_SPACES'):
    BASE_DIR = Path("/tmp/hf_spaces_data")
else:
    BASE_DIR = Path.cwd()

BASE_DIR.mkdir(parents=True, exist_ok=True)

UPLOAD_DIR = str(BASE_DIR / "uploads")
OUTPUT_DIR = str(BASE_DIR / "outputs")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")


# ── Auto-cleanup old sessions & warm up GPU on startup ───────
@app.on_event("startup")
def startup_tasks():
    """Delete session directories older than 1 hour and warm up GPU JIT kernels."""
    cutoff = time.time() - 3600
    for dir_path in [UPLOAD_DIR, OUTPUT_DIR]:
        if not os.path.isdir(dir_path):
            continue
        for name in os.listdir(dir_path):
            session_dir = os.path.join(dir_path, name)
            if os.path.isdir(session_dir):
                try:
                    if os.path.getmtime(session_dir) < cutoff:
                        shutil.rmtree(session_dir, ignore_errors=True)
                except Exception:
                    pass
    warmup_gpu()
    _CNN_WARMUP_FN()


@app.get("/api/health")
def health_check():
    return {
        "status": "online",
        "environment": "huggingface_spaces" if os.environ.get('HUGGINGFACE_SPACES') else "local",
        "gpu_available": is_gpu_available(),
        "gpu_name": get_gpu_name(),
        "cnn_available": _CNN_AVAILABLE_FN(),
    }


@app.get("/outputs/{session_id}/{filename}")
def get_output_file(session_id: str, filename: str):
    path = os.path.join(OUTPUT_DIR, session_id, filename)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="File not found")
    return FileResponse(path)


@app.post("/upload")
async def upload_images(
    background_tasks: BackgroundTasks,
    files: list[UploadFile] = File(...),
    mode: str = Form("auto"),
    noise_mode: str = Form("auto"),
    enhance_mode: str = Form("auto"),
    segment_mode: str = Form("auto"),
    benchmark: str = Form("true"),
    executor_type: str = Form("thread"),
    max_workers: str = Form("auto"),
    compute_device: str = Form("cpu"),
):
    session_id = uuid.uuid4().hex[:8]
    total_images = len(files)
    job_status[session_id] = "processing"
    job_progress[session_id] = {"completed": 0, "total": total_images, "stage": "uploading"}

    session_upload = os.path.join(UPLOAD_DIR, session_id)
    session_output = os.path.join(OUTPUT_DIR, session_id)

    os.makedirs(session_upload, exist_ok=True)
    os.makedirs(session_output, exist_ok=True)

    img_paths = []
    for file in files:
        safe_name = Path(file.filename).name if file.filename else f"image_{uuid.uuid4().hex[:6]}.png"
        path = os.path.join(session_upload, safe_name)
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        img_paths.append(path)

    background_tasks.add_task(
        process_job,
        session_id,
        img_paths,
        mode,
        noise_mode,
        enhance_mode,
        segment_mode,
        benchmark == "true",
        executor_type,
        max_workers,
        compute_device,
    )

    return {
        "session_id": session_id,
        "totalImages": total_images
    }


@app.get("/status/{session_id}")
def get_status(session_id: str):
    if session_id not in job_status:
        raise HTTPException(
            status_code=404,
            detail="Session ID not found"
        )

    progress = job_progress.get(session_id, {})
    return {
        "session_id": session_id,
        "status": job_status[session_id],
        "completed": progress.get("completed", 0),
        "total": progress.get("total", 0),
        "stage": progress.get("stage", ""),
    }


def _run_cpu_parallel(args_list, executor_type, workers, progress_callback=None):
    if executor_type == "process":
        return run_process_pool(args_list, max_workers=workers, progress_callback=progress_callback)
    return run_parallel(args_list, max_workers=workers, progress_callback=progress_callback)


def process_job(
    session_id,
    img_paths,
    mode,
    noise_mode,
    enhance_mode,
    segment_mode,
    run_benchmark,
    executor_type,
    max_workers_str,
    compute_device,
):
    try:
        total = len(img_paths)
        job_progress[session_id] = {"completed": 0, "total": total, "stage": "loading"}

        image_data_list = load_images(img_paths)
        lower, upper = calculate_global_noise_thresholds(image_data_list)

        # Always build CPU args list cleanly; GPU overrides device cleanly inside run_gpu
        cpu_args_list = [
            (path, data, mode, noise_mode, enhance_mode, segment_mode, lower, upper, "cpu")
            for path, data in image_data_list
        ]

        workers = None if max_workers_str == "auto" else int(max_workers_str)

        def progress_cb(completed):
            job_progress[session_id] = {"completed": completed, "total": total, "stage": "processing"}

        # Fallback to CPU if GPU requested when unavailable
        effective_device = compute_device
        if compute_device in ("gpu", "compare") and not is_gpu_available():
            effective_device = "cpu"

        # ── Serial CPU benchmark (optional) ──
        serial_time = None
        serial_stage_timings = None
        serial_per_image = None
        if run_benchmark:
            job_progress[session_id]["stage"] = "serial_benchmark"
            _, serial_time, serial_stage_timings, serial_per_image = run_serial(cpu_args_list)

        cpu_vs_gpu = None

        if effective_device == "compare":
            # Run BOTH Parallel CPU and GPU on the same batch
            job_progress[session_id] = {"completed": 0, "total": total, "stage": "cpu_processing"}
            cpu_results, cpu_time, cpu_stage_timings, cpu_per_image = _run_cpu_parallel(
                cpu_args_list, executor_type, workers, progress_callback=progress_cb
            )

            job_progress[session_id] = {"completed": 0, "total": total, "stage": "gpu_processing"}
            gpu_results, gpu_time, gpu_stage_timings, gpu_per_image = run_gpu(
                cpu_args_list, max_workers=workers, progress_callback=progress_cb
            )

            parallel_results = gpu_results
            parallel_time = gpu_time
            parallel_stage_timings = gpu_stage_timings
            parallel_per_image = gpu_per_image

            cpu_vs_gpu = {
                "cpu_time_sec": round(cpu_time, 4),
                "gpu_time_sec": round(gpu_time, 4),
                "gpu_speedup_over_cpu": round(cpu_time / gpu_time, 2) if gpu_time > 0 else 0,
                "cpu_stage_timings": {k: round(v, 4) for k, v in cpu_stage_timings.items()},
                "gpu_stage_timings": {k: round(v, 4) for k, v in gpu_stage_timings.items()},
                "cpu_per_image_times": [round(t, 4) for t in cpu_per_image],
                "gpu_per_image_times": [round(t, 4) for t in gpu_per_image],
            }

        elif effective_device == "gpu":
            job_progress[session_id]["stage"] = "gpu_processing"
            parallel_results, parallel_time, parallel_stage_timings, parallel_per_image = run_gpu(
                cpu_args_list, max_workers=workers, progress_callback=progress_cb
            )

        else:
            job_progress[session_id]["stage"] = "parallel_processing"
            parallel_results, parallel_time, parallel_stage_timings, parallel_per_image = _run_cpu_parallel(
                cpu_args_list, executor_type, workers, progress_callback=progress_cb
            )

        speedup = None
        if serial_time and parallel_time > 0:
            speedup = round(serial_time / parallel_time, 2)

        response_images = []
        for result_tuple in parallel_results:
            path = result_tuple[0]
            img = result_tuple[1]
            per_image_metrics = result_tuple[2] if len(result_tuple) == 3 else {}

            name = os.path.basename(path)
            out_path = os.path.join(OUTPUT_DIR, session_id, f"final_{name}")
            if img is not None:
                cv2.imwrite(out_path, img)

            response_images.append({
                "original": f"/uploads/{session_id}/{os.path.basename(path)}",
                "processed": f"/outputs/{session_id}/final_{name}",
                "filename": name,
                "metrics": per_image_metrics,
            })

        job_results[session_id] = {
            "session_id": session_id,
            "metrics": {
                "serial_time_sec": round(serial_time, 2) if serial_time else None,
                "parallel_time_sec": round(parallel_time, 2),
                "speedup": speedup,
                "executor_type": executor_type,
                "compute_device": effective_device,
                "gpu_available": is_gpu_available(),
                "gpu_name": get_gpu_name(),
                "max_workers": workers if workers else "auto",
                "total_images": total,
                "stage_timings": {
                    "parallel": {k: round(v, 4) for k, v in parallel_stage_timings.items()},
                    "serial": {k: round(v, 4) for k, v in serial_stage_timings.items()} if serial_stage_timings else None,
                },
                "per_image_times": {
                    "parallel": [round(t, 4) for t in parallel_per_image],
                    "serial": [round(t, 4) for t in serial_per_image] if serial_per_image else None,
                },
                "cpu_vs_gpu": cpu_vs_gpu,
            },
            "results": response_images
        }

        job_status[session_id] = "done"
        job_progress[session_id] = {"completed": total, "total": total, "stage": "done"}

    except Exception as e:
        import traceback
        traceback.print_exc()
        job_status[session_id] = "error"
        job_results[session_id] = {"error": str(e)}


@app.get("/results/{session_id}")
def get_results(session_id: str):
    if session_id not in job_status:
        raise HTTPException(
            status_code=404,
            detail="Session ID not found"
        )
    if job_status.get(session_id) != "done":
        return {"status": job_status.get(session_id)}

    return job_results[session_id]
