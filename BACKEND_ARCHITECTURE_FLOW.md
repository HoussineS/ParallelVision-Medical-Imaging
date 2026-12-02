# ParallelVision — Backend Architecture Flow (Lines & Arrows Guide)

> Architecture flow guide for ParallelVision.  
> Focused on how the **Backend main process** (`Backend/main.py`) boots, accepts jobs, splits work across CPU / GPU / CNN, and returns results.

---

## 1. Full System Overview (Frontend <---> Backend)

```text
[ React Frontend :8080 ] (Dashboard.tsx + lib/api.ts)
        |
        |--- 1. GET /api/health ------------------------> [ Backend/main.py :8000 ]
        |                                                       |---> is_gpu_available()
        |                                                       |---> get_gpu_name()
        |<-- { status, gpu_available, gpu_name, cnn_available } +---> _is_cnn_available()
        |
        |--- 2. POST /upload (files + options) ---------> upload_images()
        |                                                       |---> save files to Backend/uploads/{session_id}/
        |                                                       |---> background_tasks.add_task(process_job, ...)
        |<-- { session_id, totalImages } -----------------------+  (returns immediately, non-blocking)
        |
        |--- 3. GET /status/{session_id} (every 800ms) -> get_status()
        |<-- { status, completed, total, stage } <------- reads job_store.py (job_status, job_progress)
        |
        |--- 4. GET /results/{session_id} --------------> get_results()
        |<-- { session_id, metrics, results[] } <-------- reads job_store.py (job_results)
        |
        |--- 5. GET /outputs/{session_id}/final_*.png --> get_output_file()
        |<-- processed PNG/JPG binary <------------------ FileResponse from Backend/outputs/{session_id}/
```

---

## 2. Backend Startup Flow (`@app.on_event("startup")`)

```text
uvicorn main:app
        |
        +---> startup_tasks()
                |
                |---> Clean old session folders (> 1 hour old)
                |       |---> Backend/uploads/*
                |       +---> Backend/outputs/*
                |
                |---> warmup_gpu()  (gpu_pipeline.py)
                |       |---> if GPU_AVAILABLE (CuPy installed):
                |               |---> run dummy 64x64 image through:
                |               |       gpu_estimate_noise_mad()
                |               |       gpu_denoise_gaussian()
                |               |       gpu_enhance_clahe()
                |               |       gpu_segment_kmeans()
                |               +---> cp.cuda.get_current_stream().synchronize()
                |                     (compiles CUDA JIT kernels once at boot)
                |
                +---> _CNN_WARMUP_FN() -> warmup_cnn()  (cnn_segmentation.py)
                        |---> if TORCH_AVAILABLE:
                                |---> _get_unet_model()
                                |       |---> torch.hub.load("mateuszbuda/brain-segmentation-pytorch", "unet")
                                |             (reads from C:\Users\<you>\.cache\torch\hub\ if already downloaded)
                                +---> run dummy (1, 3, 256, 256) tensor through model(dummy)
```

---

## 3. Main Backend Process (`upload_images` ---> `process_job` in `Backend/main.py`)

This is the core heart of the backend:

```text
POST /upload  --->  upload_images(...)
                        |
                        |---> generate 8-char session_id = uuid.uuid4().hex[:8]
                        |---> job_status[session_id]   = "processing"
                        |---> job_progress[session_id] = { completed: 0, total, stage: "uploading" }
                        |---> copy uploaded files into Backend/uploads/{session_id}/
                        |---> schedule FastAPI BackgroundTasks -> process_job(...)
                        +---> return { session_id, totalImages } to client right away


[ Background Thread: process_job(...) ]
        |
        |---> STAGE: "loading"
        |       |---> image_data_list = load_images(img_paths)
        |       |       (reads each image once with cv2.imread -> list of (path, ndarray))
        |       |---> lower, upper = calculate_global_noise_thresholds(image_data_list)
        |       |       (runs estimate_noise_mad() on every image -> computes batch median & std)
        |       +---> build cpu_args_list = [(path, img, mode, noise, enhance, segment, lower, upper, "cpu"), ...]
        |
        |---> Check GPU availability:
        |       if compute_device in ("gpu", "compare") and not is_gpu_available():
        |               effective_device = "cpu"   (automatic safe fallback)
        |
        |---> OPTIONAL SERIAL BENCHMARK (if benchmark == "true"):
        |       |---> STAGE: "serial_benchmark"
        |       +---> run_serial(cpu_args_list)
        |               |---> simple Python for-loop: 1 image at a time on 1 CPU core
        |               +---> returns (results, serial_time, serial_stage_timings, serial_per_image)
        |
        |---> MAIN PARALLEL EXECUTION (branches on effective_device):
        |       |
        |       |==[ "compare" ]=============================================================>
        |       |    |---> STAGE: "cpu_processing"
        |       |    |       +---> _run_cpu_parallel(cpu_args_list, executor_type, workers)
        |       |    |               (produces cpu_time, cpu_stage_timings, cpu_per_image)
        |       |    |
        |       |    |---> STAGE: "gpu_processing"
        |       |    |       +---> run_gpu(cpu_args_list, max_workers=workers)
        |       |    |               (produces gpu_results, gpu_time, gpu_stage_timings, gpu_per_image)
        |       |    |
        |       |    +---> build cpu_vs_gpu = { cpu_time_sec, gpu_time_sec, gpu_speedup_over_cpu, ... }
        |       |          (final saved output images come from gpu_results)
        |       |
        |       |==[ "gpu" ]=================================================================>
        |       |    +---> STAGE: "gpu_processing"
        |       |            +---> run_gpu(cpu_args_list, max_workers=workers)
        |       |
        |       +==[ "cpu" ]=================================================================>
        |            +---> STAGE: "parallel_processing"
        |                    +---> _run_cpu_parallel(cpu_args_list, executor_type, workers)
        |
        |---> SAVE OUTPUTS & BUILD RESPONSE
        |       |---> for each (path, final_img, per_image_metrics) in parallel_results:
        |       |       |---> cv2.imwrite("Backend/outputs/{session_id}/final_{name}", final_img)
        |       |       +---> append { original, processed, filename, metrics }
        |       |
        |       |---> compute speedup = round(serial_time / parallel_time, 2)
        |       |---> write full payload to job_results[session_id]
        |       |---> job_status[session_id]   = "done"
        |       +---> job_progress[session_id] = { completed: total, total, stage: "done" }
        |
        |--- (On any exception) ---> traceback.print_exc()
                                 |---> job_status[session_id]  = "error"
                                 +---> job_results[session_id] = { "error": str(e) }
```

---

## 4. Inside `Backend/processor.py` (How Parallelism Actually Executes)

```text
_run_cpu_parallel() / run_gpu() / run_serial()
        |
        |---> 1. run_serial(args_list)
        |       +---> for args in args_list: process_single(*args)   [1 core, sequential]
        |
        |---> 2. run_parallel(args_list)  [executor_type == "thread"]
        |       +---> ThreadPoolExecutor(max_workers=workers)
        |               |---> worker threads share RAM (zero image copy/pickle cost)
        |               +---> OpenCV C++ calls release Python GIL -> multi-core speed
        |
        |---> 3. run_process_pool(args_list)  [executor_type == "process"]
        |       +---> ProcessPoolExecutor(max_workers=workers)
        |               |---> spawns separate OS Python processes (bypasses GIL completely)
        |               +---> calls _process_single_from_path():
        |                       re-reads image from disk inside child process via cv2.imread(img_path)
        |                       (avoids pickling large NumPy arrays over IPC pipes)
        |
        +---> 4. run_gpu(args_list)  [compute_device == "gpu"]
                +---> ThreadPoolExecutor(max_workers = workers or min(4, len(args_list)))
                        |---> each thread creates its own non-blocking CUDA stream:
                        |       stream = cp.cuda.Stream(non_blocking=True)
                        |       with stream:
                        |           process_single(..., compute_device="gpu")
                        |           stream.synchronize()
                        +---> overlaps CPU prep + Host<->Device copies + GPU kernels across streams


process_single(...)  --->  Dispatcher per image:
        |
        |---> compute_device == "gpu" and GPU_AVAILABLE?
        |       |---> mode == "advanced" ---> gpu_process_single_image_advanced(...)
        |       +---> mode == "auto"     ---> gpu_process_single_image(...)
        |
        |---> mode == "auto"             ---> process_single_image_auto(...)       [CPU]
        |---> mode == "advanced"         ---> process_single_image_advanced(...)   [CPU]
        +---> else                       ---> return (img_path, img_data, {})
```

---

## 5. Per-Image Processing Pipeline (CPU vs GPU vs CNN)

Every single image flows through **3 sequential stages**: **Denoise ---> Enhance ---> Segment**.

### A. CPU Auto Pipeline (`process_single_image_auto` in `image_pipeline.py`)

```text
[ Raw Image (BGR ndarray) ]
        |
        |---> 0. detect_image_type(img)
        |       +---> returns "natural" | "chest_ct" | "brain_ct" | "brain_mri" | "unknown"
        |
        |---> 1. Stage 1: auto_denoise(img, lower, upper)
        |       |---> sigma = estimate_noise_mad(img)  [Laplacian 3x3 + MAD / 0.6745]
        |       |---> sigma < lower  ---> "Skip"
        |       |---> sigma < upper  ---> "Mild Bilateral"  (cv2.bilateralFilter)
        |       +---> sigma >= upper ---> "Strong NLM"      (cv2.fastNlMeansDenoisingColored)
        |
        |---> 2. Stage 2: auto_enhance(denoised)
        |       |---> BGR -> LAB -> CLAHE on L-channel (clipLimit=3.0, tile=8x8) -> BGR
        |       +---> Unsharp Masking (GaussianBlur 5x5, alpha=1.5)
        |
        +---> 3. Stage 3: auto_segment(enhanced, modality)
                |
                |---> modality == "natural"  ---> skip (return None)
                |
                |---> modality == "brain_mri" and is_cnn_available()?
                |       |---> segment_brain_unet(enhanced)  [PyTorch U-Net on CPU]
                |       |       |---> resize 256x256 -> z-score norm -> UNet -> sigmoid -> resize back
                |       |       +---> returns (mask, roi_bbox, max_prob)
                |       |---> if max_prob >= 0.5:
                |       |       +---> apply_cnn_overlay()  [45% red fill + 2px cyan contour]
                |       +---> else (nothing detected):
                |               +---> fallback -> segment_mri_robust()
                |
                |---> modality == "chest_ct"
                |       +---> segment_chest_ct()  [dark lung mask -> bright nodules > mean + 1.5*std]
                |             +---> apply_mask_overlay() [40% red fill]
                |
                +---> modality == "brain_ct" (or MRI fallback)
                        +---> segment_mri_robust()
                                |---> strip_skull() [Otsu + morph close + largest contour + erode 11x11 x2]
                                |---> cv2.kmeans(k=3) inside brain mask only
                                |       |---> brain_ct  : cluster farthest from median intensity
                                |       +---> brain_mri : brightest cluster
                                +---> apply_mask_overlay() [40% red fill]
```

### B. GPU Auto Pipeline (`gpu_process_single_image` in `gpu_pipeline.py`)

```text
[ Raw Image on Host RAM ]  (running inside Thread + non-blocking CUDA Stream)
        |
        |---> 0. detect_image_type(img)  [CPU OpenCV histogram]
        |
        |---> 1. Stage 1: gpu_auto_denoise(img, lower, upper)
        |       |---> gpu_estimate_noise_mad()  [CuPy array -> cupyx.scipy.ndimage.convolve -> cp.median]
        |       |---> sigma < lower  ---> "Skip (GPU)"
        |       |---> sigma < upper  ---> "Mild Bilateral (GPU)"   [cv2.bilateralFilter]
        |       +---> sigma >= upper ---> "Strong Gaussian (GPU)"  [cupyx Gaussian on 3D GPU tensor]
        |
        |---> 2. Stage 2: gpu_enhance_clahe(denoised)
        |       |---> OpenCV LAB CLAHE on L-channel
        |       +---> upload to GPU -> cupyx Gaussian blur -> GPU unsharp mask -> cp.asnumpy()
        |
        +---> 3. Stage 3: _run_gpu_segment(enhanced, modality)
                |
                |---> modality == "natural" ---> skip
                |
                |---> modality == "brain_mri" and _cnn_ok()?
                |       |---> segment_brain_unet(enhanced)  [PyTorch CPU U-Net; torch is CPU-only]
                |       |---> if max_prob >= 0.5 ---> apply_cnn_overlay() [red fill + cyan outline]
                |       +---> else               ---> fallback to gpu_segment_kmeans()
                |
                |---> modality == "chest_ct" ---> segment_chest_ct() + apply_mask_overlay()
                |
                +---> modality == "brain_ct" (or MRI fallback) ---> gpu_segment_kmeans()
                        |---> GPU threshold (gray_gpu > mean) -> CPU morph close/erode (strip skull)
                        |---> _gpu_kmeans_1d(brain_pixels_gpu, k=3, max_iter=15)  [pure CUDA CuPy vector math]
                        |---> reconstruct binary mask on GPU -> cp.asnumpy()
                        +---> largest contour (> 50 px) -> apply_mask_overlay() [red fill]
```

### C. Manual / Advanced Mode Differences (`mode == "advanced"`)

```text
process_single_image_advanced(...)  /  gpu_process_single_image_advanced(...)
        |
        |---> noise_mode:   "none" | "median" | "gaussian" | "bilateral" | "nlm" | "auto"
        |---> enhance_mode: "none" | "clahe"  | "gamma"    | "unsharp"   | "hist" | "auto"
        +---> segment_mode:
                |---> "none"    ---> skip segmentation
                |---> "auto"    ---> same modality-aware dispatcher as Auto Pilot
                |---> "grabcut" ---> cv2.grabCut() with 20% center rectangle
                +---> "unet"    ---> force segment_brain_unet() regardless of modality
                                     |---> max_prob >= 0.5 -> apply_cnn_overlay() + status "unet"
                                     |---> max_prob < 0.5  -> no red mask + status "unet_no_roi"
                                     +---> CNN unavailable -> fallback to K-Means ("kmeans_fallback")
```

---

## 6. In-Memory State (`Backend/job_store.py`)

```text
job_store.py (shared Python dicts inside the FastAPI process)
   |
   |---> job_status[session_id]   : "processing" ---> "done" | "error"
   |---> job_progress[session_id] : { completed: int, total: int, stage: str }
   |       stages in order:
   |       "uploading" -> "loading" -> "serial_benchmark" (optional)
   |         -> "cpu_processing" / "gpu_processing" / "parallel_processing" / "processing"
   |         -> "done"
   +---> job_results[session_id]  : { session_id, metrics: {...}, results: [...] }
```

---

## 7. Quick File Map

```text
Backend/
  |---> main.py              # API routes, background job orchestration, startup & cleanup
  |---> job_store.py         # In-memory dicts for status, progress, and results
  |---> processor.py         # Serial, ThreadPool, ProcessPool, and CUDA Stream executors
  |---> image_pipeline.py    # CPU algorithms (MAD, CLAHE, skull strip, K-Means, Chest CT, GrabCut)
  |---> gpu_pipeline.py      # CUDA / CuPy kernels & GPU K-Means + U-Net dispatch
  +---> cnn_segmentation.py  # Thread-safe lazy loader & inference for pretrained U-Net CNN
```
