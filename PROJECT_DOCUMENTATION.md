# ParallelVision — Complete Architecture, Algorithms, Parallelism & UI Guide

> A study and presentation guide explaining how **ParallelVision** works from end to end, which computer-vision algorithms it runs, how **CPU and GPU parallelism** are implemented, and what the **red highlight** and **text badges** on each image mean.

---

## 1. System Architecture

ParallelVision is split into two parts: a **React + TypeScript frontend** (user interface) and a **Python FastAPI backend** (image processing and parallel/GPU computation).

```mermaid
flowchart TD
    UI["Frontend (React + Vite on :8080)<br/>Dashboard.tsx, AdvancedControls.tsx, api.ts"] -->|POST /upload + options| API["Backend API (FastAPI on :8000)<br/>main.py"]
    API -->|Sanitize filenames & save| Disk["Session Storage<br/>uploads/<session_id>/"]
    API -->|Background Task| Job["process_job() & job_store.py<br/>Tracks real completed/total progress"]
    UI -->|Poll GET /status/session_id| Job

    Job -->|Load once + MAD noise thresholds| Prep["image_pipeline.py<br/>load_images() & calculate_global_noise_thresholds()"]
    Prep --> Router{"Compute Engine<br/>(processor.py)"}

    Router -->|Serial Benchmark ON| Ser["run_serial()<br/>1 image at a time on CPU"]
    Router -->|CPU Parallel| CPU["run_parallel() ThreadPool<br/>or run_process_pool() ProcessPool"]
    Router -->|GPU Parallel| GPU["run_gpu()<br/>ThreadPool + CUDA Streams (gpu_pipeline.py)"]
    Router -->|Compare CPU vs GPU| Both["Runs BOTH Parallel CPU & Parallel GPU<br/>on identical batch"]

    Ser --> Out["Save final_<name> to outputs/<session_id>/<br/>Return metrics + stage timings"]
    CPU --> Out
    GPU --> Out
    Both --> Out
    UI -->|GET /results/session_id| Out
```

### Key Files & Responsibilities

| Layer | File | What It Does |
|-------|------|--------------|
| **Frontend UI** | `Frontend/src/pages/Dashboard.tsx` | Main workspace: mode tabs, CPU/GPU/Compare selector, live progress bar, metrics & CPU-vs-GPU comparison cards, before/after comparison slider, ZIP download |
| **Frontend Controls** | `Frontend/src/components/AdvancedControls.tsx` | Manual controls: Denoise, Enhance, Segment, Executor Type (`ThreadPool`/`ProcessPool`), Worker/Stream Count, Serial Benchmark toggle |
| **API Client** | `Frontend/src/lib/api.ts` | TypeScript interfaces, uploads images with `FormData`, polls `/status/{session_id}`, fetches capabilities (`/api/health`) and results |
| **Backend Server** | `Backend/main.py` | FastAPI endpoints (`/api/health`, `/upload`, `/status/{session_id}`, `/results/{session_id}`), filename sanitization, old-session cleanup & GPU warmup on startup |
| **Job State** | `Backend/job_store.py` | In-memory dictionaries (`job_status`, `job_results`, `job_progress`) tracking live progress per `session_id` |
| **Parallel Engine** | `Backend/processor.py` | Implements `run_serial`, `run_parallel` (`ThreadPoolExecutor`), `run_process_pool` (`ProcessPoolExecutor`), and `run_gpu` (CUDA Streams) + stage timing aggregation |
| **CPU CV Pipeline** | `Backend/image_pipeline.py` | Classical OpenCV + NumPy algorithms for noise estimation, modality detection, skull stripping, denoising, enhancement, and segmentation |
| **GPU CV Pipeline** | `Backend/gpu_pipeline.py` | CuPy CUDA kernels for noise estimation, GPU Gaussian blur, GPU unsharp masking, and pure vectorized GPU K-Means (`_gpu_kmeans_1d`) |

---

## 2. Algorithms Used (Step-by-Step Pipeline)

Every image passes through a **4-stage pipeline**: Modality Detection → Denoising → Enhancement → Segmentation.

### Stage 0: Modality Detection (`detect_image_type`)
Before processing, the system inspects pixel channels, mean brightness, dark pixel ratio (`< 30`), bright pixel ratio (`> 200`), and aspect ratio to classify the image:
- **`natural`**: RGB color channels differ (`max(means) - min(means) >= 5`) and `std > 30` → segmentation is skipped (it is not a grayscale medical scan).
- **`chest_ct`**: Wide aspect ratio (`> 1.1`) and large dark air regions (`> 35%` pixels `< 30`).
- **`brain_ct`**: Dark background (`> 25%` pixels `< 30`), `mean_intensity < 80`, low saturated bright pixels (`< 5%`).
- **`brain_mri`**: Grayscale / near-grayscale (`max(means) - min(means) < 15`) not matching CT criteria.

---

### Stage 1: Noise Estimation & Adaptive Denoising

#### How Noise Is Measured (`estimate_noise_mad` / `gpu_estimate_noise_mad`)
Uses the **Laplacian + Median Absolute Deviation (MAD)** estimator:
1. Convert image to grayscale and apply a 3×3 **Laplacian kernel** (`[[0, 1, 0], [1, -4, 1], [0, 1, 0]]`) to extract high-frequency intensity variations (noise + edges).
2. Take the median of absolute Laplacian values: $\text{MAD} = \text{median}(|\nabla^2 I|)$.
3. Normalize to Gaussian noise standard deviation:
   $$\sigma = \frac{\text{MAD}}{0.6745}$$
4. Across the whole uploaded batch (`calculate_global_noise_thresholds`), compute adaptive thresholds from the batch median and standard deviation:
   - $\text{lower} = \max(5.0, \text{median}(\sigma) - 0.5 \cdot \text{std}(\sigma))$
   - $\text{upper} = \text{median}(\sigma) + 0.75 \cdot \text{std}(\sigma)$

#### Filter Selection
- **In Auto Mode**:
  - $\sigma < \text{lower}$ → **Skip** (image is already clean; preserves fine medical detail).
  - $\text{lower} \le \sigma < \text{upper}$ → **Mild Bilateral Filter** (`cv2.bilateralFilter`, `d=9`): smooths noise while preserving edges.
  - $\sigma \ge \text{upper}$ → **Strong Denoising**:
    - On **CPU**: **Non-Local Means (`cv2.fastNlMeansDenoisingColored`, `h=10`)** — compares patches across a search window (`21×21`) to remove heavy noise while keeping textures.
    - On **GPU**: **Strong 3D Gaussian Filter (`cupyx.scipy.ndimage.gaussian_filter`, `sigma=2.0`)** — runs directly on CUDA cores in one memory transfer.
- **In Manual Override Mode**, you can force: `None`, `Median Filter`, `Gaussian Blur`, `Bilateral Filter`, or `Non-Local Means`.

---

### Stage 2: Contrast & Edge Enhancement

- **Auto Enhance (`auto_enhance` / `gpu_enhance_clahe`)**:
  1. **CLAHE (Contrast Limited Adaptive Histogram Equalization)** in **LAB color space**: converts BGR → LAB, enhances only the **L (Luminance)** channel (`clipLimit=3.0`, `tileGridSize=8×8`) so local tissue contrast improves without washing out colors or over-amplifying flat regions.
  2. **Unsharp Masking (`alpha=1.5`)**: blurs the image with a Gaussian filter (`sigma=1.0`), subtracts the blur to extract edges, and adds $1.5\times$ those edges back to sharpen lesion and tissue boundaries:
     $$I_{\text{sharp}} = \text{clip}\big(I + 1.5 \cdot (I - G_\sigma * I),\; 0,\; 255\big)$$
- **Manual Override Options**: `CLAHE`, `Gamma Correction` ($\gamma = 1.2$), `Unsharp Masking`, `Histogram Equalization` (on Y channel in YUV space), or `None`.

---

### Stage 3: Segmentation & Region of Interest (ROI) Extraction

1. **Skull Stripping (`strip_skull`)** — used for `brain_mri` and `brain_ct`:
   - Applies **Otsu automatic thresholding** (`cv2.THRESH_OTSU`) to separate head foreground from black background.
   - Applies morphological closing (`15×15` ellipse) and finds the **largest external contour** (the head/brain outline).
   - **Erodes** the mask inward (`11×11` ellipse, 2 iterations) to peel away the bright outer skull ring so bone is **not** mistaken for a brain abnormality.
2. **K-Means Clustering (`k = 3`)** — splits pixels inside the brain mask into 3 intensity groups (dark/CSF, medium/gray-white matter, bright/anomaly):
   - On **CPU**: `cv2.kmeans` with `10` random restarts.
   - On **GPU**: custom vectorized **`_gpu_kmeans_1d`** running directly on CUDA cores with deterministic centroids (`linspace(min, max, 3)`) up to 15 iterations.
   - **Target cluster rule**:
     - For `brain_mri`: picks the **brightest** cluster (hyperintense enhanced tissue).
     - For `brain_ct`: picks the cluster **farthest from the median brain intensity** (catches both bright hyperdense hemorrhage and dark hypodense infarct).
3. **Chest CT Lung Extraction (`segment_chest_ct`)** — used for `chest_ct`:
   - Uses inverse thresholding (`< 60`) + morphological open/close to extract the two dark air-filled lung cavities (top 2 largest contours), then flags bright internal regions exceeding $\mu_{\text{lung}} + 1.5\sigma_{\text{lung}}$ (potential nodules/opacities).
4. **Morphological Cleanup**:
   - Applies **Morphological Opening** (`5×5` ellipse, 2 iterations) to remove isolated pixel noise speckles.
   - Selects the **largest contour** (area $> 50\text{ px}$ for brain, $> 20\text{ px}$ for chest), computes its bounding box (`roi_bbox`) and area percentage (`roi_area_pct`).
5. **Manual Alternative — GrabCut (`grabcut_segmentation`)**:
   - Interactive-style foreground/background graph-cut (`cv2.grabCut`, 5 iterations) initialized with a centered rectangle (`20%` margin on each edge).

---

## 3. How CPU and GPU Parallelism Work

The project demonstrates **4 execution strategies** so you can compare them directly:

```
Serial CPU:      [Img1] → [Img2] → [Img3] → [Img4]          (1 core, one after another)

CPU ThreadPool:  Thread 1: [Img1] ─┐
                 Thread 2: [Img2] ─┼─ (OpenCV C++ releases Python GIL)
                 Thread 3: [Img3] ─┘

CPU ProcessPool: Process 1 (own Python + memory): [Img1]
                 Process 2 (own Python + memory): [Img2]     (true multi-process parallelism)

GPU CUDA:        Inside each image: 2,048+ CUDA cores process all pixels simultaneously
                 Across images:     Stream 1: [H2D][Kernels][D2H]
                                    Stream 2:    [H2D][Kernels][D2H]   (CUDA Streams overlap!)
```

### A. CPU Parallelism (`Backend/processor.py`)
1. **Serial CPU (`run_serial`)**: Baseline single-threaded loop processing images one by one. Used when **Serial Benchmark** is enabled to calculate speedup: $\text{Speedup} = T_{\text{serial}} / T_{\text{parallel}}$.
2. **ThreadPool (`run_parallel`)**: Uses Python `concurrent.futures.ThreadPoolExecutor(max_workers=N)`. Even though Python has a Global Interpreter Lock (GIL), OpenCV's heavy C++ operations (`bilateralFilter`, `fastNlMeansDenoisingColored`, `kmeans`) release the GIL, allowing multiple CPU threads to run concurrently while sharing loaded NumPy arrays in RAM with zero copying overhead.
3. **ProcessPool (`run_process_pool`)**: Uses `ProcessPoolExecutor(max_workers=N)` to spawn separate OS processes (completely bypassing the GIL). To avoid expensive serialization (pickling) of large image arrays across processes, `_process_single_from_path` passes only the file path and parameters, and each child process reads its own image from disk with `cv2.imread`.

### B. GPU Parallelism (`Backend/gpu_pipeline.py` + `run_gpu`)
GPU computing works on **two levels of parallelism at once**:
1. **Pixel-Level Parallelism (SIMT on CUDA Cores)**:
   - Instead of looping over pixels on 4–16 CPU cores, CuPy sends the image array to VRAM on your **NVIDIA GeForce RTX 3050 Laptop GPU** and launches CUDA kernels where thousands of threads compute Laplacian noise (`convolve`), Gaussian blur (`gaussian_filter`), unsharp masking, and `_gpu_kmeans_1d` clustering across all pixels simultaneously.
   - On server startup, `warmup_gpu()` compiles and caches CuPy's CUDA kernels once so the first user upload has no JIT-compilation delay.
2. **Batch-Level Parallelism (CUDA Streams + ThreadPool)**:
   - `run_gpu(args_list, max_workers=N)` pairs `ThreadPoolExecutor` with non-blocking CUDA Streams (`cp.cuda.Stream(non_blocking=True)`).
   - Each worker thread executes its image inside its own stream (`with stream: ... stream.synchronize()`), overlapping CPU-to-GPU memory transfers, GPU kernel execution, and CPU contour extraction across multiple images simultaneously.
   - Setting **Parallel Workers** to `1` runs 1 CUDA Stream (Serial GPU); setting it to `4` or `Auto` runs multiple concurrent CUDA Streams (Parallel GPU).

### Real Measured Benchmark (10 MRI/CT Images on RTX 3050 Laptop GPU)

| Execution Mode | Time | Speedup vs Serial CPU |
|---|---|---|
| **Serial CPU** (1 core) | `1.72s` | `1.00x` |
| **Parallel CPU** (`ThreadPool`, 4 workers) | `0.8276s` | `2.08x` |
| **Serial GPU** (1 CUDA Stream) | `0.62s` | `2.77x` |
| **Parallel GPU** (4 CUDA Streams + GPU K-Means) | **`0.3262s`** | **`5.26x`** (**`2.54x`** faster than Parallel CPU) |

---

## 4. What Does the Red Color on Processed Images Mean?

In `apply_mask_overlay(img, mask)`:
```python
red_layer[mask_gray > 0] = [0, 0, 255]          # Pure Red in BGR format
overlay_img = cv2.addWeighted(img, 1.0, red_layer, 0.4, 0)
```
The **semi-transparent red highlight (`40%` opacity)** marks the **Region of Interest (ROI)** selected by the segmentation algorithm — **not** necessarily a confirmed disease.

| Detected Modality | What the Red Region Represents |
|---|---|
| **`brain_mri`** | The **brightest pixel cluster** inside the skull-stripped brain mask (e.g., contrast-enhancing tumors, edema, or bright white-matter/ventricle regions). |
| **`brain_ct`** | The cluster **farthest from the brain's median intensity** inside the skull-stripped interior (bright hyperdense bleeding/hemorrhage or dark hypodense stroke/infarct regions). |
| **`chest_ct`** | Pixels inside the extracted left/right lung fields brighter than $\mu_{\text{lung}} + 1.5\sigma_{\text{lung}}$ (dense pulmonary nodules, opacities, or vessels). |
| **`grabcut` (Manual)** | The foreground object separated from the outer 20% border margin. |
| **`natural` / skipped** | **No red overlay** — only denoising and enhancement are applied. |

> [!WARNING]
> **Important Clinical Note**: K-Means and intensity thresholding are **unsupervised classical computer-vision techniques**, not a trained medical AI model. Even on a **100% healthy normal scan**, K-Means still divides the brain into `k=3` groups and highlights the brightest interior structure (such as normal choroid plexus or CSF-related structures) in red. Use the red overlay as an **educational / visual ROI indicator**, never as a medical diagnosis.

---

## 5. What Every Text Label & Badge Means

### A. On Each Image Result Card (`CompactComparisonSlider`)

| Text / Badge | Meaning |
|---|---|
| **`PROCESSED`** (top-left on hover) | Left side of the interactive slider: enhanced + denoised image with the red ROI overlay. |
| **`ORIGINAL`** (top-right on hover) | Right side of the interactive slider: the original uploaded scan before processing. Drag the center handle left/right to compare. |
| **Filename** (bottom-left, e.g. `Img (1).jpg`) | Original file name of that scan. |
| **Purple badge** (`BRAIN_MRI`, `BRAIN_CT`, `CHEST_CT`, `NATURAL`) | Modality automatically detected by `detect_image_type()`. |
| **Blue badge** (`Skip`, `Mild Bilateral`, `Strong NLM`, `Strong Gaussian (GPU)`, etc.) | Which denoising filter was actually chosen for this image based on its noise level. |
| **Red badge** (`ROI 3.73%`) | Percentage of total image pixels covered by the red segmented ROI mask. |
| **Yellow badge** (`σ35.58`) | Estimated noise level ($\sigma$) computed via Laplacian MAD. Higher $\sigma$ = noisier image. |

### B. On the Performance Metrics Dashboard

| Card / Label | Meaning |
|---|---|
| **Total Speedup (`5.26x`)** | How many times faster the selected Parallel/GPU run finished compared to the Serial CPU baseline (`Serial Time ÷ Parallel/GPU Time`). Shows `—` if Serial Benchmark was turned off. |
| **Engine Pills** (`THREADPOOL` / `PROCESSPOOL`, `Workers: auto`, `CPU` / `GPU` / `CPU vs GPU`) | Shows exact configuration used for the run. |
| **Serial CPU Time** | Total wall-clock seconds taken by 1 CPU core running all images sequentially. |
| **Parallel CPU / GPU Pipeline Time** | Total wall-clock seconds taken by your parallel workers or NVIDIA GPU CUDA Streams. |
| **CPU vs GPU Performance Comparison** *(Compare mode)* | Side-by-side comparison of **Parallel CPU** vs **NVIDIA GPU (CUDA)** on the exact same batch, showing the overall speedup and stage-by-stage timing. |
| **Stage Cards** (`🔇 Denoising`, `✨ Enhancement`, `🎯 Segmentation`) | Sum of time spent inside each pipeline stage across all images, so you can see which stage is the bottleneck and where GPU vs CPU is faster. |
