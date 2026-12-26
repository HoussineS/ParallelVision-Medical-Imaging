# ParallelVision — CPU & GPU Medical Image Processing

A full-stack **parallel & GPU-accelerated medical image processing platform** built by **Houssine ([HoussineS](https://github.com/HoussineS))** using **FastAPI, OpenCV, NumPy, CuPy (CUDA), PyTorch (U-Net CNN), React, TypeScript, and Tailwind CSS**.

ParallelVision compares **Serial CPU**, **Parallel CPU (`ThreadPool` / `ProcessPool`)**, and **NVIDIA GPU Parallelism (CUDA Cores + CUDA Streams)** side by side on Brain MRI, Brain CT, and Chest CT scans — with automatic noise estimation, contrast enhancement, skull stripping, **pretrained U-Net CNN brain tumor segmentation**, and Region-of-Interest (ROI) detection.

> **Live Web App (Runs on YOUR CPU & GPU):** **https://houssines.github.io/ParallelVision-Medical-Imaging/**  
> No server GPU needed — when opened in Chrome/Edge, **Web Workers** parallelize across your own CPU cores and **WebGPU + ONNX Runtime Web** run compute shaders and the pretrained U-Net CNN directly on your own GPU (with automatic CPU/WASM fallback, plus optional Local Python CUDA mode when running locally).

> **Full Technical Explanation:** See [PROJECT_DOCUMENTATION.md](./PROJECT_DOCUMENTATION.md) for deep explanations of every algorithm, CPU/GPU parallelism mechanics, and what every badge and color overlay means.

---

## Key Features

- **CPU & GPU Parallel Execution Engines**
  - **Serial CPU**: Single-core baseline for accurate speedup measurement.
  - **Parallel CPU**: Choose between `ThreadPoolExecutor` (shared RAM, OpenCV releases GIL) or `ProcessPoolExecutor` (true multi-process parallelism), with selectable worker counts (`1`, `2`, `4`, `8`, `Auto`).
  - **Parallel GPU (NVIDIA CUDA + CuPy)**: Runs MAD noise estimation, Gaussian denoising, unsharp masking, and custom vectorized **GPU K-Means (`_gpu_kmeans_1d`)** across thousands of CUDA cores, overlapping batches with non-blocking **CUDA Streams**.
  - **Compare CPU vs GPU Mode**: Runs the exact same batch on **both** Parallel CPU and Parallel GPU and displays side-by-side timing and stage-by-stage speedup.
  - *Automatic CPU Fallback*: Works out-of-the-box on any CPU-only laptop or server if no NVIDIA GPU / CUDA is present.

- **Modality-Aware Medical CV Pipeline**
  - **Auto Modality Detection**: Classifies each image as `brain_mri`, `brain_ct`, `chest_ct`, or `natural`.
  - **MAD Noise Estimation & Adaptive Denoising**: Estimates Gaussian noise ($\sigma$) using a Laplacian + Median Absolute Deviation estimator and selects `Skip`, `Mild Bilateral`, `Strong NLM` (CPU), or `Strong Gaussian` (GPU).
  - **Enhancement**: LAB-space **CLAHE** + **Unsharp Masking** (or manual `Gamma`, `Histogram Equalization`).
  - **Skull Stripping & Segmentation**: Otsu thresholding + morphological erosion removes the skull ring before **K-Means ($k=3$)** clustering so skull bone isn't mistaken for an abnormality. Dedicated lung-field extraction handles `chest_ct`.
  - **Pretrained U-Net CNN Segmentation**: For `brain_mri`, uses [`mateuszbuda/brain-segmentation-pytorch`](https://github.com/mateuszbuda/brain-segmentation-pytorch) (trained on the TCIA LGG Brain MRI dataset) via PyTorch Hub (~30 MB, downloaded once and cached at `~/.cache/torch/hub/`). Outputs a **red fill + cyan contour** overlay with an `AI XX%` confidence badge, falling back to K-Means automatically when needed.

- **Real-Time Dashboard & Results**
  - Live progress bar backed by `/status/{session_id}` polling.
  - Optional Serial Benchmark toggle (disable it to run 2× faster when benchmarking isn't needed).
  - Per-image metric badges (`Modality`, `Filter Applied`, `ROI %`, `Noise σ`) and interactive before/after comparison sliders.
  - One-click **Download Results (ZIP)**.

---

## Screenshots

### 1. Landing Page & Live Backend Status
![Landing page and backend connection](./screenshots/hone_app.png)

### 2. Processing Dashboard (CUDA GPU & U-Net CNN Ready)
![Dashboard with CUDA GPU and U-Net CNN status](./screenshots/ui_of_the_app.png)

### 3. Batch Upload & Real-Time Pipeline Progress
| Batch Upload Queue (16 Brain CT & MRI Scans) | Live Progress Tracking |
| :---: | :---: |
| ![Batch upload queue](./screenshots/upload_images.png) | ![Processing progress](./screenshots/processing.png) |

### 4. CPU vs GPU Performance Benchmarks
![CPU vs GPU side-by-side comparison](./screenshots/result_of_gpu_cpu_seq_par2.png)

![Total speedup and per-stage breakdown](./screenshots/result_of_gpu_cpu_seq_par1.png)

### 5. Interactive Before / After Visualization & Metric Badges
![Before and after MRI/CT segmentation sliders](./screenshots/result_of_mri_improve.png)

---

## Quick Start (Easy Local Setup)

### Prerequisites
- **Python 3.10+**
- **Node.js 18+ & npm**
- *(Optional for GPU mode)* **NVIDIA GPU** with up-to-date NVIDIA drivers (CUDA 12 runtime packages install via `pip`)

---

### 1. Clone the Repository

```bash
git clone https://github.com/HoussineS/ParallelVision-Medical-Imaging.git
cd ParallelVision-Medical-Imaging
```

---

### 2. Backend Setup (FastAPI)

```bash
cd Backend

# Create and activate a virtual environment
python -m venv venv

# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (CMD):
# venv\Scripts\activate.bat
# macOS / Linux:
# source venv/bin/activate

# Install core CPU dependencies
pip install -r requirements.txt

# (OPTIONAL) If you have an NVIDIA GPU and want CUDA GPU mode:
pip install -r requirements-gpu.txt

# Start the backend server
uvicorn main:app --host 127.0.0.1 --port 8000
```

Verify the backend is online by opening: **http://127.0.0.1:8000/api/health**  
You should see `{"status": "online", "gpu_available": true/false, "cnn_available": true}`.

> **Pretrained U-Net CNN Model Source (GitHub):**  
> The Brain MRI segmentation model is downloaded **automatically once** on first startup via `torch.hub.load("mateuszbuda/brain-segmentation-pytorch", "unet", pretrained=True)` and cached locally at `~/.cache/torch/hub/` (~30 MB).  
> - **GitHub Repo:** https://github.com/mateuszbuda/brain-segmentation-pytorch  
> - **Direct Pretrained Weights (`.pt`):** https://github.com/mateuszbuda/brain-segmentation-pytorch/releases/download/v1.0/unet-e012d006.pt

---

### 3. Frontend Setup (React + Vite)

Open a **second terminal**:

```bash
cd Frontend

# Install npm packages
npm install

# Create your local .env file from the example
# Windows PowerShell:
Copy-Item .env.example .env
# macOS / Linux:
# cp .env.example .env

# Start the frontend dev server
npm run dev
```

Open your browser at **http://localhost:8080**!

---

## How to Use the App

1. **Choose a Processing Mode**:
   - **Auto Pilot**: Automatically measures noise, enhances contrast, strips the skull, and segments ROIs (using U-Net CNN for Brain MRI).
   - **Manual Override**: Manually choose Denoising (`None`, `Auto`, `Median`, `Gaussian`, `Bilateral`, `NLM`), Enhancement (`CLAHE`, `Gamma`, `Unsharp`, `Hist Eq`), Segmentation (`AI U-Net`, `Auto`, `GrabCut`, `None`), **CPU Executor** (`ThreadPool` / `ProcessPool`), **Parallel Workers / CUDA Streams** (`1`, `2`, `4`, `8`, `Auto`), and **Serial Benchmark** on/off.
2. **Choose Compute Engine**:
   - **CPU Parallel** — Runs on your CPU cores.
   - **GPU Parallel (CUDA)** — Runs on your NVIDIA GPU with CUDA Streams *(enabled automatically when CUDA is detected)*.
   - **Compare CPU vs GPU** — Runs **both** on the same batch and shows the exact time & speedup difference.
3. **Upload Scans**: Drag & drop `.png`, `.jpg`, or `.jpeg` scans (sample scans are included in `Test Images/`), then click **START PROCESSING**.
4. **Inspect Results**:
   - Drag the comparison slider left/right (`PROCESSED` vs `ORIGINAL`).
   - Read the badges on each card (`brain_mri` / `brain_ct` / `chest_ct`, filter used, `ROI %`, noise `σ`, `AI XX%` CNN confidence).
   - Download all processed images together as a `.zip` file.

---

## Sample Benchmark (10 MRI/CT Scans on RTX 3050 Laptop GPU)

| Execution Mode | Time | Speedup vs Serial CPU |
|---|---|---|
| **Serial CPU** (1 core) | `1.72s` | `1.00x` |
| **Parallel CPU** (`ThreadPool`, 4 workers) | `0.83s` | `2.08x` |
| **Serial GPU** (1 CUDA Stream) | `0.62s` | `2.77x` |
| **Parallel GPU** (4 CUDA Streams + GPU K-Means) | **`0.33s`** | **`5.26x`** (**`2.54x`** vs Parallel CPU) |

---

## Project Structure

```text
ParallelVision-Medical-Imaging/
├── Backend/
│   ├── main.py               # FastAPI routes, file sanitization, startup GPU & CNN warmup
│   ├── processor.py          # Serial, ThreadPool, ProcessPool, and CUDA Stream GPU executors
│   ├── image_pipeline.py     # CPU OpenCV pipeline (MAD, CLAHE, skull stripping, K-Means, chest CT)
│   ├── gpu_pipeline.py       # CuPy CUDA pipeline (GPU convolution, Gaussian, unsharp, GPU K-Means)
│   ├── cnn_segmentation.py   # Pretrained U-Net CNN brain MRI segmentation (PyTorch Hub)
│   ├── job_store.py          # In-memory job status, progress, and results store
│   ├── requirements.txt      # Core CPU Python dependencies (incl. torch & torchvision)
│   └── requirements-gpu.txt  # Optional NVIDIA CUDA 12 GPU dependencies (CuPy)
├── Frontend/
│   ├── src/
│   │   ├── components/       # AdvancedControls, ImageUploader, ApiStatus, Header, UI primitives
│   │   ├── lib/api.ts        # Typed API client & real-time status polling
│   │   └── pages/Dashboard.tsx
│   ├── .env.example          # Sample frontend environment config
│   ├── package.json
│   └── vite.config.ts
├── screenshots/              # Application & benchmark screenshots
├── Test Images/              # Sample brain MRI/CT images for testing
├── PROJECT_DOCUMENTATION.md  # Detailed architecture, algorithms, GPU parallelism & badge guide
├── requirements.txt          # Root dependencies for Docker / HF Spaces deployment
├── Dockerfile                # Container configuration
└── README.md
```

---

## Disclaimer & Acknowledgments

- **Educational / Research Use Only**: Classical K-Means, thresholding, and the pretrained U-Net CNN highlight pixel-intensity Regions of Interest (ROIs) and are **not** a clinical medical diagnosis tool.
- Built upon the open-source foundation of [Hassaan-Asghar/Parallel-Image-Processing-Project](https://github.com/Hassaan-Asghar/Parallel-Image-Processing-Project), expanded by **Houssine ([HoussineS](https://github.com/HoussineS))** with skull stripping, modality detection, `ProcessPoolExecutor`, real progress tracking, per-image metrics, **NVIDIA CUDA / CuPy GPU Stream parallelism**, and **pretrained U-Net CNN segmentation** (`mateuszbuda/brain-segmentation-pytorch`).

## License

MIT License
