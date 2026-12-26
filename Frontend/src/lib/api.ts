import axios from 'axios';
import { getBrowserCapabilities } from './browserEngine/capabilities';
import { runBrowserBatch } from './browserEngine/browserRunner';

export const API_BASE_URL =
  import.meta.env.VITE_API_URL ||
  (typeof window !== 'undefined' &&
  (window.location.hostname === 'localhost' || window.location.hostname === '127.0.0.1')
    ? 'http://127.0.0.1:8000'
    : '');

export interface ImageMetrics {
  modality_detected?: string;
  compute_device?: string;
  noise_sigma?: number | null;
  filter_applied?: string;
  denoise_time?: number;
  enhance_time?: number;
  segment_time?: number;
  segmentation_status?: string;
  roi_area_pct?: number;
  roi_bbox?: { x: number; y: number; w: number; h: number } | null;
  /** Pretrained U-Net confidence score (0–1). Present only when segment_method === 'unet'. */
  cnn_confidence?: number;
  /** Which algorithm produced the segmentation mask: 'unet' | 'kmeans' | 'grabcut' | 'kmeans_fallback'. */
  segment_method?: string;
}

export interface ProcessingResult {
  original: string;
  processed: string;
  filename: string;
  metrics: ImageMetrics;
}

export interface DisplayResult {
  enhanced: string;
  segmented: string;
  filename: string;
  metrics: ImageMetrics;
}

export interface StageTimings {
  denoise: number;
  enhance: number;
  segment: number;
}

export interface CpuVsGpuMetrics {
  cpu_time_sec: number;
  gpu_time_sec: number;
  gpu_speedup_over_cpu: number;
  cpu_stage_timings: StageTimings;
  gpu_stage_timings: StageTimings;
  cpu_per_image_times: number[];
  gpu_per_image_times: number[];
}

export interface BatchMetrics {
  serial_time_sec: number | null;
  parallel_time_sec: number;
  speedup: number | null;
  executor_type: string;
  compute_device: string;
  gpu_available: boolean;
  gpu_name?: string | null;
  max_workers: number | string;
  total_images: number;
  stage_timings: {
    parallel: StageTimings;
    serial: StageTimings | null;
  };
  per_image_times: {
    parallel: number[];
    serial: number[] | null;
  };
  cpu_vs_gpu?: CpuVsGpuMetrics | null;
}

export interface BatchResponse {
  session_id: string;
  metrics: BatchMetrics;
  results: ProcessingResult[];
}

export interface StatusResponse {
  session_id: string;
  status: string;
  completed: number;
  total: number;
  stage: string;
}

export interface ProcessOptions {
  mode: 'auto' | 'advanced';
  noise_mode: 'none' | 'median' | 'gaussian' | 'bilateral' | 'nlm' | 'auto';
  enhance_mode: 'none' | 'clahe' | 'gamma' | 'unsharp' | 'hist' | 'auto';
  segment_mode: 'none' | 'auto' | 'grabcut' | 'unet';
  benchmark: boolean;
  executor_type: 'thread' | 'process';
  max_workers: string;
  compute_device: 'cpu' | 'gpu' | 'compare';
  /** 'browser' runs directly on visitor's CPU (Web Workers) & GPU (WebGPU). 'backend' uses FastAPI/CUDA. */
  execution_engine?: 'browser' | 'backend';
}

export interface SystemCapabilities {
  online: boolean;
  backend_online: boolean;
  active_engine: 'browser' | 'backend';
  cpu_cores: number;
  gpu_available: boolean;
  gpu_name: string | null;
  cnn_available: boolean;
  browser_gpu_available: boolean;
  browser_gpu_name: string | null;
  browser_cnn_available: boolean;
  backend_gpu_available: boolean;
  backend_gpu_name: string | null;
  backend_cnn_available: boolean;
}

export const healthCheck = async (): Promise<boolean> => {
  if (!API_BASE_URL) return false;
  try {
    const res = await axios.get(`${API_BASE_URL}/api/health`, { timeout: 1200 });
    return res.data.status === 'online';
  } catch {
    return false;
  }
};

export const getSystemCapabilities = async (): Promise<SystemCapabilities> => {
  const browserCaps = await getBrowserCapabilities();

  let backendOnline = false;
  let backendGpuAvailable = false;
  let backendGpuName: string | null = null;
  let backendCnnAvailable = false;

  if (API_BASE_URL) {
    try {
      const res = await axios.get(`${API_BASE_URL}/api/health`, { timeout: 1200 });
      backendOnline = res.data.status === 'online';
      backendGpuAvailable = Boolean(res.data.gpu_available);
      backendGpuName = res.data.gpu_name || null;
      backendCnnAvailable = Boolean(res.data.cnn_available);
    } catch {
      backendOnline = false;
    }
  }

  const activeEngine: 'browser' | 'backend' = backendOnline ? 'backend' : 'browser';

  return {
    online: true, // Browser engine is always ready
    backend_online: backendOnline,
    active_engine: activeEngine,
    cpu_cores: browserCaps.cpuCores,
    gpu_available: backendOnline ? backendGpuAvailable : browserCaps.webgpuAvailable,
    gpu_name: backendOnline ? backendGpuName : browserCaps.gpuName,
    cnn_available: backendOnline ? backendCnnAvailable : browserCaps.cnnAvailable,
    browser_gpu_available: browserCaps.webgpuAvailable,
    browser_gpu_name: browserCaps.gpuName,
    browser_cnn_available: browserCaps.cnnAvailable,
    backend_gpu_available: backendGpuAvailable,
    backend_gpu_name: backendGpuName,
    backend_cnn_available: backendCnnAvailable,
  };
};

export const processImages = async (
  files: File[],
  options: ProcessOptions,
  onProgress?: (completed: number, total: number, stage: string) => void
): Promise<BatchResponse> => {
  const wantBackend = options.execution_engine === 'backend';
  const canUseBackend = wantBackend && (await healthCheck());

  if (!canUseBackend) {
    return runBrowserBatch(files, options, onProgress);
  }

  const formData = new FormData();

  files.forEach((file) => {
    formData.append('files', file);
  });

  formData.append('mode', options.mode);
  formData.append('noise_mode', options.noise_mode);
  formData.append('enhance_mode', options.enhance_mode);
  formData.append('segment_mode', options.segment_mode);
  formData.append('benchmark', options.benchmark ? 'true' : 'false');
  formData.append('executor_type', options.executor_type);
  formData.append('max_workers', options.max_workers);
  formData.append('compute_device', options.compute_device);

  const uploadRes = await axios.post(`${API_BASE_URL}/upload`, formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });

  const { session_id } = uploadRes.data;

  return new Promise((resolve, reject) => {
    const interval = setInterval(async () => {
      try {
        const statusRes = await axios.get<StatusResponse>(`${API_BASE_URL}/status/${session_id}`);
        const { status, completed, total, stage } = statusRes.data;

        if (onProgress) {
          onProgress(completed, total, stage);
        }

        if (status === 'done') {
          clearInterval(interval);
          const resultsRes = await axios.get(`${API_BASE_URL}/results/${session_id}`);

          const fixedResults: BatchResponse = {
            ...resultsRes.data,
            results: resultsRes.data.results.map((r: ProcessingResult) => ({
              ...r,
              original: `${API_BASE_URL}${r.original}`,
              processed: `${API_BASE_URL}${r.processed}`,
            }))
          };

          resolve(fixedResults);
        } else if (status === 'error') {
          clearInterval(interval);
          reject(new Error('Processing failed on server.'));
        }
      } catch (err) {
        clearInterval(interval);
        reject(err);
      }
    }, 800);
  });
};
