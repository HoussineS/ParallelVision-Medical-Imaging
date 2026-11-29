import axios from 'axios';

export const API_BASE_URL = import.meta.env.VITE_API_URL;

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
}

export const healthCheck = async (): Promise<boolean> => {
  try {
    const res = await axios.get(`${API_BASE_URL}/api/health`);
    return res.data.status === 'online';
  } catch (error) {
    return false;
  }
};

export const getSystemCapabilities = async (): Promise<{
  online: boolean;
  gpu_available: boolean;
  gpu_name: string | null;
  cnn_available: boolean;
}> => {
  try {
    const res = await axios.get(`${API_BASE_URL}/api/health`);
    return {
      online: res.data.status === 'online',
      gpu_available: Boolean(res.data.gpu_available),
      gpu_name: res.data.gpu_name || null,
      cnn_available: Boolean(res.data.cnn_available),
    };
  } catch (error) {
    return { online: false, gpu_available: false, gpu_name: null, cnn_available: false };
  }
};

export const processImages = async (
  files: File[],
  options: ProcessOptions,
  onProgress?: (completed: number, total: number, stage: string) => void
): Promise<BatchResponse> => {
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
