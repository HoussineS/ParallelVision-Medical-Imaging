export interface RoiBbox {
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface DecodedImage {
  name: string;
  width: number;
  height: number;
  /** Original PNG/JPG blob URL for comparison slider */
  originalUrl: string;
  /** Raw RGBA pixel bytes (width * height * 4) */
  rgba: Uint8ClampedArray;
}

export interface BrowserCapabilities {
  cpuCores: number;
  webgpuAvailable: boolean;
  gpuName: string | null;
  cnnAvailable: boolean;
  cnnProvider: 'webgpu' | 'wasm' | 'unavailable';
}

export interface PipelinePerImageMetrics {
  modality_detected?: string;
  compute_device?: string;
  noise_sigma?: number | null;
  filter_applied?: string;
  denoise_time?: number;
  enhance_time?: number;
  segment_time?: number;
  segmentation_status?: string;
  roi_area_pct?: number;
  roi_bbox?: RoiBbox | null;
  cnn_confidence?: number;
  segment_method?: string;
}

export interface ProcessedImagePayload {
  name: string;
  originalUrl: string;
  width: number;
  height: number;
  rgba: Uint8ClampedArray;
  metrics: PipelinePerImageMetrics;
  totalSec: number;
}
