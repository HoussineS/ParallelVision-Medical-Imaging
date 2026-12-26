/**
 * Dedicated Web Worker executing the CPU medical image processing pipeline
 * across true OS threads on the visitor's own CPU cores.
 */
import {
  applyCLAHE,
  applyGamma,
  applyMaskOverlay,
  autoDenoise,
  autoEnhance,
  bilateralFilter,
  computeRoiPct,
  detectImageType,
  gaussianFilter,
  grabcutForeground,
  histogramEqualization,
  medianFilter,
  nlmFilter,
  segmentChestCT,
  segmentMRIRobust,
  unsharpMask,
} from './cvAlgorithms';
import { PipelinePerImageMetrics } from './types';

export interface WorkerRequest {
  id: number;
  name: string;
  originalUrl: string;
  width: number;
  height: number;
  rgbaBuffer: ArrayBuffer;
  mode: 'auto' | 'advanced';
  noiseMode: string;
  enhanceMode: string;
  segmentMode: string;
  lower: number;
  upper: number;
  /** If true, defer U-Net MRI segmentation to main-thread ONNX session */
  deferUnetToMain: boolean;
}

export interface WorkerResponse {
  id: number;
  name: string;
  originalUrl: string;
  width: number;
  height: number;
  rgbaBuffer: ArrayBuffer;
  metrics: PipelinePerImageMetrics;
  needsUnet?: boolean;
  totalSec: number;
}

self.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const req = e.data;
  const totalStart = performance.now();
  const rgba = new Uint8ClampedArray(req.rgbaBuffer);
  const { width, height } = req;

  const modality = detectImageType(rgba, width, height);
  const metrics: PipelinePerImageMetrics = {
    modality_detected: modality,
    compute_device: 'Browser CPU',
  };

  // Stage 1: Denoise
  const t0 = performance.now();
  let denoised: Uint8ClampedArray;
  const effectiveNoise = req.mode === 'auto' ? 'auto' : req.noiseMode;

  if (effectiveNoise === 'auto') {
    const res = autoDenoise(rgba, width, height, req.lower, req.upper);
    denoised = res.denoised;
    metrics.filter_applied = res.action;
    metrics.noise_sigma = Math.round(res.sigma * 100) / 100;
  } else if (effectiveNoise === 'median') {
    denoised = medianFilter(rgba, width, height, 5);
    metrics.filter_applied = 'median';
  } else if (effectiveNoise === 'gaussian') {
    denoised = gaussianFilter(rgba, width, height, 5, 1.0);
    metrics.filter_applied = 'gaussian';
  } else if (effectiveNoise === 'bilateral') {
    denoised = bilateralFilter(rgba, width, height, 7, 50, 50);
    metrics.filter_applied = 'bilateral';
  } else if (effectiveNoise === 'nlm') {
    denoised = nlmFilter(rgba, width, height, 10);
    metrics.filter_applied = 'nlm';
  } else {
    denoised = rgba;
    metrics.filter_applied = 'none';
  }
  const t1 = performance.now();
  metrics.denoise_time = Math.round(((t1 - t0) / 1000) * 10000) / 10000;

  // Stage 2: Enhance
  const effectiveEnhance = req.mode === 'auto' ? 'auto' : req.enhanceMode;
  let enhanced: Uint8ClampedArray;
  if (effectiveEnhance === 'auto') {
    enhanced = autoEnhance(denoised, width, height);
  } else if (effectiveEnhance === 'clahe') {
    enhanced = applyCLAHE(denoised, width, height, 3.0, 8, 8);
  } else if (effectiveEnhance === 'gamma') {
    enhanced = applyGamma(denoised, 1.2);
  } else if (effectiveEnhance === 'unsharp') {
    enhanced = unsharpMask(denoised, width, height, 1.5);
  } else if (effectiveEnhance === 'hist') {
    enhanced = histogramEqualization(denoised, width, height);
  } else {
    enhanced = denoised;
  }
  const t2 = performance.now();
  metrics.enhance_time = Math.round(((t2 - t1) / 1000) * 10000) / 10000;

  // Stage 3: Segment
  const effectiveSeg = req.mode === 'auto' ? 'auto' : req.segmentMode;
  let finalRgba = enhanced;
  let needsUnet = false;

  if (effectiveSeg === 'none') {
    metrics.segment_time = 0;
    metrics.segmentation_status = 'skipped';
  } else if (effectiveSeg === 'grabcut') {
    const mask = grabcutForeground(enhanced, width, height);
    const t3 = performance.now();
    metrics.segment_time = Math.round(((t3 - t2) / 1000) * 10000) / 10000;
    metrics.segmentation_status = 'grabcut';
    metrics.roi_area_pct = computeRoiPct(mask);
    finalRgba = applyMaskOverlay(enhanced, mask, width, height, false);
  } else if (
    req.deferUnetToMain &&
    (effectiveSeg === 'unet' || (effectiveSeg === 'auto' && modality === 'brain_mri'))
  ) {
    // Return enhanced image so main thread can run ONNX U-Net (with K-Means fallback if needed)
    needsUnet = true;
    metrics.segment_time = 0;
  } else if (modality === 'natural' && effectiveSeg === 'auto') {
    metrics.segment_time = 0;
    metrics.segmentation_status = 'skip';
  } else {
    const seg =
      modality === 'chest_ct'
        ? segmentChestCT(enhanced, width, height)
        : segmentMRIRobust(enhanced, width, height, modality);
    const t3 = performance.now();
    metrics.segment_time = Math.round(((t3 - t2) / 1000) * 10000) / 10000;
    const pct = computeRoiPct(seg.mask);
    if (pct > 0) {
      metrics.segmentation_status = 'segmented';
      metrics.segment_method = 'kmeans';
      metrics.roi_area_pct = pct;
      metrics.roi_bbox = seg.roiBbox;
      finalRgba = applyMaskOverlay(enhanced, seg.mask, width, height, false);
    } else {
      metrics.segmentation_status = 'skip';
    }
  }

  const totalSec = (performance.now() - totalStart) / 1000;
  const outBuf = finalRgba.buffer.slice(
    finalRgba.byteOffset,
    finalRgba.byteOffset + finalRgba.byteLength
  );

  const response: WorkerResponse = {
    id: req.id,
    name: req.name,
    originalUrl: req.originalUrl,
    width,
    height,
    rgbaBuffer: outBuf,
    metrics,
    needsUnet,
    totalSec,
  };
  (self as unknown as { postMessage(m: unknown, t: Transferable[]): void }).postMessage(
    response,
    [outBuf]
  );
};
