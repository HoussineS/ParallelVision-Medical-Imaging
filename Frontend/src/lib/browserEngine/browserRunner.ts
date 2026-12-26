/**
 * Client-Side Browser Compute Orchestrator.
 * Executes the full ParallelVision pipeline directly on the visitor's own:
 *   - Multi-core CPU (via Web Workers pool)
 *   - Hardware GPU (via WebGPU WGSL Compute Shaders + ONNX Runtime WebGPU)
 */
import type { BatchResponse, ProcessOptions, ProcessingResult, StageTimings } from '../api';
import {
  applyMaskOverlay,
  calculateGlobalNoiseThresholds,
  computeRoiPct,
  estimateNoiseMAD,
  segmentChestCT,
  segmentMRIRobust,
} from './cvAlgorithms';
import { getBrowserCapabilities } from './capabilities';
import { runBrowserUnet } from './onnxUnet';
import { processSingleImageWebGPU } from './webgpuPipeline';
import type { WorkerRequest, WorkerResponse } from './cpuWorker';
import type { DecodedImage, PipelinePerImageMetrics } from './types';

async function decodeFileToRGBA(file: File): Promise<DecodedImage> {
  const originalUrl = URL.createObjectURL(file);
  const bitmap = await createImageBitmap(file);
  const width = bitmap.width;
  const height = bitmap.height;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('Canvas 2D context unavailable');
  ctx.drawImage(bitmap, 0, 0);
  bitmap.close();

  const imgData = ctx.getImageData(0, 0, width, height);
  return {
    name: file.name,
    width,
    height,
    originalUrl,
    rgba: new Uint8ClampedArray(imgData.data),
  };
}

async function encodeRGBAToObjectURL(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): Promise<string> {
  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas 2D context unavailable');
  const imgData = new ImageData(new Uint8ClampedArray(rgba), width, height);
  ctx.putImageData(imgData, 0, 0);

  return new Promise<string>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (!blob) {
        reject(new Error('Failed to encode PNG output'));
        return;
      }
      resolve(URL.createObjectURL(blob));
    }, 'image/png');
  });
}

function runWorkerTask(worker: Worker, req: WorkerRequest): Promise<WorkerResponse> {
  return new Promise((resolve, reject) => {
    const onMsg = (e: MessageEvent<WorkerResponse>) => {
      worker.removeEventListener('message', onMsg);
      worker.removeEventListener('error', onErr);
      resolve(e.data);
    };
    const onErr = (err: ErrorEvent) => {
      worker.removeEventListener('message', onMsg);
      worker.removeEventListener('error', onErr);
      reject(err.error || new Error(err.message));
    };
    worker.addEventListener('message', onMsg);
    worker.addEventListener('error', onErr);
    worker.postMessage(req, [req.rgbaBuffer]);
  });
}

interface BatchRunOutput {
  items: Array<{
    name: string;
    originalUrl: string;
    width: number;
    height: number;
    rgba: Uint8ClampedArray;
    metrics: PipelinePerImageMetrics;
  }>;
  totalSec: number;
  stageTimings: StageTimings;
  perImageTimes: number[];
}

async function finishDeferredUnet(
  res: WorkerResponse,
  options: ProcessOptions,
  preferGpu: boolean
): Promise<{
  rgba: Uint8ClampedArray;
  metrics: PipelinePerImageMetrics;
  extraSec: number;
}> {
  let rgba = new Uint8ClampedArray(res.rgbaBuffer);
  const metrics = { ...res.metrics };
  if (!res.needsUnet) {
    return { rgba, metrics, extraSec: 0 };
  }

  const t0 = performance.now();
  const modality = metrics.modality_detected || 'brain_mri';
  const unetRes = await runBrowserUnet(rgba, res.width, res.height, preferGpu);

  if (unetRes && unetRes.maxProb >= 0.5 && unetRes.roiBbox) {
    const segSec = (performance.now() - t0) / 1000;
    metrics.segment_time = Math.round(segSec * 10000) / 10000;
    metrics.segmentation_status = 'unet';
    metrics.segment_method = 'unet';
    metrics.cnn_confidence = Math.round(unetRes.maxProb * 10000) / 10000;
    metrics.roi_area_pct = computeRoiPct(unetRes.mask);
    metrics.roi_bbox = unetRes.roiBbox;
    rgba = applyMaskOverlay(rgba, unetRes.mask, res.width, res.height, true);
    return { rgba, metrics, extraSec: segSec };
  }

  if (options.mode === 'advanced' && options.segment_mode === 'unet') {
    const segSec = (performance.now() - t0) / 1000;
    metrics.segment_time = Math.round(segSec * 10000) / 10000;
    metrics.segmentation_status = unetRes ? 'unet_no_roi' : 'kmeans_fallback';
    metrics.segment_method = unetRes ? 'unet' : 'kmeans';
    if (unetRes) {
      metrics.cnn_confidence = Math.round(unetRes.maxProb * 10000) / 10000;
      return { rgba, metrics, extraSec: segSec };
    }
  }

  // Fallback to K-Means when U-Net finds no lesion or isn't loaded
  const seg =
    modality === 'chest_ct'
      ? segmentChestCT(rgba, res.width, res.height)
      : segmentMRIRobust(rgba, res.width, res.height, modality);
  const segSec = (performance.now() - t0) / 1000;
  metrics.segment_time = Math.round(segSec * 10000) / 10000;
  const pct = computeRoiPct(seg.mask);
  if (pct > 0) {
    metrics.segmentation_status = 'segmented';
    metrics.segment_method = 'kmeans';
    metrics.roi_area_pct = pct;
    metrics.roi_bbox = seg.roiBbox;
    rgba = applyMaskOverlay(rgba, seg.mask, res.width, res.height, false);
  } else {
    metrics.segmentation_status = 'skip';
  }
  return { rgba, metrics, extraSec: segSec };
}

async function runCPUWorkerBatch(
  images: DecodedImage[],
  options: ProcessOptions,
  lower: number,
  upper: number,
  workerCount: number,
  cnnAvailable: boolean,
  onProgress?: (completed: number) => void
): Promise<BatchRunOutput> {
  const effectiveWorkers = Math.max(1, Math.min(workerCount, images.length));
  const workers = Array.from(
    { length: effectiveWorkers },
    () => new Worker(new URL('./cpuWorker.ts', import.meta.url), { type: 'module' })
  );

  const deferUnetToMain =
    cnnAvailable &&
    ((options.mode === 'auto') ||
      (options.mode === 'advanced' &&
        (options.segment_mode === 'auto' || options.segment_mode === 'unet')));

  const start = performance.now();
  let nextIdx = 0;
  let completed = 0;
  const outputs = new Array<WorkerResponse>(images.length);

  try {
    await Promise.all(
      workers.map(async (worker) => {
        while (true) {
          const idx = nextIdx++;
          if (idx >= images.length) break;
          const img = images[idx];
          const copyBuf = img.rgba.buffer.slice(
            img.rgba.byteOffset,
            img.rgba.byteOffset + img.rgba.byteLength
          );
          const res = await runWorkerTask(worker, {
            id: idx,
            name: img.name,
            originalUrl: img.originalUrl,
            width: img.width,
            height: img.height,
            rgbaBuffer: copyBuf,
            mode: options.mode,
            noiseMode: options.noise_mode,
            enhanceMode: options.enhance_mode,
            segmentMode: options.segment_mode,
            lower,
            upper,
            deferUnetToMain,
          });
          outputs[idx] = res;
          completed++;
          onProgress?.(completed);
        }
      })
    );
  } finally {
    workers.forEach((w) => w.terminate());
  }

  // Run ONNX U-Net on main thread for any Brain MRI scans that deferred it
  const items: BatchRunOutput['items'] = [];
  const stageTimings: StageTimings = { denoise: 0, enhance: 0, segment: 0 };
  const perImageTimes: number[] = [];

  for (const res of outputs) {
    const finished = await finishDeferredUnet(res, options, false);
    items.push({
      name: res.name,
      originalUrl: res.originalUrl,
      width: res.width,
      height: res.height,
      rgba: finished.rgba,
      metrics: finished.metrics,
    });
    stageTimings.denoise += finished.metrics.denoise_time || 0;
    stageTimings.enhance += finished.metrics.enhance_time || 0;
    stageTimings.segment += finished.metrics.segment_time || 0;
    perImageTimes.push(Math.round((res.totalSec + finished.extraSec) * 10000) / 10000);
  }

  const totalSec = (performance.now() - start) / 1000;
  return { items, totalSec, stageTimings, perImageTimes };
}

async function runWebGPUBatch(
  images: DecodedImage[],
  options: ProcessOptions,
  lower: number,
  upper: number,
  cnnAvailable: boolean,
  onProgress?: (completed: number) => void
): Promise<BatchRunOutput> {
  const start = performance.now();
  const stageTimings: StageTimings = { denoise: 0, enhance: 0, segment: 0 };
  const perImageTimes: number[] = [];
  const items: BatchRunOutput['items'] = [];

  const runUnetFn = cnnAvailable
    ? (img: Uint8ClampedArray, w: number, h: number) => runBrowserUnet(img, w, h, true)
    : undefined;

  let completed = 0;
  const results = await Promise.all(
    images.map(async (img) => {
      const tImg = performance.now();
      const res = await processSingleImageWebGPU(img.rgba, img.width, img.height, {
        mode: options.mode,
        noiseMode: options.noise_mode,
        enhanceMode: options.enhance_mode,
        segmentMode: options.segment_mode,
        lower,
        upper,
        runUnetFn,
      });
      const imgSec = (performance.now() - tImg) / 1000;
      completed++;
      onProgress?.(completed);
      return {
        item: {
          name: img.name,
          originalUrl: img.originalUrl,
          width: img.width,
          height: img.height,
          rgba: res.rgba,
          metrics: res.metrics,
        },
        imgSec,
      };
    })
  );

  for (const r of results) {
    items.push(r.item);
    stageTimings.denoise += r.item.metrics.denoise_time || 0;
    stageTimings.enhance += r.item.metrics.enhance_time || 0;
    stageTimings.segment += r.item.metrics.segment_time || 0;
    perImageTimes.push(Math.round(r.imgSec * 10000) / 10000);
  }

  const totalSec = (performance.now() - start) / 1000;
  return { items, totalSec, stageTimings, perImageTimes };
}

export async function runBrowserBatch(
  files: File[],
  options: ProcessOptions,
  onProgress?: (completed: number, total: number, stage: string) => void
): Promise<BatchResponse> {
  const total = files.length;
  const sessionId = `web_${Math.random().toString(16).slice(2, 10)}`;
  const caps = await getBrowserCapabilities();

  onProgress?.(0, total, 'loading');
  const decoded = await Promise.all(files.map(decodeFileToRGBA));

  const sigmas = decoded.map((d) => estimateNoiseMAD(d.rgba, d.width, d.height));
  const { lower, upper } = calculateGlobalNoiseThresholds(sigmas);

  const workerCount =
    options.max_workers === 'auto'
      ? caps.cpuCores
      : Math.max(1, parseInt(options.max_workers, 10) || caps.cpuCores);

  let effectiveDevice = options.compute_device;
  if ((effectiveDevice === 'gpu' || effectiveDevice === 'compare') && !caps.webgpuAvailable) {
    effectiveDevice = 'cpu';
  }

  // Optional Serial CPU Benchmark (1 Web Worker)
  let serialOut: BatchRunOutput | null = null;
  if (options.benchmark) {
    onProgress?.(0, total, 'serial_benchmark');
    serialOut = await runCPUWorkerBatch(
      decoded,
      options,
      lower,
      upper,
      1,
      caps.cnnAvailable,
      (done) => onProgress?.(done, total, 'serial_benchmark')
    );
  }

  let primaryOut: BatchRunOutput;
  let cpuVsGpu: BatchResponse['metrics']['cpu_vs_gpu'] = null;

  if (effectiveDevice === 'compare') {
    onProgress?.(0, total, 'cpu_processing');
    const cpuOut = await runCPUWorkerBatch(
      decoded,
      options,
      lower,
      upper,
      workerCount,
      caps.cnnAvailable,
      (done) => onProgress?.(done, total, 'cpu_processing')
    );

    onProgress?.(0, total, 'gpu_processing');
    const gpuOut = await runWebGPUBatch(
      decoded,
      options,
      lower,
      upper,
      caps.cnnAvailable,
      (done) => onProgress?.(done, total, 'gpu_processing')
    );

    primaryOut = gpuOut;
    cpuVsGpu = {
      cpu_time_sec: Math.round(cpuOut.totalSec * 10000) / 10000,
      gpu_time_sec: Math.round(gpuOut.totalSec * 10000) / 10000,
      gpu_speedup_over_cpu:
        gpuOut.totalSec > 0 ? Math.round((cpuOut.totalSec / gpuOut.totalSec) * 100) / 100 : 0,
      cpu_stage_timings: {
        denoise: Math.round(cpuOut.stageTimings.denoise * 10000) / 10000,
        enhance: Math.round(cpuOut.stageTimings.enhance * 10000) / 10000,
        segment: Math.round(cpuOut.stageTimings.segment * 10000) / 10000,
      },
      gpu_stage_timings: {
        denoise: Math.round(gpuOut.stageTimings.denoise * 10000) / 10000,
        enhance: Math.round(gpuOut.stageTimings.enhance * 10000) / 10000,
        segment: Math.round(gpuOut.stageTimings.segment * 10000) / 10000,
      },
      cpu_per_image_times: cpuOut.perImageTimes,
      gpu_per_image_times: gpuOut.perImageTimes,
    };
  } else if (effectiveDevice === 'gpu') {
    onProgress?.(0, total, 'gpu_processing');
    primaryOut = await runWebGPUBatch(
      decoded,
      options,
      lower,
      upper,
      caps.cnnAvailable,
      (done) => onProgress?.(done, total, 'gpu_processing')
    );
  } else {
    onProgress?.(0, total, 'parallel_processing');
    primaryOut = await runCPUWorkerBatch(
      decoded,
      options,
      lower,
      upper,
      workerCount,
      caps.cnnAvailable,
      (done) => onProgress?.(done, total, 'parallel_processing')
    );
  }

  const results: ProcessingResult[] = await Promise.all(
    primaryOut.items.map(async (item) => ({
      original: item.originalUrl,
      processed: await encodeRGBAToObjectURL(item.rgba, item.width, item.height),
      filename: item.name,
      metrics: item.metrics,
    }))
  );

  const serialTime = serialOut ? Math.round(serialOut.totalSec * 100) / 100 : null;
  const parallelTime = Math.round(primaryOut.totalSec * 100) / 100;
  const speedup =
    serialOut && primaryOut.totalSec > 0
      ? Math.round((serialOut.totalSec / primaryOut.totalSec) * 100) / 100
      : null;

  onProgress?.(total, total, 'done');

  return {
    session_id: sessionId,
    metrics: {
      serial_time_sec: serialTime,
      parallel_time_sec: parallelTime,
      speedup,
      executor_type: 'webworker',
      compute_device: effectiveDevice,
      gpu_available: caps.webgpuAvailable,
      gpu_name: caps.gpuName,
      max_workers: workerCount,
      total_images: total,
      stage_timings: {
        parallel: {
          denoise: Math.round(primaryOut.stageTimings.denoise * 10000) / 10000,
          enhance: Math.round(primaryOut.stageTimings.enhance * 10000) / 10000,
          segment: Math.round(primaryOut.stageTimings.segment * 10000) / 10000,
        },
        serial: serialOut
          ? {
              denoise: Math.round(serialOut.stageTimings.denoise * 10000) / 10000,
              enhance: Math.round(serialOut.stageTimings.enhance * 10000) / 10000,
              segment: Math.round(serialOut.stageTimings.segment * 10000) / 10000,
            }
          : null,
      },
      per_image_times: {
        parallel: primaryOut.perImageTimes,
        serial: serialOut ? serialOut.perImageTimes : null,
      },
      cpu_vs_gpu: cpuVsGpu,
    },
    results,
  };
}
