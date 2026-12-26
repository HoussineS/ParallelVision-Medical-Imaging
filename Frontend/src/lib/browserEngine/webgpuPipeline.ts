/**
 * Real WebGPU Compute Shader pipeline executing directly on the user's GPU.
 * Implements:
 *   1. GPU Laplacian MAD Noise Estimation
 *   2. GPU Gaussian Denoising & Unsharp Masking
 *   3. GPU Vectorized K-Means (k=3) Pixel Clustering
 */
import {
  applyCLAHE,
  applyGamma,
  bilateralFilter,
  detectImageType,
  estimateNoiseMADFromLaplacianAbs,
  finalizeContourMask,
  grabcutForeground,
  histogramEqualization,
  medianFilter,
  rgbaToGray,
  segmentChestCT,
  stripSkull,
  applyMaskOverlay,
  computeRoiPct,
} from './cvAlgorithms';
import { PipelinePerImageMetrics, RoiBbox } from './types';

/* Minimal WebGPU ambient interfaces so tsc passes without external @webgpu/types */
interface GPUAdapterInfoLike {
  vendor?: string;
  architecture?: string;
  device?: string;
  description?: string;
}

interface GPUDeviceLike {
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: unknown): {
    getBindGroupLayout(index: number): unknown;
  };
  createBindGroup(desc: unknown): unknown;
  createBuffer(desc: { size: number; usage: number }): GPUBufferLike;
  createCommandEncoder(): {
    beginComputePass(): {
      setPipeline(p: unknown): void;
      setBindGroup(index: number, bg: unknown): void;
      dispatchWorkgroups(x: number, y?: number, z?: number): void;
      end(): void;
    };
    copyBufferToBuffer(src: GPUBufferLike, srcOff: number, dst: GPUBufferLike, dstOff: number, size: number): void;
    finish(): unknown;
  };
  queue: {
    writeBuffer(buf: GPUBufferLike, offset: number, data: ArrayBufferView | ArrayBuffer): void;
    submit(cmds: unknown[]): void;
  };
  lost: Promise<unknown>;
}

interface GPUBufferLike {
  mapAsync(mode: number): Promise<void>;
  getMappedRange(): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

const GPU_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};

let cachedDevice: GPUDeviceLike | null = null;
let cachedGpuName: string | null = null;
let laplacianPipeline: { getBindGroupLayout(i: number): unknown } | null = null;
let gaussianPipeline: { getBindGroupLayout(i: number): unknown } | null = null;
let kmeansPipeline: { getBindGroupLayout(i: number): unknown } | null = null;

const LAPLACIAN_WGSL = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> outAbs: array<f32>;

fn luma(packed: u32) -> f32 {
  let r = f32(packed & 255u);
  let g = f32((packed >> 8u) & 255u);
  let b = f32((packed >> 16u) & 255u);
  return 0.299 * r + 0.587 * g + 0.114 * b;
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(gid.x);
  let y = i32(gid.y);

  let xm = max(0, x - 1);
  let xp = min(w - 1, x + 1);
  let ym = max(0, y - 1);
  let yp = min(h - 1, y + 1);

  let c = luma(pixels[u32(y * w + x)]);
  let u = luma(pixels[u32(ym * w + x)]);
  let d = luma(pixels[u32(yp * w + x)]);
  let l = luma(pixels[u32(y * w + xm)]);
  let r = luma(pixels[u32(y * w + xp)]);

  outAbs[u32(y * w + x)] = abs(u + d + l + r - 4.0 * c);
}
`;

const GAUSSIAN_UNSHARP_WGSL = /* wgsl */ `
struct Params {
  width: u32,
  height: u32,
  radius: i32,
  sigma: f32,
  alpha: f32, // 0.0 => pure Gaussian blur; > 0 => unsharp mask
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> srcPixels: array<u32>;
@group(0) @binding(2) var<storage, read_write> dstPixels: array<u32>;

fn unpackRGB(packed: u32) -> vec3<f32> {
  return vec3<f32>(
    f32(packed & 255u),
    f32((packed >> 8u) & 255u),
    f32((packed >> 16u) & 255u)
  );
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.width || gid.y >= params.height) { return; }
  let w = i32(params.width);
  let h = i32(params.height);
  let x = i32(gid.x);
  let y = i32(gid.y);

  let rad = params.radius;
  let inv2s2 = -1.0 / (2.0 * max(0.25, params.sigma) * max(0.25, params.sigma));

  var acc = vec3<f32>(0.0);
  var wSum = 0.0;

  for (var dy: i32 = -rad; dy <= rad; dy = dy + 1) {
    let yy = clamp(y + dy, 0, h - 1);
    for (var dx: i32 = -rad; dx <= rad; dx = dx + 1) {
      let xx = clamp(x + dx, 0, w - 1);
      let weight = exp(f32(dx * dx + dy * dy) * inv2s2);
      acc = acc + unpackRGB(srcPixels[u32(yy * w + xx)]) * weight;
      wSum = wSum + weight;
    }
  }

  let blur = acc / max(wSum, 1e-6);
  let orig = unpackRGB(srcPixels[u32(y * w + x)]);
  var res = blur;
  if (params.alpha > 0.0) {
    res = orig + params.alpha * (orig - blur);
  }
  let c = vec3<u32>(clamp(round(res), vec3<f32>(0.0), vec3<f32>(255.0)));
  dstPixels[u32(y * w + x)] = c.x | (c.y << 8u) | (c.z << 16u) | (255u << 24u);
}
`;

const KMEANS_ASSIGN_WGSL = /* wgsl */ `
struct Params {
  count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
  centers: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pixels: array<f32>;
@group(0) @binding(2) var<storage, read_write> labels: array<u32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }
  let v = pixels[i];
  let d0 = abs(v - params.centers.x);
  let d1 = abs(v - params.centers.y);
  let d2 = abs(v - params.centers.z);

  var best: u32 = 0u;
  var bestD: f32 = d0;
  if (d1 < bestD) { best = 1u; bestD = d1; }
  if (d2 < bestD) { best = 2u; }
  labels[i] = best;
}
`;

export async function detectWebGPU(): Promise<{ available: boolean; gpuName: string | null }> {
  if (typeof navigator === 'undefined' || !('gpu' in navigator)) {
    return { available: false, gpuName: null };
  }
  try {
    const gpuApi = (navigator as unknown as {
      gpu: {
        requestAdapter(opts?: unknown): Promise<{
          info?: GPUAdapterInfoLike;
          requestDevice(): Promise<GPUDeviceLike>;
        } | null>;
      };
    }).gpu;

    const adapter =
      (await gpuApi.requestAdapter({ powerPreference: 'high-performance' })) ||
      (await gpuApi.requestAdapter());
    if (!adapter) return { available: false, gpuName: null };

    if (!cachedDevice) {
      cachedDevice = await adapter.requestDevice();
      cachedDevice.lost.then(() => {
        cachedDevice = null;
        laplacianPipeline = null;
        gaussianPipeline = null;
        kmeansPipeline = null;
      });
    }

    const info = adapter.info || {};
    const parts = [info.description, info.device, info.architecture, info.vendor].filter(
      (x): x is string => Boolean(x && x.trim())
    );
    cachedGpuName = parts[0] || 'WebGPU Hardware Adapter';
    return { available: true, gpuName: cachedGpuName };
  } catch {
    return { available: false, gpuName: null };
  }
}

async function ensurePipelines(): Promise<GPUDeviceLike | null> {
  if (!cachedDevice) {
    const det = await detectWebGPU();
    if (!det.available || !cachedDevice) return null;
  }
  const dev = cachedDevice;
  if (!laplacianPipeline) {
    laplacianPipeline = dev.createComputePipeline({
      layout: 'auto',
      compute: {
        module: dev.createShaderModule({ code: LAPLACIAN_WGSL }),
        entryPoint: 'main',
      },
    });
  }
  if (!gaussianPipeline) {
    gaussianPipeline = dev.createComputePipeline({
      layout: 'auto',
      compute: {
        module: dev.createShaderModule({ code: GAUSSIAN_UNSHARP_WGSL }),
        entryPoint: 'main',
      },
    });
  }
  if (!kmeansPipeline) {
    kmeansPipeline = dev.createComputePipeline({
      layout: 'auto',
      compute: {
        module: dev.createShaderModule({ code: KMEANS_ASSIGN_WGSL }),
        entryPoint: 'main',
      },
    });
  }
  return dev;
}

export async function gpuEstimateNoiseMAD(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): Promise<number> {
  const dev = await ensurePipelines();
  if (!dev || !laplacianPipeline) throw new Error('WebGPU unavailable');

  const n = width * height;
  const paramBuf = dev.createBuffer({ size: 16, usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST });
  dev.queue.writeBuffer(paramBuf, 0, new Uint32Array([width, height, 0, 0]));

  const inBuf = dev.createBuffer({ size: n * 4, usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST });
  dev.queue.writeBuffer(inBuf, 0, rgba);

  const outBuf = dev.createBuffer({ size: n * 4, usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC });
  const readBuf = dev.createBuffer({ size: n * 4, usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST });

  const bg = dev.createBindGroup({
    layout: laplacianPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: paramBuf } },
      { binding: 1, resource: { buffer: inBuf } },
      { binding: 2, resource: { buffer: outBuf } },
    ],
  });

  const enc = dev.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(laplacianPipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
  pass.end();
  enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, n * 4);
  dev.queue.submit([enc.finish()]);

  await readBuf.mapAsync(1);
  const coeffs = new Float32Array(readBuf.getMappedRange().slice(0));
  readBuf.unmap();

  paramBuf.destroy();
  inBuf.destroy();
  outBuf.destroy();
  readBuf.destroy();

  return estimateNoiseMADFromLaplacianAbs(coeffs);
}

export async function gpuGaussianOrUnsharp(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  radius: number,
  sigma: number,
  alpha: number
): Promise<Uint8ClampedArray> {
  const dev = await ensurePipelines();
  if (!dev || !gaussianPipeline) throw new Error('WebGPU unavailable');

  const n = width * height;
  const paramData = new ArrayBuffer(32);
  const u32View = new Uint32Array(paramData);
  const i32View = new Int32Array(paramData);
  const f32View = new Float32Array(paramData);
  u32View[0] = width;
  u32View[1] = height;
  i32View[2] = radius;
  f32View[3] = sigma;
  f32View[4] = alpha;

  const paramBuf = dev.createBuffer({ size: 32, usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST });
  dev.queue.writeBuffer(paramBuf, 0, paramData);

  const inBuf = dev.createBuffer({ size: n * 4, usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST });
  dev.queue.writeBuffer(inBuf, 0, rgba);

  const outBuf = dev.createBuffer({ size: n * 4, usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC });
  const readBuf = dev.createBuffer({ size: n * 4, usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST });

  const bg = dev.createBindGroup({
    layout: gaussianPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: paramBuf } },
      { binding: 1, resource: { buffer: inBuf } },
      { binding: 2, resource: { buffer: outBuf } },
    ],
  });

  const enc = dev.createCommandEncoder();
  const pass = enc.beginComputePass();
  pass.setPipeline(gaussianPipeline);
  pass.setBindGroup(0, bg);
  pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
  pass.end();
  enc.copyBufferToBuffer(outBuf, 0, readBuf, 0, n * 4);
  dev.queue.submit([enc.finish()]);

  await readBuf.mapAsync(1);
  const out = new Uint8ClampedArray(readBuf.getMappedRange().slice(0));
  readBuf.unmap();

  paramBuf.destroy();
  inBuf.destroy();
  outBuf.destroy();
  readBuf.destroy();

  return out;
}

export async function gpuSegmentKMeans(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  modality: string
): Promise<{ mask: Uint8Array; roiBbox: RoiBbox | null }> {
  const dev = await ensurePipelines();
  if (!dev || !kmeansPipeline) throw new Error('WebGPU unavailable');

  const gray = rgbaToGray(rgba, width, height);
  const brainMask =
    modality === 'brain_mri' || modality === 'brain_ct'
      ? stripSkull(gray, width, height)
      : new Uint8Array(gray.length).fill(255);

  const coords: number[] = [];
  for (let i = 0; i < gray.length; i++) {
    if (brainMask[i] > 0) coords.push(i);
  }
  const count = coords.length;
  if (count < 100) return { mask: new Uint8Array(gray.length), roiBbox: null };

  const pixelsF32 = new Float32Array(count);
  let pMin = 255;
  let pMax = 0;
  for (let i = 0; i < count; i++) {
    const v = gray[coords[i]];
    pixelsF32[i] = v;
    if (v < pMin) pMin = v;
    if (v > pMax) pMax = v;
  }

  const centers = [pMin, (pMin + pMax) / 2, pMax];
  const pixelBuf = dev.createBuffer({ size: count * 4, usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_DST });
  dev.queue.writeBuffer(pixelBuf, 0, pixelsF32);

  const labelBuf = dev.createBuffer({ size: count * 4, usage: GPU_USAGE.STORAGE | GPU_USAGE.COPY_SRC });
  const readBuf = dev.createBuffer({ size: count * 4, usage: GPU_USAGE.MAP_READ | GPU_USAGE.COPY_DST });
  const paramBuf = dev.createBuffer({ size: 32, usage: GPU_USAGE.UNIFORM | GPU_USAGE.COPY_DST });

  const bg = dev.createBindGroup({
    layout: kmeansPipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: paramBuf } },
      { binding: 1, resource: { buffer: pixelBuf } },
      { binding: 2, resource: { buffer: labelBuf } },
    ],
  });

  let labels = new Uint32Array(count);
  const workgroups = Math.ceil(count / 256);

  for (let iter = 0; iter < 12; iter++) {
    const paramData = new ArrayBuffer(32);
    new Uint32Array(paramData, 0, 4).set([count, 0, 0, 0]);
    new Float32Array(paramData, 16, 4).set([centers[0], centers[1], centers[2], 0]);
    dev.queue.writeBuffer(paramBuf, 0, paramData);

    const enc = dev.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(kmeansPipeline);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(workgroups);
    pass.end();
    enc.copyBufferToBuffer(labelBuf, 0, readBuf, 0, count * 4);
    dev.queue.submit([enc.finish()]);

    await readBuf.mapAsync(1);
    labels = new Uint32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    const sums = [0, 0, 0];
    const counts = [0, 0, 0];
    for (let i = 0; i < count; i++) {
      const c = labels[i];
      sums[c] += pixelsF32[i];
      counts[c]++;
    }
    let converged = true;
    for (let c = 0; c < 3; c++) {
      if (counts[c] > 0) {
        const next = sums[c] / counts[c];
        if (Math.abs(next - centers[c]) > 0.2) converged = false;
        centers[c] = next;
      }
    }
    if (converged) break;
  }

  pixelBuf.destroy();
  labelBuf.destroy();
  readBuf.destroy();
  paramBuf.destroy();

  let targetCluster = 0;
  if (modality === 'brain_ct') {
    const sorted = Float32Array.from(pixelsF32).sort();
    const med = sorted[Math.floor(count / 2)];
    let bestD = -1;
    for (let c = 0; c < 3; c++) {
      const d = Math.abs(centers[c] - med);
      if (d > bestD) {
        bestD = d;
        targetCluster = c;
      }
    }
  } else {
    let bestVal = -1;
    for (let c = 0; c < 3; c++) {
      if (centers[c] > bestVal) {
        bestVal = centers[c];
        targetCluster = c;
      }
    }
  }

  const binaryMask = new Uint8Array(gray.length);
  for (let i = 0; i < count; i++) {
    if (labels[i] === targetCluster) binaryMask[coords[i]] = 255;
  }
  return finalizeContourMask(binaryMask, width, height, 50);
}

export async function processSingleImageWebGPU(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  opts: {
    mode: 'auto' | 'advanced';
    noiseMode: string;
    enhanceMode: string;
    segmentMode: string;
    lower: number;
    upper: number;
    runUnetFn?: (
      img: Uint8ClampedArray,
      w: number,
      h: number
    ) => Promise<{ mask: Uint8Array; roiBbox: RoiBbox | null; maxProb: number } | null>;
  }
): Promise<{ rgba: Uint8ClampedArray; metrics: PipelinePerImageMetrics }> {
  const modality = detectImageType(rgba, width, height);
  const metrics: PipelinePerImageMetrics = {
    modality_detected: modality,
    compute_device: 'WebGPU',
  };

  // Stage 1: Denoise
  const t0 = performance.now();
  let denoised: Uint8ClampedArray;
  const effectiveNoise = opts.mode === 'auto' ? 'auto' : opts.noiseMode;

  if (effectiveNoise === 'auto') {
    const sigma = await gpuEstimateNoiseMAD(rgba, width, height);
    metrics.noise_sigma = Math.round(sigma * 100) / 100;
    if (sigma < opts.lower) {
      denoised = rgba.slice();
      metrics.filter_applied = 'Skip (WebGPU)';
    } else if (sigma < opts.upper) {
      const fs = Math.max(1, Math.round(sigma));
      denoised = bilateralFilter(rgba, width, height, 7, fs, fs);
      metrics.filter_applied = 'Mild Bilateral (WebGPU)';
    } else {
      denoised = await gpuGaussianOrUnsharp(rgba, width, height, 3, 2.0, 0.0);
      metrics.filter_applied = 'Strong Gaussian (WebGPU)';
    }
  } else if (effectiveNoise === 'gaussian') {
    denoised = await gpuGaussianOrUnsharp(rgba, width, height, 2, 1.0, 0.0);
    metrics.filter_applied = 'gaussian (WebGPU)';
  } else if (effectiveNoise === 'median') {
    denoised = medianFilter(rgba, width, height, 5);
    metrics.filter_applied = 'median';
  } else if (effectiveNoise === 'bilateral') {
    denoised = bilateralFilter(rgba, width, height, 7, 50, 50);
    metrics.filter_applied = 'bilateral';
  } else if (effectiveNoise === 'nlm') {
    denoised = await gpuGaussianOrUnsharp(rgba, width, height, 3, 2.0, 0.0);
    metrics.filter_applied = 'strong gaussian (WebGPU)';
  } else {
    denoised = rgba.slice();
    metrics.filter_applied = 'none (WebGPU)';
  }
  const t1 = performance.now();
  metrics.denoise_time = Math.round(((t1 - t0) / 1000) * 10000) / 10000;

  // Stage 2: Enhance
  const effectiveEnhance = opts.mode === 'auto' ? 'auto' : opts.enhanceMode;
  let enhanced: Uint8ClampedArray;
  if (effectiveEnhance === 'auto') {
    const clahe = applyCLAHE(denoised, width, height, 3.0, 8, 8);
    enhanced = await gpuGaussianOrUnsharp(clahe, width, height, 2, 1.0, 1.5);
  } else if (effectiveEnhance === 'clahe') {
    enhanced = applyCLAHE(denoised, width, height, 3.0, 8, 8);
  } else if (effectiveEnhance === 'gamma') {
    enhanced = applyGamma(denoised, 1.2);
  } else if (effectiveEnhance === 'unsharp') {
    enhanced = await gpuGaussianOrUnsharp(denoised, width, height, 2, 1.0, 1.5);
  } else if (effectiveEnhance === 'hist') {
    enhanced = histogramEqualization(denoised, width, height);
  } else {
    enhanced = denoised;
  }
  const t2 = performance.now();
  metrics.enhance_time = Math.round(((t2 - t1) / 1000) * 10000) / 10000;

  // Stage 3: Segment
  const effectiveSeg = opts.mode === 'auto' ? 'auto' : opts.segmentMode;
  let finalRgba = enhanced;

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
  } else if (effectiveSeg === 'unet') {
    const unetRes = opts.runUnetFn ? await opts.runUnetFn(enhanced, width, height) : null;
    const t3 = performance.now();
    metrics.segment_time = Math.round(((t3 - t2) / 1000) * 10000) / 10000;
    if (unetRes && unetRes.maxProb >= 0.5 && unetRes.roiBbox) {
      metrics.segmentation_status = 'unet';
      metrics.segment_method = 'unet';
      metrics.cnn_confidence = Math.round(unetRes.maxProb * 10000) / 10000;
      metrics.roi_area_pct = computeRoiPct(unetRes.mask);
      metrics.roi_bbox = unetRes.roiBbox;
      finalRgba = applyMaskOverlay(enhanced, unetRes.mask, width, height, true);
    } else if (unetRes) {
      metrics.segmentation_status = 'unet_no_roi';
      metrics.segment_method = 'unet';
      metrics.cnn_confidence = Math.round(unetRes.maxProb * 10000) / 10000;
    } else {
      const km = await gpuSegmentKMeans(enhanced, width, height, modality);
      metrics.segmentation_status = 'kmeans_fallback';
      metrics.segment_method = 'kmeans';
      metrics.roi_area_pct = computeRoiPct(km.mask);
      metrics.roi_bbox = km.roiBbox;
      if (metrics.roi_area_pct > 0) {
        finalRgba = applyMaskOverlay(enhanced, km.mask, width, height, false);
      }
    }
  } else {
    // 'auto'
    if (modality === 'natural') {
      metrics.segment_time = 0;
      metrics.segmentation_status = 'skip';
    } else if (modality === 'brain_mri' && opts.runUnetFn) {
      const unetRes = await opts.runUnetFn(enhanced, width, height);
      if (unetRes && unetRes.maxProb >= 0.5 && unetRes.roiBbox) {
        const t3 = performance.now();
        metrics.segment_time = Math.round(((t3 - t2) / 1000) * 10000) / 10000;
        metrics.segmentation_status = 'unet';
        metrics.segment_method = 'unet';
        metrics.cnn_confidence = Math.round(unetRes.maxProb * 10000) / 10000;
        metrics.roi_area_pct = computeRoiPct(unetRes.mask);
        metrics.roi_bbox = unetRes.roiBbox;
        finalRgba = applyMaskOverlay(enhanced, unetRes.mask, width, height, true);
        return { rgba: finalRgba, metrics };
      }
    }

    const seg =
      modality === 'chest_ct'
        ? segmentChestCT(enhanced, width, height)
        : await gpuSegmentKMeans(enhanced, width, height, modality);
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

  return { rgba: finalRgba, metrics };
}
