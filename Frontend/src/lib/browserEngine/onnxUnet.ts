/**
 * Browser Pretrained U-Net CNN Inference (mateuszbuda/brain-segmentation-pytorch)
 * Uses onnxruntime-web with WebGPU (runs on user's GPU when available) and
 * automatic WASM fallback (runs on user's CPU).
 */
import * as ort from 'onnxruntime-web/webgpu';
import { postprocessUnetProbMap } from './cvAlgorithms';
import { RoiBbox } from './types';

let sessionPromise: Promise<{ session: ort.InferenceSession; provider: 'webgpu' | 'wasm' } | null> | null = null;
let cachedProvider: 'webgpu' | 'wasm' | 'unavailable' = 'unavailable';
let inferenceQueue: Promise<unknown> = Promise.resolve();

function getModelUrl(): string {
  const base = import.meta.env.BASE_URL || '/';
  return `${base.endsWith('/') ? base : `${base}/`}models/brain_unet.onnx`;
}

function getWasmBase(): string {
  const base = import.meta.env.BASE_URL || '/';
  return `${base.endsWith('/') ? base : `${base}/`}ort/`;
}

export function getCachedUnetProvider(): 'webgpu' | 'wasm' | 'unavailable' {
  return cachedProvider;
}

export async function isBrowserUnetAvailable(): Promise<boolean> {
  try {
    const res = await fetch(getModelUrl(), { method: 'HEAD' });
    return res.ok;
  } catch {
    return false;
  }
}

async function getSession(preferGpu: boolean): Promise<{
  session: ort.InferenceSession;
  provider: 'webgpu' | 'wasm';
} | null> {
  if (sessionPromise) return sessionPromise;

  sessionPromise = (async () => {
    ort.env.wasm.wasmPaths = getWasmBase();
    // Single-threaded WASM avoids needing COOP/COEP headers on static hosts like GitHub Pages
    ort.env.wasm.numThreads = 1;

    const modelUrl = getModelUrl();
    const providersToTry: Array<'webgpu' | 'wasm'> =
      preferGpu && typeof navigator !== 'undefined' && 'gpu' in navigator
        ? ['webgpu', 'wasm']
        : ['wasm'];

    for (const ep of providersToTry) {
      try {
        const session = await ort.InferenceSession.create(modelUrl, {
          executionProviders: [ep],
          graphOptimizationLevel: 'all',
        });
        cachedProvider = ep;
        return { session, provider: ep };
      } catch (err) {
        console.warn(`ONNX U-Net EP '${ep}' failed, trying next fallback:`, err);
      }
    }
    cachedProvider = 'unavailable';
    return null;
  })();

  return sessionPromise;
}

/**
 * Resize RGBA image to 256x256 (area-like bilinear downsample) and apply
 * per-image, per-channel z-score normalization matching Backend/cnn_segmentation.py.
 */
function preprocessToUnetTensor(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  const target = 256;
  const hw = target * target;
  const rgb = new Float32Array(hw * 3);

  for (let ty = 0; ty < target; ty++) {
    const srcY = ((ty + 0.5) * height) / target - 0.5;
    const y0 = Math.max(0, Math.min(height - 1, Math.floor(srcY)));
    const y1 = Math.max(0, Math.min(height - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, srcY - y0));

    for (let tx = 0; tx < target; tx++) {
      const srcX = ((tx + 0.5) * width) / target - 0.5;
      const x0 = Math.max(0, Math.min(width - 1, Math.floor(srcX)));
      const x1 = Math.max(0, Math.min(width - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, srcX - x0));

      const p00 = (y0 * width + x0) * 4;
      const p10 = (y0 * width + x1) * 4;
      const p01 = (y1 * width + x0) * 4;
      const p11 = (y1 * width + x1) * 4;

      const outIdx = (ty * target + tx) * 3;
      for (let c = 0; c < 3; c++) {
        const top = rgba[p00 + c] * (1 - fx) + rgba[p10 + c] * fx;
        const bot = rgba[p01 + c] * (1 - fx) + rgba[p11 + c] * fx;
        rgb[outIdx + c] = top * (1 - fy) + bot * fy;
      }
    }
  }

  // Per-channel mean & std
  const mean = [0, 0, 0];
  for (let i = 0; i < hw; i++) {
    mean[0] += rgb[i * 3];
    mean[1] += rgb[i * 3 + 1];
    mean[2] += rgb[i * 3 + 2];
  }
  mean[0] /= hw;
  mean[1] /= hw;
  mean[2] /= hw;

  const std = [0, 0, 0];
  for (let i = 0; i < hw; i++) {
    const d0 = rgb[i * 3] - mean[0];
    const d1 = rgb[i * 3 + 1] - mean[1];
    const d2 = rgb[i * 3 + 2] - mean[2];
    std[0] += d0 * d0;
    std[1] += d1 * d1;
    std[2] += d2 * d2;
  }
  std[0] = Math.sqrt(std[0] / hw) + 1e-8;
  std[1] = Math.sqrt(std[1] / hw) + 1e-8;
  std[2] = Math.sqrt(std[2] / hw) + 1e-8;

  // Convert HWC -> NCHW (1, 3, 256, 256)
  const nchw = new Float32Array(3 * hw);
  for (let i = 0; i < hw; i++) {
    nchw[i] = (rgb[i * 3] - mean[0]) / std[0];
    nchw[hw + i] = (rgb[i * 3 + 1] - mean[1]) / std[1];
    nchw[2 * hw + i] = (rgb[i * 3 + 2] - mean[2]) / std[2];
  }
  return nchw;
}

export async function runBrowserUnet(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  preferGpu = true
): Promise<{ mask: Uint8Array; roiBbox: RoiBbox | null; maxProb: number } | null> {
  const loaded = await getSession(preferGpu);
  if (!loaded) return null;

  const task = async () => {
    try {
      const nchw = preprocessToUnetTensor(rgba, width, height);
      const inputTensor = new ort.Tensor('float32', nchw, [1, 3, 256, 256]);
      const outputs = await loaded.session.run({ input: inputTensor });
      const outTensor = outputs.output || Object.values(outputs)[0];
      const prob256 = outTensor.data as Float32Array;
      return postprocessUnetProbMap(prob256, width, height, 0.5);
    } catch (err) {
      console.warn('Browser U-Net inference failed:', err);
      return null;
    }
  };

  const runPromise = inferenceQueue.then(task, task);
  inferenceQueue = runPromise.catch(() => null);
  return runPromise;
}
