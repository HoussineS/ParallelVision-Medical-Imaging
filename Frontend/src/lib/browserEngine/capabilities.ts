import { detectWebGPU } from './webgpuPipeline';
import { isBrowserUnetAvailable } from './onnxUnet';
import { BrowserCapabilities } from './types';

let cachedCaps: BrowserCapabilities | null = null;

export async function getBrowserCapabilities(): Promise<BrowserCapabilities> {
  if (cachedCaps) return cachedCaps;

  const cpuCores =
    typeof navigator !== 'undefined' && navigator.hardwareConcurrency
      ? navigator.hardwareConcurrency
      : 4;

  const [webgpu, cnnAvailable] = await Promise.all([
    detectWebGPU(),
    isBrowserUnetAvailable(),
  ]);

  cachedCaps = {
    cpuCores,
    webgpuAvailable: webgpu.available,
    gpuName: webgpu.gpuName,
    cnnAvailable,
    cnnProvider: !cnnAvailable ? 'unavailable' : webgpu.available ? 'webgpu' : 'wasm',
  };
  return cachedCaps;
}
