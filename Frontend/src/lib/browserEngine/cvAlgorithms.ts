/**
 * Pure TypeScript / TypedArray medical image processing pipeline.
 * Runs identically in browser main thread and inside Web Workers (no DOM dependency).
 */
import { RoiBbox } from './types';

function clampByte(v: number): number {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

export function rgbaToGray(rgba: Uint8ClampedArray, width: number, height: number): Uint8Array {
  const n = width * height;
  const gray = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    // Standard BT.601 luminance matching OpenCV BGR2GRAY
    gray[i] = Math.round(0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]);
  }
  return gray;
}

/**
 * Compute median of a Float32Array via Quickselect (O(n) average, avoids full sort).
 */
function quickselectMedian(arr: Float32Array): number {
  const n = arr.length;
  if (n === 0) return 0;
  const copy = new Float32Array(arr);
  const k = Math.floor(n / 2);

  let left = 0;
  let right = n - 1;
  while (left < right) {
    const pivot = copy[(left + right) >> 1];
    let i = left;
    let j = right;
    while (i <= j) {
      while (copy[i] < pivot) i++;
      while (copy[j] > pivot) j--;
      if (i <= j) {
        const tmp = copy[i];
        copy[i] = copy[j];
        copy[j] = tmp;
        i++;
        j--;
      }
    }
    if (j < k) left = i;
    if (k < i) right = j;
  }
  return copy[k];
}

export function estimateNoiseMADFromLaplacianAbs(coeffs: Float32Array): number {
  const mad = quickselectMedian(coeffs);
  return mad / 0.6745;
}

export function estimateNoiseMAD(rgba: Uint8ClampedArray, width: number, height: number): number {
  const gray = rgbaToGray(rgba, width, height);
  const coeffs = new Float32Array(width * height);
  for (let y = 0; y < height; y++) {
    const ym = y > 0 ? y - 1 : 0;
    const yp = y < height - 1 ? y + 1 : height - 1;
    for (let x = 0; x < width; x++) {
      const xm = x > 0 ? x - 1 : 0;
      const xp = x < width - 1 ? x + 1 : width - 1;
      const c = gray[y * width + x];
      const lap =
        gray[ym * width + x] +
        gray[yp * width + x] +
        gray[y * width + xm] +
        gray[y * width + xp] -
        4 * c;
      coeffs[y * width + x] = lap < 0 ? -lap : lap;
    }
  }
  return estimateNoiseMADFromLaplacianAbs(coeffs);
}

export function calculateGlobalNoiseThresholds(
  sigmas: number[]
): { lower: number; upper: number } {
  if (sigmas.length === 0) return { lower: 5.0, upper: 10.0 };
  const sorted = [...sigmas].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
  const mean = sigmas.reduce((s, v) => s + v, 0) / sigmas.length;
  const variance = sigmas.reduce((s, v) => s + (v - mean) * (v - mean), 0) / sigmas.length;
  const std = Math.sqrt(variance);
  return {
    lower: Math.max(5.0, median - 0.5 * std),
    upper: median + 0.75 * std,
  };
}

export function detectImageType(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): 'brain_mri' | 'brain_ct' | 'chest_ct' | 'natural' | 'unknown' {
  const n = width * height;
  if (n === 0) return 'unknown';

  let sumR = 0;
  let sumG = 0;
  let sumB = 0;
  let sumGray = 0;
  let sumSq = 0;
  const hist = new Float64Array(256);

  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const r = rgba[p];
    const g = rgba[p + 1];
    const b = rgba[p + 2];
    sumR += r;
    sumG += g;
    sumB += b;
    const gv = Math.round(0.299 * r + 0.587 * g + 0.114 * b);
    sumGray += gv;
    hist[gv]++;
    sumSq += r * r + g * g + b * b;
  }

  const meanR = sumR / n;
  const meanG = sumG / n;
  const meanB = sumB / n;
  const maxMean = Math.max(meanR, meanG, meanB);
  const minMean = Math.min(meanR, meanG, meanB);
  const channelSpread = maxMean - minMean;

  if (channelSpread >= 5) {
    const meanAll = (sumR + sumG + sumB) / (3 * n);
    const stdAll = Math.sqrt(Math.max(0, sumSq / (3 * n) - meanAll * meanAll));
    if (stdAll > 30) return 'natural';
  }

  const meanIntensity = sumGray / n;
  const aspectRatio = height > 0 ? width / height : 1.0;

  let darkCount = 0;
  for (let i = 0; i < 30; i++) darkCount += hist[i];
  const darkFraction = darkCount / n;

  let brightCount = 0;
  for (let i = 200; i < 256; i++) brightCount += hist[i];
  const brightFraction = brightCount / n;

  if (darkFraction > 0.35 && aspectRatio > 1.1) return 'chest_ct';
  if (darkFraction > 0.25 && meanIntensity < 80 && brightFraction < 0.05) return 'brain_ct';
  if (channelSpread < 15) return 'brain_mri';

  return 'unknown';
}

// ── Denoising Filters ────────────────────────────────────────

export function medianFilter(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  ksize = 5
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(rgba.length);
  const half = Math.floor(ksize / 2);
  const win = new Uint8Array(ksize * ksize);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const dst = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) {
        let count = 0;
        for (let dy = -half; dy <= half; dy++) {
          const yy = Math.min(height - 1, Math.max(0, y + dy));
          for (let dx = -half; dx <= half; dx++) {
            const xx = Math.min(width - 1, Math.max(0, x + dx));
            win[count++] = rgba[(yy * width + xx) * 4 + c];
          }
        }
        win.subarray(0, count).sort();
        out[dst + c] = win[count >> 1];
      }
      out[dst + 3] = 255;
    }
  }
  return out;
}

export function gaussianFilter(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  ksize = 5,
  sigma = 1.0
): Uint8ClampedArray {
  const half = Math.floor(ksize / 2);
  const kernel = new Float32Array(ksize);
  let kSum = 0;
  for (let i = -half; i <= half; i++) {
    const val = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + half] = val;
    kSum += val;
  }
  for (let i = 0; i < ksize; i++) kernel[i] /= kSum;

  const tmp = new Float32Array(width * height * 3);
  const out = new Uint8ClampedArray(rgba.length);

  // Horizontal pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = -half; k <= half; k++) {
        const xx = Math.min(width - 1, Math.max(0, x + k));
        const p = (y * width + xx) * 4;
        const w = kernel[k + half];
        r += rgba[p] * w;
        g += rgba[p + 1] * w;
        b += rgba[p + 2] * w;
      }
      const d = (y * width + x) * 3;
      tmp[d] = r;
      tmp[d + 1] = g;
      tmp[d + 2] = b;
    }
  }

  // Vertical pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let k = -half; k <= half; k++) {
        const yy = Math.min(height - 1, Math.max(0, y + k));
        const s = (yy * width + x) * 3;
        const w = kernel[k + half];
        r += tmp[s] * w;
        g += tmp[s + 1] * w;
        b += tmp[s + 2] * w;
      }
      const d = (y * width + x) * 4;
      out[d] = clampByte(r);
      out[d + 1] = clampByte(g);
      out[d + 2] = clampByte(b);
      out[d + 3] = 255;
    }
  }
  return out;
}

export function bilateralFilter(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  d = 7,
  sigmaColor = 50,
  sigmaSpace = 50
): Uint8ClampedArray {
  const half = Math.floor(d / 2);
  const out = new Uint8ClampedArray(rgba.length);
  const inv2Space = -1 / (2 * Math.max(1, sigmaSpace) * Math.max(1, sigmaSpace));
  const inv2Color = -1 / (2 * Math.max(1, sigmaColor) * Math.max(1, sigmaColor));

  // Precompute spatial kernel
  const spatial = new Float32Array(d * d);
  for (let dy = -half; dy <= half; dy++) {
    for (let dx = -half; dx <= half; dx++) {
      spatial[(dy + half) * d + (dx + half)] = Math.exp((dx * dx + dy * dy) * inv2Space);
    }
  }

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const centerIdx = (y * width + x) * 4;
      const cr = rgba[centerIdx];
      const cg = rgba[centerIdx + 1];
      const cb = rgba[centerIdx + 2];

      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let wSum = 0;

      for (let dy = -half; dy <= half; dy++) {
        const yy = Math.min(height - 1, Math.max(0, y + dy));
        for (let dx = -half; dx <= half; dx++) {
          const xx = Math.min(width - 1, Math.max(0, x + dx));
          const p = (yy * width + xx) * 4;
          const dr = rgba[p] - cr;
          const dg = rgba[p + 1] - cg;
          const db = rgba[p + 2] - cb;
          const rangeW = Math.exp((dr * dr + dg * dg + db * db) * inv2Color);
          const w = spatial[(dy + half) * d + (dx + half)] * rangeW;
          sumR += rgba[p] * w;
          sumG += rgba[p + 1] * w;
          sumB += rgba[p + 2] * w;
          wSum += w;
        }
      }

      out[centerIdx] = clampByte(sumR / wSum);
      out[centerIdx + 1] = clampByte(sumG / wSum);
      out[centerIdx + 2] = clampByte(sumB / wSum);
      out[centerIdx + 3] = 255;
    }
  }
  return out;
}

export function nlmFilter(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  h = 12
): Uint8ClampedArray {
  // Fast browser-friendly patch NLM (3x3 patch, 7x7 search window)
  const out = new Uint8ClampedArray(rgba.length);
  const searchR = 3;
  const patchR = 1;
  const h2 = 3 * (2 * patchR + 1) * (2 * patchR + 1) * h * h;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let sumR = 0;
      let sumG = 0;
      let sumB = 0;
      let wSum = 0;

      for (let sy = -searchR; sy <= searchR; sy++) {
        const ny = Math.min(height - 1, Math.max(0, y + sy));
        for (let sx = -searchR; sx <= searchR; sx++) {
          const nx = Math.min(width - 1, Math.max(0, x + sx));
          let dist = 0;
          for (let py = -patchR; py <= patchR; py++) {
            const y1 = Math.min(height - 1, Math.max(0, y + py));
            const y2 = Math.min(height - 1, Math.max(0, ny + py));
            for (let px = -patchR; px <= patchR; px++) {
              const x1 = Math.min(width - 1, Math.max(0, x + px));
              const x2 = Math.min(width - 1, Math.max(0, nx + px));
              const p1 = (y1 * width + x1) * 4;
              const p2 = (y2 * width + x2) * 4;
              const dr = rgba[p1] - rgba[p2];
              const dg = rgba[p1 + 1] - rgba[p2 + 1];
              const db = rgba[p1 + 2] - rgba[p2 + 2];
              dist += dr * dr + dg * dg + db * db;
            }
          }
          const w = Math.exp(-dist / h2);
          const np = (ny * width + nx) * 4;
          sumR += rgba[np] * w;
          sumG += rgba[np + 1] * w;
          sumB += rgba[np + 2] * w;
          wSum += w;
        }
      }

      const dst = (y * width + x) * 4;
      out[dst] = clampByte(sumR / wSum);
      out[dst + 1] = clampByte(sumG / wSum);
      out[dst + 2] = clampByte(sumB / wSum);
      out[dst + 3] = 255;
    }
  }
  return out;
}

export function autoDenoise(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  lower: number,
  upper: number
): { denoised: Uint8ClampedArray; action: string; sigma: number } {
  const sigma = estimateNoiseMAD(rgba, width, height);
  if (sigma < lower) {
    return { denoised: rgba.slice(), action: 'Skip', sigma };
  }
  if (sigma < upper) {
    const fs = Math.max(1, Math.round(sigma));
    return {
      denoised: bilateralFilter(rgba, width, height, 7, fs, fs),
      action: 'Mild Bilateral',
      sigma,
    };
  }
  return {
    denoised: nlmFilter(rgba, width, height, 10),
    action: 'Strong NLM',
    sigma,
  };
}

// ── Enhancement Filters ──────────────────────────────────────

/**
 * CLAHE on luminance channel with bilinear interpolation across 8x8 tile grid.
 */
export function applyCLAHE(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  clipLimit = 3.0,
  tilesX = 8,
  tilesY = 8
): Uint8ClampedArray {
  const n = width * height;
  const lum = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    lum[i] = Math.round(0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]);
  }

  const tileW = Math.max(1, Math.ceil(width / tilesX));
  const tileH = Math.max(1, Math.ceil(height / tilesY));
  const cdfs = new Array<Uint8Array>(tilesX * tilesY);

  for (let ty = 0; ty < tilesY; ty++) {
    const y0 = ty * tileH;
    const y1 = Math.min(height, (ty + 1) * tileH);
    for (let tx = 0; tx < tilesX; tx++) {
      const x0 = tx * tileW;
      const x1 = Math.min(width, (tx + 1) * tileW);

      const hist = new Int32Array(256);
      let count = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          hist[lum[y * width + x]]++;
          count++;
        }
      }

      if (count === 0) {
        const identity = new Uint8Array(256);
        for (let i = 0; i < 256; i++) identity[i] = i;
        cdfs[ty * tilesX + tx] = identity;
        continue;
      }

      // Clip histogram
      const limit = Math.max(1, Math.floor((clipLimit * count) / 256));
      let excess = 0;
      for (let i = 0; i < 256; i++) {
        if (hist[i] > limit) {
          excess += hist[i] - limit;
          hist[i] = limit;
        }
      }
      const redist = Math.floor(excess / 256);
      const rem = excess - redist * 256;
      for (let i = 0; i < 256; i++) {
        hist[i] += redist + (i < rem ? 1 : 0);
      }

      // Cumulative distribution normalized to 0..255
      const lut = new Uint8Array(256);
      let cdf = 0;
      for (let i = 0; i < 256; i++) {
        cdf += hist[i];
        lut[i] = clampByte((cdf * 255) / count);
      }
      cdfs[ty * tilesX + tx] = lut;
    }
  }

  const out = new Uint8ClampedArray(rgba.length);
  for (let y = 0; y < height; y++) {
    const gy = (y + 0.5) / tileH - 0.5;
    const ty0 = Math.max(0, Math.min(tilesY - 1, Math.floor(gy)));
    const ty1 = Math.max(0, Math.min(tilesY - 1, ty0 + 1));
    const fy = Math.max(0, Math.min(1, gy - ty0));

    for (let x = 0; x < width; x++) {
      const gx = (x + 0.5) / tileW - 0.5;
      const tx0 = Math.max(0, Math.min(tilesX - 1, Math.floor(gx)));
      const tx1 = Math.max(0, Math.min(tilesX - 1, tx0 + 1));
      const fx = Math.max(0, Math.min(1, gx - tx0));

      const idx = y * width + x;
      const v = lum[idx];
      const v00 = cdfs[ty0 * tilesX + tx0][v];
      const v10 = cdfs[ty0 * tilesX + tx1][v];
      const v01 = cdfs[ty1 * tilesX + tx0][v];
      const v11 = cdfs[ty1 * tilesX + tx1][v];

      const top = v00 * (1 - fx) + v10 * fx;
      const bot = v01 * (1 - fx) + v11 * fx;
      const newLum = top * (1 - fy) + bot * fy;

      const p = idx * 4;
      const oldLum = lum[idx];
      if (oldLum > 0) {
        const scale = newLum / oldLum;
        out[p] = clampByte(rgba[p] * scale);
        out[p + 1] = clampByte(rgba[p + 1] * scale);
        out[p + 2] = clampByte(rgba[p + 2] * scale);
      } else {
        const delta = newLum;
        out[p] = clampByte(delta);
        out[p + 1] = clampByte(delta);
        out[p + 2] = clampByte(delta);
      }
      out[p + 3] = 255;
    }
  }
  return out;
}

export function applyGamma(rgba: Uint8ClampedArray, gamma = 1.2): Uint8ClampedArray {
  const lut = new Uint8Array(256);
  const inv = 1.0 / gamma;
  for (let i = 0; i < 256; i++) {
    lut[i] = clampByte(Math.pow(i / 255, inv) * 255);
  }
  const out = new Uint8ClampedArray(rgba.length);
  for (let i = 0; i < rgba.length; i += 4) {
    out[i] = lut[rgba[i]];
    out[i + 1] = lut[rgba[i + 1]];
    out[i + 2] = lut[rgba[i + 2]];
    out[i + 3] = 255;
  }
  return out;
}

export function unsharpMask(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  alpha = 1.5
): Uint8ClampedArray {
  const blurred = gaussianFilter(rgba, width, height, 5, 1.0);
  const out = new Uint8ClampedArray(rgba.length);
  for (let i = 0; i < rgba.length; i += 4) {
    out[i] = clampByte(rgba[i] + alpha * (rgba[i] - blurred[i]));
    out[i + 1] = clampByte(rgba[i + 1] + alpha * (rgba[i + 1] - blurred[i + 1]));
    out[i + 2] = clampByte(rgba[i + 2] + alpha * (rgba[i + 2] - blurred[i + 2]));
    out[i + 3] = 255;
  }
  return out;
}

export function histogramEqualization(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): Uint8ClampedArray {
  const n = width * height;
  const lum = rgbaToGray(rgba, width, height);
  const hist = new Int32Array(256);
  for (let i = 0; i < n; i++) hist[lum[i]]++;

  let cdfMin = 0;
  for (let i = 0; i < 256; i++) {
    if (hist[i] > 0) {
      cdfMin = hist[i];
      break;
    }
  }
  const lut = new Uint8Array(256);
  let cdf = 0;
  const denom = Math.max(1, n - cdfMin);
  for (let i = 0; i < 256; i++) {
    cdf += hist[i];
    lut[i] = clampByte(((cdf - cdfMin) * 255) / denom);
  }

  const out = new Uint8ClampedArray(rgba.length);
  for (let i = 0; i < n; i++) {
    const p = i * 4;
    const oldY = lum[i];
    const newY = lut[oldY];
    if (oldY > 0) {
      const scale = newY / oldY;
      out[p] = clampByte(rgba[p] * scale);
      out[p + 1] = clampByte(rgba[p + 1] * scale);
      out[p + 2] = clampByte(rgba[p + 2] * scale);
    } else {
      out[p] = newY;
      out[p + 1] = newY;
      out[p + 2] = newY;
    }
    out[p + 3] = 255;
  }
  return out;
}

export function autoEnhance(rgba: Uint8ClampedArray, width: number, height: number): Uint8ClampedArray {
  const claheImg = applyCLAHE(rgba, width, height, 3.0, 8, 8);
  return unsharpMask(claheImg, width, height, 1.5);
}

// ── Morphology & Connected Components Helpers ────────────────

function otsuThreshold(gray: Uint8Array): number {
  const hist = new Float64Array(256);
  for (let i = 0; i < gray.length; i++) hist[gray[i]]++;
  const total = gray.length;
  let sum = 0;
  for (let i = 0; i < 256; i++) sum += i * hist[i];

  let sumB = 0;
  let wB = 0;
  let maxVar = -1;
  let threshold = 127;

  for (let t = 0; t < 256; t++) {
    wB += hist[t];
    if (wB === 0) continue;
    const wF = total - wB;
    if (wF === 0) break;
    sumB += t * hist[t];
    const mB = sumB / wB;
    const mF = (sum - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > maxVar) {
      maxVar = between;
      threshold = t;
    }
  }
  return threshold;
}

function morphOp(
  mask: Uint8Array,
  width: number,
  height: number,
  radius: number,
  dilate: boolean
): Uint8Array {
  // Fast separable 1D box erosion/dilation approximation (circular-ish with 2 passes)
  const tmp = new Uint8Array(mask.length);
  const out = new Uint8Array(mask.length);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let hit = dilate ? 0 : 255;
      const x0 = Math.max(0, x - radius);
      const x1 = Math.min(width - 1, x + radius);
      for (let xx = x0; xx <= x1; xx++) {
        const v = mask[y * width + xx];
        if (dilate && v > 0) {
          hit = 255;
          break;
        }
        if (!dilate && v === 0) {
          hit = 0;
          break;
        }
      }
      tmp[y * width + x] = hit;
    }
  }

  for (let y = 0; y < height; y++) {
    const y0 = Math.max(0, y - radius);
    const y1 = Math.min(height - 1, y + radius);
    for (let x = 0; x < width; x++) {
      let hit = dilate ? 0 : 255;
      for (let yy = y0; yy <= y1; yy++) {
        const v = tmp[yy * width + x];
        if (dilate && v > 0) {
          hit = 255;
          break;
        }
        if (!dilate && v === 0) {
          hit = 0;
          break;
        }
      }
      out[y * width + x] = hit;
    }
  }
  return out;
}

function morphClose(mask: Uint8Array, width: number, height: number, radius: number, iterations = 1): Uint8Array {
  let m = mask;
  for (let i = 0; i < iterations; i++) m = morphOp(m, width, height, radius, true);
  for (let i = 0; i < iterations; i++) m = morphOp(m, width, height, radius, false);
  return m;
}

function morphOpen(mask: Uint8Array, width: number, height: number, radius: number, iterations = 1): Uint8Array {
  let m = mask;
  for (let i = 0; i < iterations; i++) m = morphOp(m, width, height, radius, false);
  for (let i = 0; i < iterations; i++) m = morphOp(m, width, height, radius, true);
  return m;
}

interface Component {
  area: number;
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
  pixels: Int32Array;
}

function findComponents(mask: Uint8Array, width: number, height: number, minArea = 20): Component[] {
  const n = width * height;
  const visited = new Uint8Array(n);
  const queue = new Int32Array(n);
  const components: Component[] = [];

  for (let i = 0; i < n; i++) {
    if (mask[i] === 0 || visited[i]) continue;
    let head = 0;
    let tail = 0;
    queue[tail++] = i;
    visited[i] = 1;

    let minX = width;
    let minY = height;
    let maxX = 0;
    let maxY = 0;

    while (head < tail) {
      const idx = queue[head++];
      const y = Math.floor(idx / width);
      const x = idx - y * width;
      if (x < minX) minX = x;
      if (x > maxX) maxX = x;
      if (y < minY) minY = y;
      if (y > maxY) maxY = y;

      if (x > 0 && mask[idx - 1] > 0 && !visited[idx - 1]) {
        visited[idx - 1] = 1;
        queue[tail++] = idx - 1;
      }
      if (x < width - 1 && mask[idx + 1] > 0 && !visited[idx + 1]) {
        visited[idx + 1] = 1;
        queue[tail++] = idx + 1;
      }
      if (y > 0 && mask[idx - width] > 0 && !visited[idx - width]) {
        visited[idx - width] = 1;
        queue[tail++] = idx - width;
      }
      if (y < height - 1 && mask[idx + width] > 0 && !visited[idx + width]) {
        visited[idx + width] = 1;
        queue[tail++] = idx + width;
      }
    }

    if (tail >= minArea) {
      components.push({
        area: tail,
        minX,
        minY,
        maxX,
        maxY,
        pixels: queue.slice(0, tail),
      });
    }
  }

  components.sort((a, b) => b.area - a.area);
  return components;
}

export function stripSkull(gray: Uint8Array, width: number, height: number): Uint8Array {
  const thresh = otsuThreshold(gray);
  const binary = new Uint8Array(gray.length);
  for (let i = 0; i < gray.length; i++) {
    binary[i] = gray[i] > thresh ? 255 : 0;
  }
  const closed = morphClose(binary, width, height, 6, 2);
  const comps = findComponents(closed, width, height, 50);
  if (comps.length === 0) {
    return new Uint8Array(gray.length).fill(255);
  }
  const brainMask = new Uint8Array(gray.length);
  const largest = comps[0].pixels;
  for (let i = 0; i < largest.length; i++) brainMask[largest[i]] = 255;

  // Erode skull ring (~10px inward)
  let interior = morphOp(brainMask, width, height, 5, false);
  interior = morphOp(interior, width, height, 5, false);
  return interior;
}

export function kmeans1D(pixels: Float32Array, k = 3, maxIter = 15): {
  labels: Int32Array;
  centers: Float32Array;
} {
  const n = pixels.length;
  let pMin = pixels[0];
  let pMax = pixels[0];
  for (let i = 1; i < n; i++) {
    if (pixels[i] < pMin) pMin = pixels[i];
    if (pixels[i] > pMax) pMax = pixels[i];
  }

  const centers = new Float32Array(k);
  for (let c = 0; c < k; c++) {
    centers[c] = pMin + ((pMax - pMin) * c) / Math.max(1, k - 1);
  }

  const labels = new Int32Array(n);
  const sums = new Float64Array(k);
  const counts = new Int32Array(k);

  for (let iter = 0; iter < maxIter; iter++) {
    let changed = false;
    sums.fill(0);
    counts.fill(0);

    for (let i = 0; i < n; i++) {
      const val = pixels[i];
      let bestC = 0;
      let bestD = Math.abs(val - centers[0]);
      for (let c = 1; c < k; c++) {
        const d = Math.abs(val - centers[c]);
        if (d < bestD) {
          bestD = d;
          bestC = c;
        }
      }
      if (labels[i] !== bestC) {
        labels[i] = bestC;
        changed = true;
      }
      sums[bestC] += val;
      counts[bestC]++;
    }

    for (let c = 0; c < k; c++) {
      if (counts[c] > 0) centers[c] = sums[c] / counts[c];
    }
    if (!changed) break;
  }

  return { labels, centers };
}

export function finalizeContourMask(
  binaryMask: Uint8Array,
  width: number,
  height: number,
  minArea = 50
): { mask: Uint8Array; roiBbox: RoiBbox | null } {
  const opened = morphOpen(binaryMask, width, height, 2, 2);
  const comps = findComponents(opened, width, height, minArea);
  const finalMask = new Uint8Array(width * height);
  if (comps.length === 0) return { mask: finalMask, roiBbox: null };

  const largest = comps[0];
  for (let i = 0; i < largest.pixels.length; i++) {
    finalMask[largest.pixels[i]] = 255;
  }
  return {
    mask: finalMask,
    roiBbox: {
      x: largest.minX,
      y: largest.minY,
      w: largest.maxX - largest.minX + 1,
      h: largest.maxY - largest.minY + 1,
    },
  };
}

export function segmentMRIRobust(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  modality: string
): { mask: Uint8Array; roiBbox: RoiBbox | null } {
  const gray = rgbaToGray(rgba, width, height);
  const brainMask =
    modality === 'brain_mri' || modality === 'brain_ct'
      ? stripSkull(gray, width, height)
      : new Uint8Array(gray.length).fill(255);

  const coords: number[] = [];
  for (let i = 0; i < gray.length; i++) {
    if (brainMask[i] > 0) coords.push(i);
  }
  if (coords.length < 100) {
    return { mask: new Uint8Array(gray.length), roiBbox: null };
  }

  const brainPixels = new Float32Array(coords.length);
  for (let i = 0; i < coords.length; i++) {
    brainPixels[i] = gray[coords[i]];
  }

  const { labels, centers } = kmeans1D(brainPixels, 3, 15);

  let targetCluster = 0;
  if (modality === 'brain_ct') {
    const med = quickselectMedian(brainPixels);
    let maxDist = -1;
    for (let c = 0; c < 3; c++) {
      const dist = Math.abs(centers[c] - med);
      if (dist > maxDist) {
        maxDist = dist;
        targetCluster = c;
      }
    }
  } else {
    let maxCenter = -1;
    for (let c = 0; c < 3; c++) {
      if (centers[c] > maxCenter) {
        maxCenter = centers[c];
        targetCluster = c;
      }
    }
  }

  const binaryMask = new Uint8Array(gray.length);
  for (let i = 0; i < coords.length; i++) {
    if (labels[i] === targetCluster) {
      binaryMask[coords[i]] = 255;
    }
  }

  return finalizeContourMask(binaryMask, width, height, 50);
}

export function segmentChestCT(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): { mask: Uint8Array; roiBbox: RoiBbox | null } {
  const gray = rgbaToGray(rgba, width, height);
  let lungMask = new Uint8Array(gray.length);
  for (let i = 0; i < gray.length; i++) {
    lungMask[i] = gray[i] < 60 ? 255 : 0;
  }
  lungMask = morphOpen(lungMask, width, height, 3, 2);
  lungMask = morphClose(lungMask, width, height, 3, 3);

  const comps = findComponents(lungMask, width, height, 100);
  if (comps.length === 0) return { mask: new Uint8Array(gray.length), roiBbox: null };

  const lungOnly = new Uint8Array(gray.length);
  const lungPixels: number[] = [];
  for (let k = 0; k < Math.min(2, comps.length); k++) {
    const pix = comps[k].pixels;
    for (let i = 0; i < pix.length; i++) {
      lungOnly[pix[i]] = 255;
      lungPixels.push(gray[pix[i]]);
    }
  }

  if (lungPixels.length < 100) return { mask: new Uint8Array(gray.length), roiBbox: null };
  const mean = lungPixels.reduce((s, v) => s + v, 0) / lungPixels.length;
  const std = Math.sqrt(
    lungPixels.reduce((s, v) => s + (v - mean) * (v - mean), 0) / lungPixels.length
  );
  const threshold = mean + 1.5 * std;

  let abnormal = new Uint8Array(gray.length);
  for (let i = 0; i < gray.length; i++) {
    if (lungOnly[i] > 0 && gray[i] > threshold) abnormal[i] = 255;
  }
  abnormal = morphOpen(abnormal, width, height, 1, 1);

  const abComps = findComponents(abnormal, width, height, 20);
  const roiBbox: RoiBbox | null =
    abComps.length > 0
      ? {
          x: abComps[0].minX,
          y: abComps[0].minY,
          w: abComps[0].maxX - abComps[0].minX + 1,
          h: abComps[0].maxY - abComps[0].minY + 1,
        }
      : null;

  return { mask: abnormal, roiBbox };
}

export function grabcutForeground(
  rgba: Uint8ClampedArray,
  width: number,
  height: number
): Uint8Array {
  // Center-box foreground contrast segmentation matching grabcut ROI behavior
  const gray = rgbaToGray(rgba, width, height);
  const x0 = Math.floor(width * 0.2);
  const x1 = Math.floor(width * 0.8);
  const y0 = Math.floor(height * 0.2);
  const y1 = Math.floor(height * 0.8);

  const inner: number[] = [];
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) inner.push(gray[y * width + x]);
  }
  const innerArr = new Uint8Array(inner);
  const t = otsuThreshold(innerArr);
  const mask = new Uint8Array(gray.length);
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const idx = y * width + x;
      if (gray[idx] > t) mask[idx] = 255;
    }
  }
  return morphOpen(mask, width, height, 2, 1);
}

export function postprocessUnetProbMap(
  prob256: Float32Array,
  origW: number,
  origH: number,
  threshold = 0.5
): { mask: Uint8Array; roiBbox: RoiBbox | null; maxProb: number } {
  let maxProb = 0;
  for (let i = 0; i < prob256.length; i++) {
    if (prob256[i] > maxProb) maxProb = prob256[i];
  }

  // Bilinear resize from 256x256 to (origW, origH)
  const binary = new Uint8Array(origW * origH);
  for (let y = 0; y < origH; y++) {
    const srcY = ((y + 0.5) * 256) / origH - 0.5;
    const y0 = Math.max(0, Math.min(255, Math.floor(srcY)));
    const y1 = Math.max(0, Math.min(255, y0 + 1));
    const fy = Math.max(0, Math.min(1, srcY - y0));

    for (let x = 0; x < origW; x++) {
      const srcX = ((x + 0.5) * 256) / origW - 0.5;
      const x0 = Math.max(0, Math.min(255, Math.floor(srcX)));
      const x1 = Math.max(0, Math.min(255, x0 + 1));
      const fx = Math.max(0, Math.min(1, srcX - x0));

      const p00 = prob256[y0 * 256 + x0];
      const p10 = prob256[y0 * 256 + x1];
      const p01 = prob256[y1 * 256 + x0];
      const p11 = prob256[y1 * 256 + x1];
      const p = (p00 * (1 - fx) + p10 * fx) * (1 - fy) + (p01 * (1 - fx) + p11 * fx) * fy;
      if (p >= threshold) binary[y * origW + x] = 255;
    }
  }

  const cleaned = morphOpen(binary, origW, origH, 1, 1);
  const comps = findComponents(cleaned, origW, origH, 20);
  const finalMask = new Uint8Array(origW * origH);
  if (comps.length === 0) return { mask: finalMask, roiBbox: null, maxProb };

  for (const c of comps) {
    for (let i = 0; i < c.pixels.length; i++) finalMask[c.pixels[i]] = 255;
  }

  const largest = comps[0];
  return {
    mask: finalMask,
    roiBbox: {
      x: largest.minX,
      y: largest.minY,
      w: largest.maxX - largest.minX + 1,
      h: largest.maxY - largest.minY + 1,
    },
    maxProb,
  };
}

export function applyMaskOverlay(
  rgba: Uint8ClampedArray,
  mask: Uint8Array,
  width: number,
  height: number,
  withCyanContour = false
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(rgba);
  const alpha = withCyanContour ? 0.45 : 0.4;
  const n = width * height;

  for (let i = 0; i < n; i++) {
    if (mask[i] > 0) {
      const p = i * 4;
      // Red fill overlay matching OpenCV addWeighted(img, 1.0, red, alpha, 0)
      out[p] = clampByte(rgba[p] + 255 * alpha);
      out[p + 1] = clampByte(rgba[p + 1]);
      out[p + 2] = clampByte(rgba[p + 2]);
      out[p + 3] = 255;
    }
  }

  if (withCyanContour) {
    // 2px cyan border (#00FFFF -> R=0, G=255, B=255) on boundary pixels
    for (let y = 1; y < height - 1; y++) {
      for (let x = 1; x < width - 1; x++) {
        const idx = y * width + x;
        if (mask[idx] === 0) continue;
        const isEdge =
          mask[idx - 1] === 0 ||
          mask[idx + 1] === 0 ||
          mask[idx - width] === 0 ||
          mask[idx + width] === 0;
        if (isEdge) {
          for (let dy = -1; dy <= 1; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              const p = ((y + dy) * width + (x + dx)) * 4;
              out[p] = 0;
              out[p + 1] = 255;
              out[p + 2] = 255;
            }
          }
        }
      }
    }
  }

  return out;
}

export function computeRoiPct(mask: Uint8Array): number {
  let count = 0;
  for (let i = 0; i < mask.length; i++) if (mask[i] > 0) count++;
  return mask.length > 0 ? Math.round((count / mask.length) * 10000) / 100 : 0;
}
