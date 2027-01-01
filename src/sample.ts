/**
 * Greedy argmax, plus temperature / top-k sampling with a seeded RNG.
 * `temp === 0` is the identity path and does not touch the RNG.
 */

import { softmaxInPlace } from "./math/naive.ts";

export type TopLogit = {
  id: number;
  logit: number;
};

/** Uniform draw in `[0, 1)`. */
export type Rng = () => number;

export type SampleOptions = {
  /** 0 (default) is greedy argmax. */
  temp?: number;
  /** Keep the k highest logits before sampling. 0 (default) keeps the full vocab. */
  topK?: number;
};

/**
 * 32-bit mulberry32. Same seed → same `[0, 1)` stream. Seed is taken modulo 2^32.
 * Does not use `Math.random`.
 */
export function mulberry32(seed: number): Rng {
  if (!Number.isInteger(seed)) {
    throw new Error(`seed ${seed} must be an integer`);
  }
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Index of the maximum value; ties keep the smallest index. */
export function argmax(x: Float32Array): number {
  if (x.length === 0) {
    throw new Error("argmax of empty vector");
  }
  let best = 0;
  let bestV = x[0] ?? -Infinity;
  for (let i = 1; i < x.length; i++) {
    const v = x[i] ?? -Infinity;
    if (v > bestV) {
      bestV = v;
      best = i;
    }
  }
  return best;
}

/** Top `k` (id, logit) pairs, highest logit first; ties keep the smaller id. */
export function topK(x: Float32Array, k: number): TopLogit[] {
  if (!Number.isInteger(k) || k < 0) {
    throw new Error(`k ${k} must be a non-negative integer`);
  }
  const n = Math.min(k, x.length);
  if (n === 0) return [];

  const out: TopLogit[] = [];
  for (let i = 0; i < n; i++) {
    out.push({ id: i, logit: x[i] ?? -Infinity });
  }
  out.sort(cmpTop);

  for (let i = n; i < x.length; i++) {
    const logit = x[i] ?? -Infinity;
    const last = out[n - 1];
    if (last === undefined) break;
    if (logit < last.logit || (logit === last.logit && i > last.id)) continue;
    out[n - 1] = { id: i, logit };
    out.sort(cmpTop);
  }
  return out;
}

function cmpTop(a: TopLogit, b: TopLogit): number {
  return b.logit - a.logit || a.id - b.id;
}

/** Draw an index with probability `probs[i]` (must be non-negative and sum to ~1). */
export function sampleCategorical(probs: Float32Array, rng: Rng): number {
  if (probs.length === 0) {
    throw new Error("sampleCategorical of empty vector");
  }
  const u = rng();
  if (!(u >= 0 && u < 1)) {
    throw new Error(`rng() must be in [0, 1), got ${u}`);
  }
  let acc = 0;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i] ?? 0;
    if (u < acc) return i;
  }
  for (let i = probs.length - 1; i >= 0; i--) {
    if ((probs[i] ?? 0) > 0) return i;
  }
  throw new Error("sampleCategorical: no positive probability");
}

function requireTempK(opts: SampleOptions): { temp: number; k: number } {
  const temp = opts.temp ?? 0;
  const k = opts.topK ?? 0;
  if (!Number.isFinite(temp) || temp < 0) {
    throw new Error(`temp ${temp} must be a non-negative number`);
  }
  if (!Number.isInteger(k) || k < 0) {
    throw new Error(`topK ${k} must be a non-negative integer`);
  }
  return { temp, k };
}

/**
 * Pick a token id from `logits`. `temp === 0` is argmax and does not call `rng`.
 * `topK === 0` (or `topK >= vocab`) samples from the full softmax.
 * Does not mutate `logits`.
 */
export function sample(logits: Float32Array, rng: Rng, opts: SampleOptions = {}): number {
  if (logits.length === 0) {
    throw new Error("sample of empty logits");
  }
  const { temp, k } = requireTempK(opts);
  if (temp === 0) return argmax(logits);

  if (k > 0 && k < logits.length) {
    const rows = topK(logits, k);
    const scaled = new Float32Array(rows.length);
    for (let i = 0; i < rows.length; i++) {
      scaled[i] = (rows[i]?.logit ?? 0) / temp;
    }
    softmaxInPlace(scaled);
    const pick = sampleCategorical(scaled, rng);
    const row = rows[pick];
    if (row === undefined) {
      throw new Error("sample: top-k pick out of range");
    }
    return row.id;
  }

  const scaled = new Float32Array(logits.length);
  for (let i = 0; i < logits.length; i++) {
    scaled[i] = (logits[i] ?? 0) / temp;
  }
  softmaxInPlace(scaled);
  return sampleCategorical(scaled, rng);
}

export type LogitsDigest = {
  hash: string;
  min: number;
  max: number;
  argmax: number;
};

/** FNV-1a over the f32 bit patterns, plus min/max/argmax. */
export function logitsDigest(x: Float32Array): LogitsDigest {
  const view = new DataView(x.buffer, x.byteOffset, x.byteLength);
  let h = 2166136261;
  let min = Infinity;
  let max = -Infinity;
  let best = 0;
  for (let i = 0; i < x.length; i++) {
    const v = x[i] ?? 0;
    if (v < min) min = v;
    if (v > max) {
      max = v;
      best = i;
    }
    h ^= view.getUint32(i * 4, true);
    h = Math.imul(h, 16777619);
  }
  return { hash: (h >>> 0).toString(16).padStart(8, "0"), min, max, argmax: best };
}
