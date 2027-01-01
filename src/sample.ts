/** Greedy helpers. Temperature / top-k sampling is a later phase. */

export type TopLogit = {
  id: number;
  logit: number;
};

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
