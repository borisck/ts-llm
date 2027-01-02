import { attentionScale, isQ8Matrix, type MathBackend } from "./backend.ts";

export { attentionScale };

function requireLen(name: string, buf: Float32Array, n: number): void {
  if (buf.length !== n) {
    throw new Error(`${name} length ${buf.length} != ${n}`);
  }
}

/** y[r] = sum_c A[r, c] * x[c], A row-major [rows, cols]. */
export function gemv(A: Float32Array, rows: number, cols: number, x: Float32Array, y: Float32Array): void {
  requireLen("A", A, rows * cols);
  requireLen("x", x, cols);
  requireLen("y", y, rows);
  for (let r = 0; r < rows; r++) {
    let sum = 0;
    const row = r * cols;
    for (let c = 0; c < cols; c++) {
      sum += (A[row + c] ?? 0) * (x[c] ?? 0);
    }
    y[r] = sum;
  }
}

/**
 * out = x * w / sqrt(mean(x^2) + eps). Same as ggml `rms_norm`.
 */
export function rmsNorm(x: Float32Array, weight: Float32Array, eps: number, out: Float32Array): void {
  const n = x.length;
  requireLen("weight", weight, n);
  requireLen("out", out, n);
  if (n === 0) return;
  let sumsq = 0;
  for (let i = 0; i < n; i++) {
    const v = x[i] ?? 0;
    sumsq += v * v;
  }
  const scale = 1 / Math.sqrt(sumsq / n + eps);
  for (let i = 0; i < n; i++) {
    out[i] = (x[i] ?? 0) * scale * (weight[i] ?? 0);
  }
}

/** SiLU / swish: x / (1 + exp(-x)). */
export function siluInPlace(x: Float32Array): void {
  for (let i = 0; i < x.length; i++) {
    const v = x[i] ?? 0;
    x[i] = v / (1 + Math.exp(-v));
  }
}

/** In-place softmax with max-subtract. */
export function softmaxInPlace(x: Float32Array): void {
  const n = x.length;
  if (n === 0) return;
  let max = x[0] ?? 0;
  for (let i = 1; i < n; i++) {
    const v = x[i] ?? 0;
    if (v > max) max = v;
  }
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const e = Math.exp((x[i] ?? 0) - max);
    x[i] = e;
    sum += e;
  }
  const inv = 1 / sum;
  for (let i = 0; i < n; i++) {
    x[i] = (x[i] ?? 0) * inv;
  }
}

/**
 * GPT-NeoX / Qwen3 RoPE (`LLAMA_ROPE_TYPE_NEOX`).
 * For each head, pair `x[i]` with `x[i + headDim/2]`, not `(2i, 2i+1)`.
 * freq_i = theta ^ (-2i / headDim).
 */
export function ropeNeoX(
  qOrK: Float32Array,
  nHeads: number,
  headDim: number,
  pos: number,
  theta: number,
): void {
  if (headDim % 2 !== 0) {
    throw new Error(`RoPE head_dim ${headDim} must be even`);
  }
  requireLen("qOrK", qOrK, nHeads * headDim);
  const half = headDim / 2;
  for (let h = 0; h < nHeads; h++) {
    const base = h * headDim;
    for (let i = 0; i < half; i++) {
      const angle = pos * theta ** ((-2 * i) / headDim);
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      const i0 = base + i;
      const i1 = base + i + half;
      const x0 = qOrK[i0] ?? 0;
      const x1 = qOrK[i1] ?? 0;
      qOrK[i0] = x0 * cos - x1 * sin;
      qOrK[i1] = x0 * sin + x1 * cos;
    }
  }
}

export const naiveBackend: MathBackend = {
  gemv(A, rows, cols, x, y) {
    if (isQ8Matrix(A)) {
      throw new Error("naive f32 gemv cannot read Q8_0 weights; use --backend q8");
    }
    gemv(A, rows, cols, x, y);
  },
  rmsNorm,
  siluInPlace,
  softmaxInPlace,
  ropeNeoX,
};

/** Dequant-at-load reference. Same object as `naiveBackend`. */
export const naiveF32Backend: MathBackend = naiveBackend;
