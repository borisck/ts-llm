/**
 * GEMV-row and softmax substeps for the V2 visualiser.
 * Same loops as `naive.ts` gemv / softmaxInPlace; not used by `forward()`.
 */

export const GEMV_OPS = ["gemv_q", "gemv_k", "gemv_v", "lm_head"] as const;
export type GemvOp = (typeof GEMV_OPS)[number];

export function isGemvOp(op: string): op is GemvOp {
  return (GEMV_OPS as readonly string[]).includes(op);
}

export type GemvInto = {
  rows: number;
  cols: number;
  A: number[];
  x: number[];
  y: number[];
};

/** Dot product of row `row` of row-major `A` with `x`. */
export function gemvRowDot(
  A: ArrayLike<number>,
  cols: number,
  x: ArrayLike<number>,
  row: number,
): number {
  let sum = 0;
  const off = row * cols;
  for (let c = 0; c < cols; c++) {
    sum += (A[off + c] ?? 0) * (x[c] ?? 0);
  }
  return Math.fround(sum);
}

/** Output of GEMV with only rows `0..=row` written. */
export function gemvPrefixY(
  A: ArrayLike<number>,
  rows: number,
  cols: number,
  x: ArrayLike<number>,
  row: number,
): Float32Array {
  if (!Number.isInteger(row) || row < 0 || row >= rows) {
    throw new Error(`GEMV row ${row} out of range 0..${rows - 1}`);
  }
  const y = new Float32Array(rows);
  for (let r = 0; r <= row; r++) {
    y[r] = gemvRowDot(A, cols, x, r);
  }
  return y;
}

export const SOFTMAX_FRAME_NAMES = ["raw", "shift", "exp", "probs"] as const;
export type SoftmaxFrameName = (typeof SOFTMAX_FRAME_NAMES)[number];

export type SoftmaxFrame = {
  name: SoftmaxFrameName;
  data: Float32Array;
};

/**
 * Per-head softmax teaching frames: raw → subtract max → exp → divide.
 * `scores` is row-major `[nHead, seq]`.
 */
export function softmaxFrames(
  scores: ArrayLike<number>,
  nHead: number,
  seq: number,
): SoftmaxFrame[] {
  if (!Number.isInteger(nHead) || nHead <= 0 || !Number.isInteger(seq) || seq <= 0) {
    throw new Error(`softmaxFrames: bad shape [${nHead}, ${seq}]`);
  }
  const n = nHead * seq;
  if (scores.length !== n) {
    throw new Error(`softmaxFrames: data length ${scores.length} != ${n}`);
  }
  const raw = new Float32Array(n);
  const shift = new Float32Array(n);
  const expv = new Float32Array(n);
  const probs = new Float32Array(n);
  for (let i = 0; i < n; i++) raw[i] = scores[i] ?? 0;
  for (let h = 0; h < nHead; h++) {
    const off = h * seq;
    let max = raw[off] ?? 0;
    for (let t = 1; t < seq; t++) {
      const v = raw[off + t] ?? 0;
      if (v > max) max = v;
    }
    let sum = 0;
    for (let t = 0; t < seq; t++) {
      const s = (raw[off + t] ?? 0) - max;
      shift[off + t] = s;
      const e = Math.exp(s);
      expv[off + t] = e;
      sum += e;
    }
    const inv = 1 / sum;
    for (let t = 0; t < seq; t++) {
      probs[off + t] = (expv[off + t] ?? 0) * inv;
    }
  }
  return [
    { name: "raw", data: raw },
    { name: "shift", data: shift },
    { name: "exp", data: expv },
    { name: "probs", data: probs },
  ];
}
