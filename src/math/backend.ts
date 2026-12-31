/**
 * Hot kernels. Later backends (Q8 GEMV, WASM, WebGPU) implement this
 * without touching the transformer.
 *
 * `gemv` is ggml `mul_mat` on a vector: `y = A x` with `A` row-major
 * `[rows, cols]`. A GGUF weight listed `{n_embd, n_out}` (innermost first)
 * is that layout: `rows = n_out`, `cols = n_embd`.
 */
export type MathBackend = {
  gemv(A: Float32Array, rows: number, cols: number, x: Float32Array, y: Float32Array): void;
  rmsNorm(x: Float32Array, weight: Float32Array, eps: number, out: Float32Array): void;
  siluInPlace(x: Float32Array): void;
  softmaxInPlace(x: Float32Array): void;
  /** In-place NeoX RoPE: pair dim `i` with `i + headDim/2`. */
  ropeNeoX(qOrK: Float32Array, nHeads: number, headDim: number, pos: number, theta: number): void;
};

export function attentionScale(headDim: number): number {
  return 1 / Math.sqrt(headDim);
}
