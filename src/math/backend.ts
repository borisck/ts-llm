/**
 * Hot kernels. Later backends (Q8 GEMV, WASM, WebGPU) implement this
 * without touching the transformer.
 *
 * `gemv` is ggml `mul_mat` on a vector: `y = A x` with `A` row-major
 * `[rows, cols]`. A GGUF weight listed `{n_embd, n_out}` (innermost first)
 * is that layout: `rows = n_out`, `cols = n_embd`.
 *
 * `A` is either dequantized f32 or packed Q8_0 (`Q8Matrix`). Naive f32
 * load produces `Float32Array`; `--backend q8` keeps Q8_0 bytes.
 */
export type Q8Matrix = {
  readonly kind: "q8_0";
  readonly rows: number;
  readonly cols: number;
  readonly data: Uint8Array;
};

export type GemvMatrix = Float32Array | Q8Matrix;

export function isQ8Matrix(A: GemvMatrix): A is Q8Matrix {
  return !(A instanceof Float32Array) && A.kind === "q8_0";
}

export type MathBackend = {
  gemv(A: GemvMatrix, rows: number, cols: number, x: Float32Array, y: Float32Array): void;
  rmsNorm(x: Float32Array, weight: Float32Array, eps: number, out: Float32Array): void;
  siluInPlace(x: Float32Array): void;
  softmaxInPlace(x: Float32Array): void;
  /** In-place NeoX RoPE: pair dim `i` with `i + headDim/2`. */
  ropeNeoX(qOrK: Float32Array, nHeads: number, headDim: number, pos: number, theta: number): void;
};

export function attentionScale(headDim: number): number {
  return 1 / Math.sqrt(headDim);
}
