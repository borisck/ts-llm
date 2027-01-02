/**
 * Q8_0 GEMV backends. Row-wise dequant is the same math as naive f32
 * (dequant a row, then dot). q8dot quantizes `x` and uses integer vec_dot.
 */

import { dequantRowQ8_0, q8_0RowBytes, quantizeRowQ8_0, vecDotQ8_0 } from "../quant/q8_0.ts";
import { isQ8Matrix, type MathBackend } from "./backend.ts";
import { gemv as gemvF32, rmsNorm, ropeNeoX, siluInPlace, softmaxInPlace } from "./naive.ts";

function requireLen(name: string, buf: Float32Array, n: number): void {
  if (buf.length !== n) {
    throw new Error(`${name} length ${buf.length} != ${n}`);
  }
}

/**
 * Dequant one Q8_0 weight row into `scratch`, then dot with `x`.
 * Same arithmetic as dequant-the-whole-matrix then `gemv`.
 */
export function gemvQ8RowWise(
  packed: Uint8Array,
  rows: number,
  cols: number,
  x: Float32Array,
  y: Float32Array,
  scratch: Float32Array,
): void {
  requireLen("x", x, cols);
  requireLen("y", y, rows);
  if (scratch.length < cols) {
    throw new Error(`Q8 GEMV scratch length ${scratch.length} < cols ${cols}`);
  }
  const rowBytes = q8_0RowBytes(cols);
  const need = rows * rowBytes;
  if (packed.byteLength < need) {
    throw new Error(`Q8_0 GEMV packed is ${packed.byteLength} bytes, need ${need}`);
  }

  for (let r = 0; r < rows; r++) {
    dequantRowQ8_0(packed.subarray(r * rowBytes, r * rowBytes + rowBytes), cols, scratch);
    let sum = 0;
    for (let c = 0; c < cols; c++) {
      sum += (scratch[c] ?? 0) * (x[c] ?? 0);
    }
    y[r] = sum;
  }
}

/**
 * Quantize `x` once, then integer `vec_dot` per weight row (ggml Q8_0 CPU).
 */
export function gemvQ8Dot(
  packed: Uint8Array,
  rows: number,
  cols: number,
  x: Float32Array,
  y: Float32Array,
  xQ8: Uint8Array,
): void {
  requireLen("x", x, cols);
  requireLen("y", y, rows);
  const rowBytes = q8_0RowBytes(cols);
  const need = rows * rowBytes;
  if (packed.byteLength < need) {
    throw new Error(`Q8_0 GEMV packed is ${packed.byteLength} bytes, need ${need}`);
  }
  if (xQ8.byteLength < rowBytes) {
    throw new Error(`Q8_0 x scratch is ${xQ8.byteLength} bytes, need ${rowBytes}`);
  }

  quantizeRowQ8_0(x, cols, xQ8);
  for (let r = 0; r < rows; r++) {
    y[r] = vecDotQ8_0(packed.subarray(r * rowBytes, r * rowBytes + rowBytes), xQ8, cols);
  }
}

export function createQ8GemvBackend(): MathBackend {
  let scratch = new Float32Array(0);
  return {
    gemv(A, rows, cols, x, y) {
      if (!isQ8Matrix(A)) {
        gemvF32(A, rows, cols, x, y);
        return;
      }
      if (A.rows !== rows || A.cols !== cols) {
        throw new Error(`Q8 GEMV shape [${A.rows}, ${A.cols}] != [${rows}, ${cols}]`);
      }
      if (scratch.length < cols) scratch = new Float32Array(cols);
      gemvQ8RowWise(A.data, rows, cols, x, y, scratch);
    },
    rmsNorm,
    siluInPlace,
    softmaxInPlace,
    ropeNeoX,
  };
}

export function createQ8DotBackend(): MathBackend {
  let xQ8 = new Uint8Array(0);
  return {
    gemv(A, rows, cols, x, y) {
      if (!isQ8Matrix(A)) {
        gemvF32(A, rows, cols, x, y);
        return;
      }
      if (A.rows !== rows || A.cols !== cols) {
        throw new Error(`Q8 GEMV shape [${A.rows}, ${A.cols}] != [${rows}, ${cols}]`);
      }
      const need = q8_0RowBytes(cols);
      if (xQ8.byteLength < need) xQ8 = new Uint8Array(need);
      gemvQ8Dot(A.data, rows, cols, x, y, xQ8);
    },
    rmsNorm,
    siluInPlace,
    softmaxInPlace,
    ropeNeoX,
  };
}

/** Row-wise Q8_0 GEMV. Same tokens as naive f32; weights stay packed. */
export const q8GemvBackend: MathBackend = createQ8GemvBackend();

/** ggml-style Q8_0×Q8_0 vec_dot. Not the greedy-identity path. */
export const q8DotBackend: MathBackend = createQ8DotBackend();
