/**
 * Q8_0: 32 int8 weights + one fp16 scale per block.
 * ggml: `y[j] = qs[j] * GGML_FP16_TO_FP32(d)`
 */

import { f16ToF32, f32ToF16 } from "./f16.ts";

export const QK8_0 = 32;
export const BLOCK_Q8_0_BYTES = 34; // sizeof(ggml_half) + QK8_0

export function q8_0RowBytes(n: number): number {
  if (n % QK8_0 !== 0) {
    throw new Error(`Q8_0 length ${n} is not a multiple of ${QK8_0}`);
  }
  return (n / QK8_0) * BLOCK_Q8_0_BYTES;
}

/**
 * Dequantize `n` Q8_0 weights from packed `block_q8_0` bytes into `out`.
 * `n` must be a multiple of 32.
 */
export function dequantRowQ8_0(src: Uint8Array, n: number, out: Float32Array): void {
  if (n % QK8_0 !== 0) {
    throw new Error(`Q8_0 length ${n} is not a multiple of ${QK8_0}`);
  }
  if (out.length < n) {
    throw new Error(`out length ${out.length} < ${n}`);
  }
  const nb = n / QK8_0;
  const need = nb * BLOCK_Q8_0_BYTES;
  if (src.byteLength < need) {
    throw new Error(`Q8_0 src is ${src.byteLength} bytes, need ${need} for ${n} weights`);
  }

  const view = new DataView(src.buffer, src.byteOffset, src.byteLength);
  for (let i = 0; i < nb; i++) {
    const off = i * BLOCK_Q8_0_BYTES;
    const d = f16ToF32(view.getUint16(off, true));
    const base = i * QK8_0;
    for (let j = 0; j < QK8_0; j++) {
      out[base + j] = view.getInt8(off + 2 + j) * d;
    }
  }
}

/** C `roundf`: nearest, halfway away from zero. JS `Math.round` is halfway toward +∞. */
export function roundf(x: number): number {
  return Math.sign(x) * Math.round(Math.abs(x));
}

/**
 * ggml `quantize_row_q8_0`: 32 weights share `d = amax / 127` stored as f16.
 * `n` must be a multiple of 32. `out` must hold `q8_0RowBytes(n)` bytes.
 */
export function quantizeRowQ8_0(x: Float32Array, n: number, out: Uint8Array): void {
  if (n % QK8_0 !== 0) {
    throw new Error(`Q8_0 length ${n} is not a multiple of ${QK8_0}`);
  }
  if (x.length < n) {
    throw new Error(`x length ${x.length} < ${n}`);
  }
  const nb = n / QK8_0;
  const need = nb * BLOCK_Q8_0_BYTES;
  if (out.byteLength < need) {
    throw new Error(`Q8_0 out is ${out.byteLength} bytes, need ${need} for ${n} weights`);
  }

  const view = new DataView(out.buffer, out.byteOffset, out.byteLength);
  for (let i = 0; i < nb; i++) {
    const base = i * QK8_0;
    let amax = 0;
    for (let j = 0; j < QK8_0; j++) {
      const v = Math.abs(x[base + j] ?? 0);
      if (v > amax) amax = v;
    }
    const d = amax / 127;
    const id = d === 0 ? 0 : 1 / d;
    const off = i * BLOCK_Q8_0_BYTES;
    view.setUint16(off, f32ToF16(d), true);
    for (let j = 0; j < QK8_0; j++) {
      view.setInt8(off + 2 + j, roundf((x[base + j] ?? 0) * id));
    }
  }
}

/**
 * ggml `ggml_vec_dot_q8_0_q8_0` on `n` weights (multiple of 32).
 * `sum_i d_a * d_b * Σ_j qs_a[j] * qs_b[j]`.
 */
export function vecDotQ8_0(a: Uint8Array, b: Uint8Array, n: number): number {
  if (n % QK8_0 !== 0) {
    throw new Error(`Q8_0 length ${n} is not a multiple of ${QK8_0}`);
  }
  const nb = n / QK8_0;
  const need = nb * BLOCK_Q8_0_BYTES;
  if (a.byteLength < need || b.byteLength < need) {
    throw new Error(`Q8_0 vec_dot needs ${need} bytes, got a=${a.byteLength} b=${b.byteLength}`);
  }

  const va = new DataView(a.buffer, a.byteOffset, a.byteLength);
  const vb = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let sum = 0;
  for (let i = 0; i < nb; i++) {
    const off = i * BLOCK_Q8_0_BYTES;
    const da = f16ToF32(va.getUint16(off, true));
    const db = f16ToF32(vb.getUint16(off, true));
    let sumi = 0;
    for (let j = 0; j < QK8_0; j++) {
      sumi += va.getInt8(off + 2 + j) * vb.getInt8(off + 2 + j);
    }
    sum += sumi * da * db;
  }
  return sum;
}
