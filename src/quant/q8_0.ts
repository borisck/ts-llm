/**
 * Q8_0: 32 int8 weights + one fp16 scale per block.
 * ggml: `y[j] = qs[j] * GGML_FP16_TO_FP32(d)`
 */

import { f16ToF32 } from "./f16.ts";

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
