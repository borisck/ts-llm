/**
 * IEEE-754 binary16 → binary32. Same mapping as ggml `GGML_FP16_TO_FP32`.
 */

const F32 = new DataView(new ArrayBuffer(4));

export function f16ToF32(bits: number): number {
  const h = bits & 0xffff;
  const sign = (h & 0x8000) << 16;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x3ff;

  let f32bits: number;
  if (exp === 0) {
    if (frac === 0) {
      f32bits = sign;
    } else {
      let e = -1;
      let m = frac;
      do {
        m <<= 1;
        e++;
      } while ((m & 0x400) === 0);
      f32bits = sign | ((127 - 15 - e) << 23) | ((m & 0x3ff) << 13);
    }
  } else if (exp === 31) {
    f32bits = sign | 0x7f800000 | (frac << 13);
  } else {
    f32bits = sign | ((exp + (127 - 15)) << 23) | (frac << 13);
  }

  F32.setUint32(0, f32bits, true);
  return F32.getFloat32(0, true);
}

export function f16LeToF32(bytes: Uint8Array, byteOffset = 0): number {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return f16ToF32(view.getUint16(byteOffset, true));
}

/** Dequantize packed little-endian f16 weights into `out`. */
export function dequantF16(src: Uint8Array, out: Float32Array): void {
  const n = out.length;
  if (src.byteLength < n * 2) {
    throw new Error(`f16 src is ${src.byteLength} bytes, need ${n * 2}`);
  }
  const view = new DataView(src.buffer, src.byteOffset, src.byteLength);
  for (let i = 0; i < n; i++) {
    out[i] = f16ToF32(view.getUint16(i * 2, true));
  }
}
