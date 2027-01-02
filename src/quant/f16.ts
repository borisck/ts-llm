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

/**
 * IEEE-754 binary32 → binary16, round-to-nearest-even.
 * Inverse of `f16ToF32` for every finite / Inf half value.
 */
export function f32ToF16(value: number): number {
  F32.setFloat32(0, value, true);
  const bits = F32.getUint32(0, true);
  const sign = (bits >>> 16) & 0x8000;
  const exp = (bits >>> 23) & 0xff;
  const frac = bits & 0x7fffff;

  if (exp === 0xff) {
    if (frac === 0) return sign | 0x7c00;
    return sign | 0x7e00 | (frac >>> 13);
  }

  const e = exp - 127 + 15;
  if (e >= 0x1f) return sign | 0x7c00;

  if (e <= 0) {
    if (e < -10 || exp === 0) return sign;
    const mantissa = (frac | 0x800000) >>> (1 - e);
    let half = mantissa >>> 13;
    if (mantissa & 0x1000) half += 1;
    return sign | half;
  }

  let half = (e << 10) | (frac >>> 13);
  const roundBits = frac & 0x1fff;
  if (roundBits > 0x1000 || (roundBits === 0x1000 && (half & 1) !== 0)) {
    half += 1;
  }
  return sign | half;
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
