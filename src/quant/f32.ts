/** Copy little-endian f32 bytes into a Float32Array. */

export function copyF32(src: Uint8Array, out: Float32Array): void {
  const n = out.length;
  if (src.byteLength < n * 4) {
    throw new Error(`f32 src is ${src.byteLength} bytes, need ${n * 4}`);
  }
  const view = new DataView(src.buffer, src.byteOffset, src.byteLength);
  for (let i = 0; i < n; i++) {
    out[i] = view.getFloat32(i * 4, true);
  }
}
