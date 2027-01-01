/**
 * Dequantize a GGUF tensor payload into f32 in storage order.
 * GGUF dims are innermost-first, which is already the layout `gemv` wants.
 */

import { GgmlType, ggmlTypeName } from "../gguf/types.ts";
import { dequantF16 } from "./f16.ts";
import { copyF32 } from "./f32.ts";
import { dequantRowQ8_0 } from "./q8_0.ts";

export function dequantTensor(src: Uint8Array, type: number, n: number): Float32Array {
  const out = new Float32Array(n);
  switch (type) {
    case GgmlType.F32:
      copyF32(src, out);
      return out;
    case GgmlType.F16:
      dequantF16(src, out);
      return out;
    case GgmlType.Q8_0:
      dequantRowQ8_0(src, n, out);
      return out;
    default:
      throw new Error(`dequant of ${ggmlTypeName(type)} is not implemented (need F32, F16, or Q8_0)`);
  }
}
