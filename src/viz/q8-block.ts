/**
 * Scene Q: one Q8_0 block. The packed fixture matches `tests/quant.test.ts`.
 * Quantize step-into uses a synthetic 32-float row and the real kernels.
 */

import { f16ToF32, f32ToF16 } from "../quant/f16.ts";
import {
  BLOCK_Q8_0_BYTES,
  dequantRowQ8_0,
  QK8_0,
  quantizeRowQ8_0,
  roundf,
} from "../quant/q8_0.ts";

export const Q8_FIXTURE_SCALE_BITS = 0x3c00;
export const Q8_FIXTURE_QS = Int8Array.from({ length: QK8_0 }, (_, i) => i - 16);

/** 32 sine weights so reconstruction error is visible. */
export function q8SynthRow(): Float32Array {
  return Float32Array.from({ length: QK8_0 }, (_, i) => Math.sin(i + 1));
}

export function packQ8Fixture(scaleBits = Q8_FIXTURE_SCALE_BITS, qs: ArrayLike<number> = Q8_FIXTURE_QS): Uint8Array {
  if (qs.length !== QK8_0) throw new Error(`Q8 fixture qs length ${qs.length} != ${QK8_0}`);
  const bytes = new Uint8Array(BLOCK_Q8_0_BYTES);
  const view = new DataView(bytes.buffer);
  view.setUint16(0, scaleBits, true);
  for (let i = 0; i < QK8_0; i++) view.setInt8(2 + i, qs[i] ?? 0);
  return bytes;
}

export type Q8Op = "packed" | "dequant" | "floats" | "amax" | "scale" | "roundf" | "reconstruct" | "error";

export type Q8Event = {
  t: number;
  scope: "quant";
  op: Q8Op;
  pos: number;
  token: number;
  note?: string;
  tensors: Record<string, { name: string; shape: number[]; data: number[]; min: number; max: number }>;
  packed?: number[];
  d?: number;
  dBits?: number;
  qs?: number[];
  y?: number[];
  x?: number[];
  amax?: number;
  err?: number[];
};

export type Q8Trace = {
  fixtureY: number[];
  fixtureD: number;
  events: Q8Event[];
};

function stats(name: string, data: ArrayLike<number>) {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = data[i] ?? 0;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (data.length === 0) {
    min = 0;
    max = 0;
  }
  return { name, shape: [data.length], data: Array.from(data), min, max };
}

export function runQ8Trace(x: ArrayLike<number> = q8SynthRow()): Q8Trace {
  if (x.length !== QK8_0) {
    throw new Error(`Q8 scene wants ${QK8_0} floats, got ${x.length}`);
  }
  const packedFix = packQ8Fixture();
  const yFix = new Float32Array(QK8_0);
  dequantRowQ8_0(packedFix, QK8_0, yFix);
  const dFix = f16ToF32(Q8_FIXTURE_SCALE_BITS);

  const src = Float32Array.from(x);
  let amax = 0;
  for (let i = 0; i < QK8_0; i++) {
    const v = Math.abs(src[i] ?? 0);
    if (v > amax) amax = v;
  }
  const d = amax / 127;
  const dBits = f32ToF16(d);
  const dStored = f16ToF32(dBits);
  const id = dStored === 0 ? 0 : 1 / dStored;
  const qs: number[] = [];
  for (let i = 0; i < QK8_0; i++) qs.push(roundf((src[i] ?? 0) * id));

  const packed = new Uint8Array(BLOCK_Q8_0_BYTES);
  quantizeRowQ8_0(src, QK8_0, packed);
  const y = new Float32Array(QK8_0);
  dequantRowQ8_0(packed, QK8_0, y);
  const err = Float32Array.from({ length: QK8_0 }, (_, i) => (src[i] ?? 0) - (y[i] ?? 0));

  const events: Q8Event[] = [];
  const push = (e: Omit<Q8Event, "t" | "scope" | "pos" | "token">): void => {
    events.push({ t: events.length, scope: "quant", pos: 0, token: 0, ...e });
  };

  push({
    op: "packed",
    note: `block_q8_0  ${BLOCK_Q8_0_BYTES} bytes  f16 scale + 32 int8  fixture d bits 0x${Q8_FIXTURE_SCALE_BITS.toString(16)}`,
    tensors: { packed: stats("packed", packedFix) },
    packed: Array.from(packedFix),
    dBits: Q8_FIXTURE_SCALE_BITS,
    d: dFix,
    qs: Array.from(Q8_FIXTURE_QS),
  });

  push({
    op: "dequant",
    note: "y[j] = qs[j] * d   fixture d = 1  qs[i] = i − 16",
    tensors: { y: stats("y", yFix) },
    d: dFix,
    dBits: Q8_FIXTURE_SCALE_BITS,
    qs: Array.from(Q8_FIXTURE_QS),
    y: Array.from(yFix),
  });

  push({
    op: "floats",
    note: "synthetic 32-wide row  quantize_row_q8_0",
    tensors: { x: stats("x", src) },
    x: Array.from(src),
  });

  push({
    op: "amax",
    note: `amax = ${amax}  d = amax / 127`,
    tensors: { x: stats("x", src) },
    x: Array.from(src),
    amax,
    d,
  });

  push({
    op: "scale",
    note: `d stored as f16 (round-to-nearest-even)  bits 0x${dBits.toString(16)}  f16ToF32 = ${dStored}`,
    tensors: { x: stats("x", src) },
    x: Array.from(src),
    amax,
    d: dStored,
    dBits,
  });

  push({
    op: "roundf",
    note: "qs[j] = roundf(x[j] / d)  halfway away from zero, not Math.round",
    tensors: { qs: stats("qs", qs) },
    x: Array.from(src),
    qs,
    d: dStored,
    dBits,
  });

  push({
    op: "reconstruct",
    note: "y[j] = qs[j] * d   same kernel as dequantRowQ8_0",
    tensors: { y: stats("y", y) },
    y: Array.from(y),
    qs,
    d: dStored,
  });

  push({
    op: "error",
    note: "x − y  Q8_0 is lossy; identity is tokens, not bit-identical logits",
    tensors: { err: stats("err", err) },
    x: Array.from(src),
    y: Array.from(y),
    err: Array.from(err),
  });

  return {
    fixtureY: Array.from(yFix),
    fixtureD: dFix,
    events,
  };
}
