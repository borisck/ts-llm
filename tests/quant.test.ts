import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { openGguf, requireTensor, readTensorSlice } from "../src/gguf/reader.ts";
import { GgmlType } from "../src/gguf/types.ts";
import { dequantTensor } from "../src/quant/dequant.ts";
import { dequantF16, f16ToF32, f32ToF16 } from "../src/quant/f16.ts";
import { copyF32 } from "../src/quant/f32.ts";
import { BLOCK_Q8_0_BYTES, QK8_0, dequantRowQ8_0, q8_0RowBytes } from "../src/quant/q8_0.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const defaultModel = path.join(here, "..", "models", "Qwen3-0.6B-Q8_0.gguf");
const modelPath = process.env.TS_LLM_MODEL ?? (fs.existsSync(defaultModel) ? defaultModel : undefined);

const dump = JSON.parse(
  fs.readFileSync(path.join(here, "fixtures", "qwen3-0.6b-q8_0-dequant.json"), "utf8"),
) as {
  output_norm: { first8: number[]; last8: number[] };
  token_embd: { row0_first16: number[]; row0_last8: number[]; row1_first8: number[] };
};

function blockQ8_0(scaleBits: number, qs: ArrayLike<number>): Uint8Array {
  assert.equal(qs.length, QK8_0);
  const bytes = new Uint8Array(BLOCK_Q8_0_BYTES);
  const view = new DataView(bytes.buffer);
  view.setUint16(0, scaleBits, true);
  for (let i = 0; i < QK8_0; i++) {
    const q = qs[i];
    assert.ok(q !== undefined);
    view.setInt8(2 + i, q);
  }
  return bytes;
}

function assertExact(actual: ArrayLike<number>, expected: number[], offset = 0): void {
  for (let i = 0; i < expected.length; i++) {
    const got = actual[offset + i];
    const want = expected[i];
    assert.ok(got !== undefined && want !== undefined);
    assert.equal(got, want, `index ${offset + i}: ${got} !== ${want}`);
  }
}

test("f16ToF32 known IEEE half values", () => {
  assert.equal(f16ToF32(0x0000), 0);
  assert.ok(Object.is(f16ToF32(0x8000), -0));
  assert.equal(f16ToF32(0x3c00), 1);
  assert.equal(f16ToF32(0x4000), 2);
  assert.equal(f16ToF32(0x3800), 0.5);
  assert.equal(f16ToF32(0x3e00), 1.5);
  assert.equal(f16ToF32(0xbc00), -1);
  assert.equal(f16ToF32(0x7c00), Infinity);
  assert.equal(f16ToF32(0xfc00), -Infinity);
  assert.ok(Number.isNaN(f16ToF32(0x7e00)));
  assert.equal(f16ToF32(0x0400), 2 ** -14);
  assert.equal(f16ToF32(0x0001), 2 ** -24);
  assert.equal(f16ToF32(0x7bff), 65504);
});

test("f32ToF16 known values", () => {
  assert.equal(f32ToF16(0), 0x0000);
  assert.equal(f32ToF16(-0), 0x8000);
  assert.equal(f32ToF16(1), 0x3c00);
  assert.equal(f32ToF16(2), 0x4000);
  assert.equal(f32ToF16(0.5), 0x3800);
  assert.equal(f32ToF16(1.5), 0x3e00);
  assert.equal(f32ToF16(-1), 0xbc00);
  assert.equal(f32ToF16(Infinity), 0x7c00);
  assert.equal(f32ToF16(-Infinity), 0xfc00);
  assert.equal(f32ToF16(65504), 0x7bff);
  assert.equal(f32ToF16(1e-8), 0x0000);
});

test("dequantRowQ8_0 is qs[i] * d per ggml block_q8_0", () => {
  const qs = new Int8Array(QK8_0);
  for (let i = 0; i < QK8_0; i++) qs[i] = i - 16;

  const out = new Float32Array(QK8_0);
  dequantRowQ8_0(blockQ8_0(0x3c00, qs), QK8_0, out);
  for (let i = 0; i < QK8_0; i++) {
    assert.equal(out[i], (qs[i] ?? 0) * 1);
  }

  dequantRowQ8_0(blockQ8_0(0x4000, qs), QK8_0, out);
  for (let i = 0; i < QK8_0; i++) {
    assert.equal(out[i], (qs[i] ?? 0) * 2);
  }

  dequantRowQ8_0(blockQ8_0(0xbc00, qs), QK8_0, out);
  for (let i = 0; i < QK8_0; i++) {
    assert.equal(out[i], (qs[i] ?? 0) * -1);
  }
});

test("dequantF16 and dequantTensor cover F16/F32/Q8_0", () => {
  const f16 = new Uint8Array([0x00, 0x3c, 0x00, 0xbc]); // 1, -1
  const out = new Float32Array(2);
  dequantF16(f16, out);
  assert.equal(out[0], 1);
  assert.equal(out[1], -1);
  assert.deepEqual([...dequantTensor(f16, GgmlType.F16, 2)], [1, -1]);

  const f32 = new Uint8Array(new Float32Array([2.5, -4]).buffer);
  assert.deepEqual([...dequantTensor(f32, GgmlType.F32, 2)], [2.5, -4]);

  const qs = Int8Array.from({ length: QK8_0 }, (_, i) => i - 16);
  const q8 = blockQ8_0(0x3c00, qs);
  const qOut = dequantTensor(q8, GgmlType.Q8_0, QK8_0);
  for (let i = 0; i < QK8_0; i++) assert.equal(qOut[i], (qs[i] ?? 0) * 1);

  assert.throws(() => dequantTensor(new Uint8Array(1), GgmlType.Q4_K, 1), /Q4_K/);
});

test("dequantRowQ8_0 walks multiple blocks", () => {
  const qs0 = Int8Array.from({ length: 32 }, (_, i) => i);
  const qs1 = Int8Array.from({ length: 32 }, (_, i) => -i);
  const src = new Uint8Array(BLOCK_Q8_0_BYTES * 2);
  src.set(blockQ8_0(0x3c00, qs0), 0);
  src.set(blockQ8_0(0x3800, qs1), BLOCK_Q8_0_BYTES);

  const out = new Float32Array(64);
  dequantRowQ8_0(src, 64, out);
  assert.equal(out[0], 0);
  assert.equal(out[31], 31);
  assert.equal(out[32], 0);
  assert.equal(out[33], -0.5);
  assert.equal(out[63], -15.5);
});

test("packed Qwen3 GGUF: output_norm F32 and token_embd Q8_0 row", { skip: modelPath === undefined }, () => {
  assert.ok(modelPath);
  const gguf = openGguf(modelPath);

  const normInfo = requireTensor(gguf, "output_norm.weight");
  assert.equal(normInfo.type, GgmlType.F32);
  assert.deepEqual(normInfo.shape, [1024]);
  const norm = new Float32Array(1024);
  copyF32(readTensorSlice(gguf, "output_norm.weight", 0, 1024 * 4), norm);
  assertExact(norm, dump.output_norm.first8);
  assertExact(norm, dump.output_norm.last8, 1024 - 8);

  const embd = requireTensor(gguf, "token_embd.weight");
  assert.equal(embd.type, GgmlType.Q8_0);
  // GGUF dims are innermost-first: [n_embd, n_vocab]. One token is 1024 contiguous weights.
  assert.deepEqual(embd.shape, [1024, 151936]);
  const nEmbd = 1024;
  const rowBytes = q8_0RowBytes(nEmbd);
  assert.equal(rowBytes, 1088);

  const row0 = new Float32Array(nEmbd);
  dequantRowQ8_0(readTensorSlice(gguf, "token_embd.weight", 0, rowBytes), nEmbd, row0);
  assertExact(row0, dump.token_embd.row0_first16);
  assertExact(row0, dump.token_embd.row0_last8, nEmbd - 8);

  const row1 = new Float32Array(nEmbd);
  dequantRowQ8_0(readTensorSlice(gguf, "token_embd.weight", rowBytes, rowBytes), nEmbd, row1);
  assertExact(row1, dump.token_embd.row1_first8);
  assert.notEqual(row1[0], row0[0]);
});
