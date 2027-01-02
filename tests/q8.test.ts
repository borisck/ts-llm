import assert from "node:assert/strict";
import { test } from "node:test";

import { wasmBackend } from "../src/backend/wasm.ts";
import type { Q8Matrix } from "../src/math/backend.ts";
import { gemv, naiveBackend } from "../src/math/naive.ts";
import { createQ8DotBackend, createQ8GemvBackend, gemvQ8Dot, gemvQ8RowWise } from "../src/math/q8.ts";
import { f16ToF32, f32ToF16 } from "../src/quant/f16.ts";
import {
  BLOCK_Q8_0_BYTES,
  dequantRowQ8_0,
  q8_0RowBytes,
  quantizeRowQ8_0,
  vecDotQ8_0,
} from "../src/quant/q8_0.ts";
import { copyWeightRow } from "../src/model/weights.ts";

function close(a: number, b: number, eps = 1e-6): void {
  assert.ok(Math.abs(a - b) <= eps, `${a} vs ${b} (eps ${eps})`);
}

function closeArr(actual: ArrayLike<number>, expected: ArrayLike<number>, eps = 1e-6): void {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < expected.length; i++) {
    close(actual[i] ?? NaN, expected[i] ?? NaN, eps);
  }
}

test("f32ToF16 is the inverse of f16ToF32 for every non-NaN half", () => {
  for (let h = 0; h < 65536; h++) {
    const f = f16ToF32(h);
    if (Number.isNaN(f)) continue;
    assert.equal(f32ToF16(f), h, `bits 0x${h.toString(16)}`);
  }
});

test("quantizeRowQ8_0 then dequant stays within one block scale", () => {
  const x = new Float32Array(64);
  for (let i = 0; i < 64; i++) x[i] = (i - 32) * 0.25;
  const packed = new Uint8Array(q8_0RowBytes(64));
  quantizeRowQ8_0(x, 64, packed);
  const out = new Float32Array(64);
  dequantRowQ8_0(packed, 64, out);
  const view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
  for (let i = 0; i < 64; i++) {
    const got = out[i] ?? NaN;
    const want = x[i] ?? NaN;
    const d = f16ToF32(view.getUint16(Math.floor(i / 32) * BLOCK_Q8_0_BYTES, true));
    assert.ok(Number.isFinite(got));
    assert.ok(Math.abs(got - want) <= d + 1e-6, `${got} vs ${want} at ${i} (d=${d})`);
  }

  const zeros = new Float32Array(32);
  const zPacked = new Uint8Array(BLOCK_Q8_0_BYTES);
  quantizeRowQ8_0(zeros, 32, zPacked);
  dequantRowQ8_0(zPacked, 32, out);
  for (let i = 0; i < 32; i++) assert.equal(out[i], 0);
});

test("vecDotQ8_0 matches dequant-then-dot on one block", () => {
  const a = Float32Array.from({ length: 32 }, (_, i) => Math.sin(i + 1));
  const b = Float32Array.from({ length: 32 }, (_, i) => Math.cos(i + 2));
  const pa = new Uint8Array(BLOCK_Q8_0_BYTES);
  const pb = new Uint8Array(BLOCK_Q8_0_BYTES);
  quantizeRowQ8_0(a, 32, pa);
  quantizeRowQ8_0(b, 32, pb);

  const da = new Float32Array(32);
  const db = new Float32Array(32);
  dequantRowQ8_0(pa, 32, da);
  dequantRowQ8_0(pb, 32, db);
  let want = 0;
  for (let i = 0; i < 32; i++) want += (da[i] ?? 0) * (db[i] ?? 0);

  // Integer vec_dot uses (sum qs_a*qs_b) * d_a * d_b, which equals the
  // dequant-then-dot only if d is applied after the integer sum (same as ggml).
  close(vecDotQ8_0(pa, pb, 32), want, 1e-5);
});

function sineMatrix(rows: number, cols: number): Float32Array {
  const A = new Float32Array(rows * cols);
  for (let i = 0; i < A.length; i++) A[i] = Math.fround(0.15 * Math.sin(i + 1));
  return A;
}

function packQ8Matrix(A: Float32Array, rows: number, cols: number): Q8Matrix {
  const rowBytes = q8_0RowBytes(cols);
  const data = new Uint8Array(rows * rowBytes);
  for (let r = 0; r < rows; r++) {
    quantizeRowQ8_0(A.subarray(r * cols, r * cols + cols), cols, data.subarray(r * rowBytes, r * rowBytes + rowBytes));
  }
  return { kind: "q8_0", rows, cols, data };
}

test("row-wise Q8_0 GEMV matches dequant-then-gemv", () => {
  const rows = 4;
  const cols = 64;
  const Af = sineMatrix(rows, cols);
  const packed = packQ8Matrix(Af, rows, cols);
  const Ad = new Float32Array(rows * cols);
  dequantRowQ8_0(packed.data, rows * cols, Ad);

  const x = Float32Array.from({ length: cols }, (_, i) => Math.fround(0.1 * (i - 20)));
  const yQ = new Float32Array(rows);
  const yF = new Float32Array(rows);
  gemv(Ad, rows, cols, x, yF);
  gemvQ8RowWise(packed.data, rows, cols, x, yQ, new Float32Array(cols));
  closeArr(yQ, yF, 0);

  const yB = new Float32Array(rows);
  createQ8GemvBackend().gemv(packed, rows, cols, x, yB);
  closeArr(yB, yF, 0);
});

test("q8 GEMV backend falls back to f32 weights", () => {
  const A = Float32Array.from([1, 2, 3, 4, 5, 6]);
  const x = Float32Array.from([1, 0, -1]);
  const y = new Float32Array(2);
  createQ8GemvBackend().gemv(A, 2, 3, x, y);
  closeArr(y, [-2, -2]);
});

test("naive backend rejects packed Q8_0 weights", () => {
  const packed = packQ8Matrix(sineMatrix(1, 32), 1, 32);
  assert.throws(
    () => naiveBackend.gemv(packed, 1, 32, new Float32Array(32), new Float32Array(1)),
    /q8/i,
  );
});

test("q8dot GEMV is finite and near dequant-then-gemv", () => {
  const rows = 3;
  const cols = 32;
  const Af = sineMatrix(rows, cols);
  const packed = packQ8Matrix(Af, rows, cols);
  const Ad = new Float32Array(rows * cols);
  dequantRowQ8_0(packed.data, rows * cols, Ad);
  const x = Float32Array.from({ length: cols }, (_, i) => Math.fround(Math.sin(i)));
  const yF = new Float32Array(rows);
  const yD = new Float32Array(rows);
  gemv(Ad, rows, cols, x, yF);
  gemvQ8Dot(packed.data, rows, cols, x, yD, new Uint8Array(q8_0RowBytes(cols)));
  for (const v of yD) assert.ok(Number.isFinite(v));
  // Activation quant is extra error; stay in the same ballpark, not bit-identical.
  for (let i = 0; i < rows; i++) {
    const a = yD[i] ?? NaN;
    const b = yF[i] ?? NaN;
    assert.ok(Math.abs(a - b) < 0.05 + 0.05 * Math.abs(b), `${a} vs ${b}`);
  }
  const yB = new Float32Array(rows);
  createQ8DotBackend().gemv(packed, rows, cols, x, yB);
  closeArr(yB, yD, 0);
});

test("copyWeightRow dequants a Q8_0 embedding row", () => {
  const cols = 32;
  const Af = sineMatrix(2, cols);
  const packed = packQ8Matrix(Af, 2, cols);
  const out = new Float32Array(cols);
  copyWeightRow(packed, 1, cols, out);
  const row = new Float32Array(cols);
  dequantRowQ8_0(packed.data.subarray(q8_0RowBytes(cols)), cols, row);
  closeArr(out, row, 0);

  const f32 = sineMatrix(2, cols);
  copyWeightRow(f32, 1, cols, out);
  closeArr(out, f32.subarray(cols, 2 * cols), 0);
});

test("wasm backend stub implements MathBackend and throws", () => {
  const A = new Float32Array(4);
  const x = new Float32Array(2);
  const y = new Float32Array(2);
  assert.throws(() => wasmBackend.gemv(A, 2, 2, x, y), /not implemented/);
  assert.throws(() => wasmBackend.rmsNorm(x, x, 1e-6, y), /not implemented/);
  assert.throws(() => wasmBackend.siluInPlace(x), /not implemented/);
  assert.throws(() => wasmBackend.softmaxInPlace(x), /not implemented/);
  assert.throws(() => wasmBackend.ropeNeoX(x, 1, 2, 0, 10_000), /not implemented/);
});
