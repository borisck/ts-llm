import assert from "node:assert/strict";
import { test } from "node:test";

import { attentionScale } from "../src/math/backend.ts";
import { gemv, rmsNorm, ropeNeoX, siluInPlace, softmaxInPlace } from "../src/math/naive.ts";

function close(a: number, b: number, eps = 1e-6): void {
  assert.ok(Math.abs(a - b) <= eps, `${a} vs ${b} (eps ${eps})`);
}

function closeArr(actual: ArrayLike<number>, expected: ArrayLike<number>, eps = 1e-6): void {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < expected.length; i++) {
    close(actual[i] ?? NaN, expected[i] ?? NaN, eps);
  }
}

test("gemv 4x3 row-major y = A x", () => {
  const A = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
  const x = Float32Array.from([1, 0, -1]);
  const y = new Float32Array(4);
  gemv(A, 4, 3, x, y);
  closeArr(y, [-2, -2, -2, -2]);

  gemv(A, 4, 3, Float32Array.from([1, 1, 1]), y);
  closeArr(y, [6, 15, 24, 33]);
});

test("RMSNorm eps=1e-6", () => {
  const x = Float32Array.from([3, 4]);
  const w = Float32Array.from([1, 1]);
  const out = new Float32Array(2);
  rmsNorm(x, w, 1e-6, out);
  const rms = Math.sqrt((9 + 16) / 2 + 1e-6);
  close(out[0] ?? NaN, 3 / rms);
  close(out[1] ?? NaN, 4 / rms);

  rmsNorm(x, Float32Array.from([2, 0.5]), 1e-6, out);
  close(out[0] ?? NaN, (3 / rms) * 2);
  close(out[1] ?? NaN, (4 / rms) * 0.5);
});

test("SiLU at 0, ±1, large |x|", () => {
  const x = Float32Array.from([0, 1, -1, 20, -20]);
  siluInPlace(x);
  close(x[0] ?? NaN, 0);
  close(x[1] ?? NaN, 1 / (1 + Math.exp(-1)));
  close(x[2] ?? NaN, -1 / (1 + Math.exp(1)));
  close(x[3] ?? NaN, 20 / (1 + Math.exp(-20)));
  close(x[4] ?? NaN, -20 / (1 + Math.exp(20)));
  assert.ok((x[3] ?? 0) > 19.9);
  assert.ok(Math.abs(x[4] ?? 1) < 1e-6);
});

test("softmax uniform, one-hot-ish, max-subtract", () => {
  const uniform = Float32Array.from([0, 0, 0, 0]);
  softmaxInPlace(uniform);
  closeArr(uniform, [0.25, 0.25, 0.25, 0.25]);

  const peaked = Float32Array.from([0, 10, 0]);
  softmaxInPlace(peaked);
  const s = peaked[0]! + peaked[1]! + peaked[2]!;
  close(s, 1);
  assert.ok((peaked[1] ?? 0) > 0.99);
  assert.ok((peaked[0] ?? 1) < 1e-4);

  const shifted = Float32Array.from([1000, 1001, 1000]);
  softmaxInPlace(shifted);
  close(shifted[0]! + shifted[1]! + shifted[2]!, 1);
  assert.ok((shifted[1] ?? 0) > (shifted[0] ?? 1));
  assert.ok(Number.isFinite(shifted[0] ?? NaN));
});

test("RoPE NeoX: pos=0 is identity, pos=1 matches half-pair formula", () => {
  const theta = 10_000;
  const headDim = 4;
  const x0 = Float32Array.from([1, 2, 3, 4]);
  ropeNeoX(x0, 1, headDim, 0, theta);
  closeArr(x0, [1, 2, 3, 4]);

  const x = Float32Array.from([1, 2, 3, 4]);
  ropeNeoX(x, 1, headDim, 1, theta);

  const c0 = Math.cos(1);
  const s0 = Math.sin(1);
  const c1 = Math.cos(1 / Math.sqrt(theta));
  const s1 = Math.sin(1 / Math.sqrt(theta));
  closeArr(x, [
    1 * c0 - 3 * s0,
    2 * c1 - 4 * s1,
    1 * s0 + 3 * c0,
    2 * s1 + 4 * c1,
  ]);

  // Interleaved pairing (2i, 2i+1) would rotate 1 with 2, not 1 with 3.
  const interleaved0 = 1 * c0 - 2 * s0;
  assert.ok(Math.abs((x[0] ?? 0) - interleaved0) > 0.1);
});

test("RoPE NeoX applies independently per head", () => {
  const theta = 10_000;
  const a = Float32Array.from([1, 2, 3, 4]);
  const b = Float32Array.from([5, 6, 7, 8]);
  ropeNeoX(a, 1, 4, 1, theta);
  ropeNeoX(b, 1, 4, 1, theta);
  const both = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
  ropeNeoX(both, 2, 4, 1, theta);
  closeArr(both.subarray(0, 4), a);
  closeArr(both.subarray(4, 8), b);
});

test("attention scale is 1/sqrt(128)", () => {
  close(attentionScale(128), 1 / Math.sqrt(128));
  close(attentionScale(4), 0.5);
});
