import assert from "node:assert/strict";
import { test } from "node:test";

import { mulberry32, sample, sampleCategorical, type Rng } from "../src/sample.ts";

const boom: Rng = () => {
  throw new Error("rng must not be called");
};

test("mulberry32 is deterministic and stays in [0, 1)", () => {
  const a = mulberry32(0);
  const b = mulberry32(0);
  const first = [a(), a(), a(), a(), a()];
  const again = [b(), b(), b(), b(), b()];
  assert.deepEqual(first, again);
  for (const u of first) {
    assert.ok(u >= 0 && u < 1, `${u}`);
  }
  assert.deepEqual(
    first.map((u) => u.toFixed(10)),
    ["0.2664292087", "0.0003297457", "0.2232720274", "0.1462021479", "0.4673278229"],
  );

  const other = mulberry32(1)();
  assert.notEqual(other, first[0]);
});

test("mulberry32 rejects a non-integer seed", () => {
  assert.throws(() => mulberry32(1.5), /seed/);
  assert.throws(() => mulberry32(NaN), /seed/);
});

test("sample temp 0 is argmax and does not call rng", () => {
  const x = Float32Array.from([1, 5, 5, 3]);
  assert.equal(sample(x, boom), 1);
  assert.equal(sample(x, boom, { temp: 0, topK: 1 }), 1);
});

test("sample top-k 1 at temp > 0 is still the max", () => {
  const x = Float32Array.from([1, 3, 2, 0]);
  assert.equal(sample(x, () => 0.999, { temp: 1, topK: 1 }), 1);
  assert.equal(sample(x, () => 0, { temp: 0.8, topK: 1 }), 1);
});

test("sample inverse-CDF on uniform logits", () => {
  const x = Float32Array.from([0, 0, 0, 0]);
  assert.equal(sample(x, () => 0, { temp: 1 }), 0);
  assert.equal(sample(x, () => 0.25, { temp: 1 }), 1);
  assert.equal(sample(x, () => 0.5, { temp: 1 }), 2);
  assert.equal(sample(x, () => 0.999, { temp: 1 }), 3);
});

test("sample top-k drops tokens outside the k highest", () => {
  const x = Float32Array.from([10, 0, 9]);
  // softmax([10, 9]) ≈ [0.731, 0.269]; never id 1
  const seen = new Set<number>();
  for (const u of [0, 0.5, 0.8, 0.999]) {
    seen.add(sample(x, () => u, { temp: 1, topK: 2 }));
  }
  assert.deepEqual([...seen].sort((a, b) => a - b), [0, 2]);
  assert.equal(sample(x, () => 0, { temp: 1, topK: 2 }), 0);
  assert.equal(sample(x, () => 0.8, { temp: 1, topK: 2 }), 2);
});

test("sample does not mutate logits", () => {
  const x = Float32Array.from([1, 2, 3]);
  sample(x, () => 0.5, { temp: 1 });
  assert.deepEqual([...x], [1, 2, 3]);
});

test("sample same seed is repeatable; topK 0 uses the full vocab", () => {
  const x = Float32Array.from([1.1, 0.4, 0.9, 0.2, 0.7]);
  const a = mulberry32(42);
  const b = mulberry32(42);
  const idsA = [sample(x, a, { temp: 0.9 }), sample(x, a, { temp: 0.9, topK: 0 })];
  const idsB = [sample(x, b, { temp: 0.9 }), sample(x, b, { temp: 0.9, topK: 0 })];
  assert.deepEqual(idsA, idsB);
});

test("sampleCategorical falls through float tail to last positive mass", () => {
  const probs = Float32Array.from([0.4, 0.6]);
  assert.equal(sampleCategorical(probs, () => 0.999999999999), 1);
});

test("sample rejects bad temp / topK / empty logits", () => {
  const x = Float32Array.from([1, 2]);
  assert.throws(() => sample(x, () => 0, { temp: -1 }), /temp/);
  assert.throws(() => sample(x, () => 0, { topK: 1.5 }), /topK/);
  assert.throws(() => sample(new Float32Array(0), () => 0, { temp: 1 }), /empty/);
});
