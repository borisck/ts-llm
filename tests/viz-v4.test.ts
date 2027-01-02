import assert from "node:assert/strict";
import { test } from "node:test";

import { GOLDEN_LOGITS, TINY_TOKENS } from "../src/viz/tiny.ts";
import {
  findEvent,
  lastLogits,
  maxAbsDiff,
  qkNormSkipped,
  runTrapTrace,
} from "../src/viz/traps.ts";

const GOLDEN = [...TINY_TOKENS];

test("Scene X: no traps match GOLDEN_LOGITS and keep head_dim 8", () => {
  const t = runTrapTrace(GOLDEN);
  assert.equal(maxAbsDiff(lastLogits(t.healthy), GOLDEN_LOGITS), 0);
  assert.equal(maxAbsDiff(lastLogits(t.mutated), GOLDEN_LOGITS), 0);
  assert.equal(t.logitsDiff, 0);
  assert.equal(t.goldenDiff, 0);
  assert.deepEqual(t.qHealthyShape, [2, 8]);
  assert.deepEqual(t.qMutatedShape, [2, 8]);
  assert.equal(t.trueHeadDim, 8);
  assert.equal(t.fakeHeadDim, 16);
});

test("Scene X: interleaved RoPE at pos=1 moves logits; at pos=0 it does not", () => {
  const t = runTrapTrace(GOLDEN, { interleavedRope: true });
  assert.ok(t.pos0RopeDiff <= 1e-5, `pos=0 RoPE should be identity, L∞ ${t.pos0RopeDiff}`);
  assert.equal(t.pos0RopeDiff, 0);
  assert.ok(t.pos1RopeDiff > 1e-4, `pos=1 interleaved should move logits, L∞ ${t.pos1RopeDiff}`);
  assert.ok(t.logitsDiff > 1e-4);
  assert.ok(t.goldenDiff > 1e-4);
  assert.equal(t.logitsDiff, t.pos1RopeDiff);

  const pos0 = runTrapTrace([3], { interleavedRope: true });
  assert.equal(pos0.logitsDiff, 0);
  assert.equal(maxAbsDiff(lastLogits(pos0.mutated), lastLogits(pos0.healthy)), 0);
});

test("Scene X: skip QK-Norm moves logits and leaves Q equal to gemv_q", () => {
  const t = runTrapTrace(GOLDEN, { skipQKNorm: true });
  assert.ok(t.logitsDiff > 1e-4, `QK-Norm skip should move logits, L∞ ${t.logitsDiff}`);
  assert.ok(t.goldenDiff > 1e-4);
  assert.equal(qkNormSkipped(t, 1), true);

  const healthyQ = findEvent(t.healthy, 1, "qk_norm")?.tensors["scratch.q"]?.data;
  const mutatedQ = findEvent(t.mutated, 1, "qk_norm")?.tensors["scratch.q"]?.data;
  assert.ok(healthyQ);
  assert.ok(mutatedQ);
  assert.ok(maxAbsDiff(mutatedQ, healthyQ) > 1e-4);

  const healthyScores = findEvent(t.healthy, 1, "gqa")?.tensors["scores"]?.data;
  const mutatedScores = findEvent(t.mutated, 1, "gqa")?.tensors["scores"]?.data;
  assert.ok(healthyScores);
  assert.ok(mutatedScores);
  assert.ok(maxAbsDiff(mutatedScores, healthyScores) > 1e-6, "attention scores should smear");
});

test("Scene X: fake head_dim reshapes Q to 2×16 without moving logits", () => {
  const t = runTrapTrace(GOLDEN, { fakeHeadDim: true });
  assert.equal(t.logitsDiff, 0);
  assert.equal(t.goldenDiff, 0);
  assert.deepEqual(t.qHealthyShape, [2, 8]);
  assert.deepEqual(t.qMutatedShape, [2, 16]);

  const q = findEvent(t.mutated, 1, "gemv_q")?.tensors["scratch.q"];
  assert.ok(q?.data);
  assert.equal(q.data.length, 16);
  assert.deepEqual(q.shape, [2, 16]);
  const k = findEvent(t.mutated, 1, "gemv_k")?.tensors["scratch.k"];
  assert.deepEqual(k?.shape, [1, 16]);
  const scores = findEvent(t.mutated, 1, "gqa")?.tensors["scores"];
  assert.deepEqual(scores?.shape, [2, 2], "GQA scores stay heads × seq, not fake head_dim");
});

test("Scene X: healthy and mutated keep the same op sequence", () => {
  const t = runTrapTrace(GOLDEN, { skipQKNorm: true, interleavedRope: true, fakeHeadDim: true });
  assert.deepEqual(
    t.mutated.events.map((e) => `${e.pos}:${e.op}`),
    t.healthy.events.map((e) => `${e.pos}:${e.op}`),
  );
  assert.ok(t.logitsDiff > 1e-4);
});
