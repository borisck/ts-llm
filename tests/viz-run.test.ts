import assert from "node:assert/strict";
import { test } from "node:test";

import { softmaxInPlace } from "../src/math/naive.ts";
import { argmax } from "../src/sample.ts";
import { runTinyTrace } from "../src/viz/run.ts";
import {
  gemvPrefixY,
  gemvRowDot,
  isGemvOp,
  softmaxFrames,
} from "../src/viz/step-into.ts";
import { GOLDEN_LOGITS, TINY_TOKENS } from "../src/viz/tiny.ts";

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    m = Math.max(m, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  }
  return m;
}

test("runTinyTrace [3, 7] matches GOLDEN_LOGITS", () => {
  const trace = runTinyTrace([...TINY_TOKENS], { gemv: true });
  const lm = trace.events.find((e) => e.pos === 1 && e.op === "lm_head");
  const data = lm?.tensors["scratch.logits"]?.data;
  assert.ok(data);
  assert.equal(maxAbsDiff(data, GOLDEN_LOGITS), 0);
  assert.equal(trace.sampledId, argmax(GOLDEN_LOGITS));
});

test("runTinyTrace [3, 8] moves logits off the golden vector", () => {
  const golden = runTinyTrace([3, 7]);
  const other = runTinyTrace([3, 8]);
  const a = golden.events.find((e) => e.op === "lm_head" && e.pos === 1)?.tensors["scratch.logits"]?.data;
  const b = other.events.find((e) => e.op === "lm_head" && e.pos === 1)?.tensors["scratch.logits"]?.data;
  assert.ok(a);
  assert.ok(b);
  assert.ok(maxAbsDiff(a, GOLDEN_LOGITS) === 0);
  assert.ok(maxAbsDiff(b, GOLDEN_LOGITS) > 1e-5);
  assert.ok(maxAbsDiff(a, b) > 1e-5);
});

test("GEMV step-into row dots reconstruct y at L∞ = 0", () => {
  const trace = runTinyTrace([...TINY_TOKENS], { gemv: true });
  const events = trace.events.filter((e) => e.pos === 1 && isGemvOp(e.op));
  assert.equal(events.length, 4);
  for (const e of events) {
    const g = e.gemv;
    assert.ok(g, e.op);
    assert.equal(g.A.length, g.rows * g.cols);
    assert.equal(g.x.length, g.cols);
    assert.equal(g.y.length, g.rows);
    for (let r = 0; r < g.rows; r++) {
      assert.equal(gemvRowDot(g.A, g.cols, g.x, r), g.y[r] ?? NaN);
    }
    const prefix = gemvPrefixY(g.A, g.rows, g.cols, g.x, g.rows - 1);
    assert.equal(maxAbsDiff(prefix, g.y), 0);
    const mid = Math.min(2, g.rows - 1);
    const partial = gemvPrefixY(g.A, g.rows, g.cols, g.x, mid);
    for (let r = 0; r <= mid; r++) assert.equal(partial[r], g.y[r] ?? NaN);
    for (let r = mid + 1; r < g.rows; r++) assert.equal(partial[r], 0);
  }
});

test("softmax step-into last frame matches gqa probs at L∞ = 0", () => {
  const trace = runTinyTrace([...TINY_TOKENS], { gemv: true });
  const gqa = trace.events.find((e) => e.pos === 1 && e.op === "gqa");
  const scores = gqa?.tensors["scores"]?.data;
  const probs = gqa?.tensors["probs"]?.data;
  const shape = gqa?.tensors["scores"]?.shape;
  assert.ok(scores);
  assert.ok(probs);
  assert.deepEqual(shape, [2, 2]);
  const frames = softmaxFrames(scores, 2, 2);
  assert.deepEqual(
    frames.map((f) => f.name),
    ["raw", "shift", "exp", "probs"],
  );
  assert.equal(maxAbsDiff(frames[0]?.data ?? [], scores), 0);
  assert.equal(maxAbsDiff(frames[3]?.data ?? [], probs), 0);

  const oracle = Float32Array.from(scores);
  softmaxInPlace(oracle.subarray(0, 2));
  softmaxInPlace(oracle.subarray(2, 4));
  assert.equal(maxAbsDiff(frames[3]?.data ?? [], oracle), 0);
});
