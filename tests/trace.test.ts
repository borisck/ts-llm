import assert from "node:assert/strict";
import { test } from "node:test";

import { createKvCache } from "../src/model/kv-cache.ts";
import { createQwen3Model, forward } from "../src/model/qwen3.ts";
import { createTraceSink, forwardTraced } from "../src/model/qwen3-trace.ts";
import { allocQwen3Weights } from "../src/model/weights.ts";
import { GOLDEN_LOGITS, tinyConfig, tinyFill } from "../src/viz/tiny.ts";

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    m = Math.max(m, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  }
  return m;
}

function close(a: number, b: number, eps = 1e-5): void {
  assert.ok(Math.abs(a - b) <= eps, `${a} vs ${b} (eps ${eps})`);
}

function closeArr(actual: ArrayLike<number>, expected: ArrayLike<number>, eps = 1e-5): void {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < expected.length; i++) {
    close(actual[i] ?? NaN, expected[i] ?? NaN, eps);
  }
}

/** Frozen graph order for one decode step with logits. Reorder = bug. */
const FROZEN_STEP_OPS = [
  "embed",
  "rms_attn",
  "gemv_q",
  "gemv_k",
  "gemv_v",
  "qk_norm",
  "rope",
  "kv_write",
  "gqa",
  "residual_attn",
  "rms_ffn",
  "swiglu",
  "rms_out",
  "lm_head",
] as const;

test("forwardTraced logits match forward at L∞ = 0 and GOLDEN_LOGITS", () => {
  const config = tinyConfig();
  const weights = allocQwen3Weights(config, tinyFill);

  const oracle = createQwen3Model(config, weights);
  const oracleCache = createKvCache(config);
  const oracleOut = new Float32Array(config.vocabSize);
  forward(oracle, 3, 0, oracleCache, oracleOut);
  forward(oracle, 7, 1, oracleCache, oracleOut);

  const traced = createQwen3Model(config, weights);
  const tracedCache = createKvCache(config);
  const sink = createTraceSink();
  const tracedOut = new Float32Array(config.vocabSize);
  forwardTraced(traced, 3, 0, tracedCache, sink, tracedOut);
  forwardTraced(traced, 7, 1, tracedCache, sink, tracedOut);

  assert.equal(maxAbsDiff(tracedOut, oracleOut), 0);
  closeArr(tracedOut, GOLDEN_LOGITS);

  const lm = sink.events.filter((e) => e.op === "lm_head");
  assert.equal(lm.length, 2);
  const last = lm[1];
  const logits = last?.tensors["scratch.logits"]?.data;
  assert.ok(logits);
  assert.equal(maxAbsDiff(logits, oracleOut), 0);
});

test("forwardTraced op sequence is frozen", () => {
  const config = tinyConfig();
  const weights = allocQwen3Weights(config, tinyFill);
  const model = createQwen3Model(config, weights);
  const cache = createKvCache(config);
  const sink = createTraceSink();
  const out = new Float32Array(config.vocabSize);

  forwardTraced(model, 3, 0, cache, sink, out);
  forwardTraced(model, 7, 1, cache, sink, out);

  assert.deepEqual(
    sink.events.map((e) => e.op),
    [...FROZEN_STEP_OPS, ...FROZEN_STEP_OPS],
  );

  for (let i = 0; i < sink.events.length; i++) {
    assert.equal(sink.events[i]?.t, i);
  }

  const pos0 = sink.events.filter((e) => e.pos === 0);
  const pos1 = sink.events.filter((e) => e.pos === 1);
  assert.deepEqual(
    pos0.map((e) => e.op),
    [...FROZEN_STEP_OPS],
  );
  assert.deepEqual(
    pos1.map((e) => e.op),
    [...FROZEN_STEP_OPS],
  );
  assert.ok(pos0.every((e) => e.token === 3 && e.scope === "decode"));
  assert.ok(pos1.every((e) => e.token === 7 && e.scope === "decode"));

  const gqa0 = pos0.find((e) => e.op === "gqa");
  const gqa1 = pos1.find((e) => e.op === "gqa");
  assert.deepEqual(gqa0?.tensors["scores"]?.shape, [2, 1]);
  assert.deepEqual(gqa1?.tensors["scores"]?.shape, [2, 2]);
  assert.deepEqual(gqa1?.tensors["probs"]?.shape, [2, 2]);
  assert.deepEqual(gqa1?.tensors["scratch.q"]?.shape, [2, 8]);
  assert.deepEqual(gqa1?.tensors["scratch.attn"]?.shape, [2, 8]);

  const qk = pos1.find((e) => e.op === "qk_norm");
  assert.deepEqual(qk?.tensors["scratch.q"]?.shape, [2, 8]);
  assert.deepEqual(qk?.tensors["scratch.k"]?.shape, [1, 8]);

  const embed = pos1.find((e) => e.op === "embed");
  assert.deepEqual(embed?.tensors["scratch.x"]?.shape, [32]);
  assert.ok(embed?.tensors["scratch.x"]?.data);

  const swiglu = pos1.find((e) => e.op === "swiglu");
  assert.deepEqual(swiglu?.tensors["gate"]?.shape, [64]);
  assert.deepEqual(swiglu?.tensors["silu"]?.shape, [64]);
  assert.deepEqual(swiglu?.tensors["scratch.x"]?.shape, [32]);

  const layerOps = new Set([
    "rms_attn",
    "gemv_q",
    "gemv_k",
    "gemv_v",
    "qk_norm",
    "rope",
    "kv_write",
    "gqa",
    "residual_attn",
    "rms_ffn",
    "swiglu",
  ]);
  for (const e of pos1) {
    if (layerOps.has(e.op)) assert.equal(e.layer, 0);
    else assert.equal(e.layer, undefined);
  }
});

test("forwardTraced logits:false skips rms_out and lm_head", () => {
  const config = tinyConfig();
  const weights = allocQwen3Weights(config, tinyFill);
  const oracle = createQwen3Model(config, weights);
  const traced = createQwen3Model(config, weights);
  const oracleCache = createKvCache(config);
  const tracedCache = createKvCache(config);
  const sink = createTraceSink();
  const oracleOut = new Float32Array(config.vocabSize);
  const tracedOut = new Float32Array(config.vocabSize);

  forward(oracle, 3, 0, oracleCache, oracleOut, { logits: false });
  forwardTraced(traced, 3, 0, tracedCache, sink, tracedOut, { logits: false });
  assert.equal(maxAbsDiff(tracedOut, oracleOut), 0);
  assert.ok(sink.events.every((e) => e.scope === "prefill"));
  assert.deepEqual(
    sink.events.map((e) => e.op),
    FROZEN_STEP_OPS.filter((op) => op !== "rms_out" && op !== "lm_head"),
  );

  forward(oracle, 7, 1, oracleCache, oracleOut);
  forwardTraced(traced, 7, 1, tracedCache, sink, tracedOut);
  assert.equal(maxAbsDiff(tracedOut, oracleOut), 0);
  closeArr(tracedOut, GOLDEN_LOGITS);
});
