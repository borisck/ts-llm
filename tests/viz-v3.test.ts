import assert from "node:assert/strict";
import { test } from "node:test";

import { mulberry32, sample } from "../src/sample.ts";
import { dequantRowQ8_0, QK8_0, quantizeRowQ8_0, roundf } from "../src/quant/q8_0.ts";
import { f16ToF32 } from "../src/quant/f16.ts";
import { splitQwen2 } from "../src/tokenizer/pre.ts";
import { runTinyTrace } from "../src/viz/run.ts";
import { runSampleTrace } from "../src/viz/sample-trace.ts";
import { packQ8Fixture, Q8_FIXTURE_QS, Q8_FIXTURE_SCALE_BITS, q8SynthRow, runQ8Trace } from "../src/viz/q8-block.ts";
import { runTokenizeTrace, TOKENIZE_FIXTURES } from "../src/viz/tokenize.ts";
import { GOLDEN_LOGITS, TINY_TOKENS } from "../src/viz/tiny.ts";

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  const n = Math.max(a.length, b.length);
  for (let i = 0; i < n; i++) {
    m = Math.max(m, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  }
  return m;
}

test("Scene T: Hello encodes to the Phase 4 fixture id", () => {
  const trace = runTokenizeTrace("Hello");
  assert.deepEqual(trace.ids, [9707]);
  assert.equal(trace.match, true);
  assert.equal(trace.addBos, false);
  assert.ok(trace.events.some((e) => e.op === "split"));
  assert.ok(trace.events.some((e) => e.op === "merge"));
});

test("Scene T: Phase 4 fixture strings match llama-tokenize ids", () => {
  for (const { text, ids } of TOKENIZE_FIXTURES) {
    const trace = runTokenizeTrace(text);
    assert.deepEqual(trace.ids, ids, JSON.stringify(text));
    assert.equal(trace.match, true, JSON.stringify(text));
  }
});

test("Scene T: t3 splits as t + 3", () => {
  assert.deepEqual(splitQwen2("t3"), ["t", "3"]);
  const trace = runTokenizeTrace("t3");
  const split = trace.events.find((e) => e.op === "split");
  assert.deepEqual(
    split?.spans?.map((s) => s.text),
    ["t", "3"],
  );
  assert.ok(split?.spans?.every((s) => s.digitSplit === true));
  const mergeOps = trace.events.filter((e) => e.op === "merge");
  assert.equal(mergeOps.length, 2);
});

test("Scene T: ChatML overlay tokenizes the wrapped string", () => {
  const raw = runTokenizeTrace("Hello");
  const wrapped = runTokenizeTrace("Hello", { chatml: { enabled: true, enableThinking: false } });
  assert.ok(wrapped.text.includes("<|im_start|>assistant"));
  assert.ok(wrapped.text.includes("<think>"));
  assert.ok(wrapped.ids.length > raw.ids.length);
  assert.equal(wrapped.events[0]?.op, "chatml");
});

test("Scene S: temp 0 is greedy and does not call rng", () => {
  const tiny = runTinyTrace([...TINY_TOKENS]);
  const logits = tiny.events.find((e) => e.op === "lm_head")?.tensors["scratch.logits"]?.data;
  assert.ok(logits);
  const s = runSampleTrace(logits, { temp: 0, seed: 0 });
  assert.equal(s.rngCalled, false);
  assert.equal(s.sampledId, s.greedyId);
  assert.equal(s.sampledId, tiny.sampledId);
  assert.equal(maxAbsDiff(logits, GOLDEN_LOGITS), 0);
  assert.equal(s.u, undefined);
});

test("Scene S: seed 0 first draw is 0.2664292087 and matches sample()", () => {
  const tiny = runTinyTrace([...TINY_TOKENS]);
  const logits = tiny.events.find((e) => e.op === "lm_head")?.tensors["scratch.logits"]?.data;
  assert.ok(logits);
  const buf = Float32Array.from(logits);
  const s = runSampleTrace(buf, { temp: 1, topK: 0, seed: 0 });
  assert.equal(s.rngCalled, true);
  assert.equal(s.u?.toFixed(10), "0.2664292087");
  assert.equal(s.sampledId, sample(buf, mulberry32(0), { temp: 1, topK: 0 }));
  const dart = s.events.find((e) => e.op === "dart");
  assert.ok(dart?.dart?.some((f) => f.landed && f.i === s.sampledId));
});

test("Scene S: top-k 1 equals greedy at temp > 0", () => {
  const tiny = runTinyTrace([...TINY_TOKENS]);
  const logits = tiny.events.find((e) => e.op === "lm_head")?.tensors["scratch.logits"]?.data;
  assert.ok(logits);
  const s = runSampleTrace(logits, { temp: 0.8, topK: 1, seed: 0 });
  assert.equal(s.sampledId, s.greedyId);
});

test("Scene Q: fixture block dequant is qs[i] * 1", () => {
  const packed = packQ8Fixture();
  const out = new Float32Array(QK8_0);
  dequantRowQ8_0(packed, QK8_0, out);
  for (let i = 0; i < QK8_0; i++) {
    assert.equal(out[i], (Q8_FIXTURE_QS[i] ?? 0) * 1);
  }
  assert.equal(f16ToF32(Q8_FIXTURE_SCALE_BITS), 1);

  const trace = runQ8Trace();
  assert.equal(maxAbsDiff(trace.fixtureY, out), 0);
  const dequant = trace.events.find((e) => e.op === "dequant");
  assert.equal(dequant?.d, 1);
  assert.deepEqual(dequant?.qs, Array.from(Q8_FIXTURE_QS));
});

test("Scene Q: quantize walk matches the kernels and uses roundf", () => {
  const x = q8SynthRow();
  const packed = new Uint8Array(34);
  quantizeRowQ8_0(x, QK8_0, packed);
  const y = new Float32Array(QK8_0);
  dequantRowQ8_0(packed, QK8_0, y);

  const trace = runQ8Trace(x);
  const recon = trace.events.find((e) => e.op === "reconstruct");
  const err = trace.events.find((e) => e.op === "error");
  assert.ok(recon?.y);
  assert.equal(maxAbsDiff(recon.y, y), 0);
  assert.ok(err?.err);
  assert.ok(err.err.some((v) => v !== 0));
  assert.equal(roundf(-1.5), -2);
  assert.equal(Math.round(-1.5), -1);
});
