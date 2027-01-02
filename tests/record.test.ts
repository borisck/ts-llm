import assert from "node:assert/strict";
import fs from "node:fs";
import { test } from "node:test";

import { argmax } from "../src/sample.ts";
import { recordTinyTrace, recordedTracePath } from "../src/viz/record.ts";
import { GOLDEN_LOGITS, TINY_TOKENS } from "../src/viz/tiny.ts";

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
];

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    m = Math.max(m, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  }
  return m;
}

test("recordTinyTrace logits match GOLDEN_LOGITS and end in greedy sample", () => {
  const trace = recordTinyTrace();
  assert.deepEqual(trace.tokens, [...TINY_TOKENS]);
  assert.equal(trace.v, 1);

  const pos0 = trace.events.filter((e) => e.pos === 0);
  const pos1 = trace.events.filter((e) => e.pos === 1);
  assert.deepEqual(
    pos0.map((e) => e.op),
    FROZEN_STEP_OPS.filter((op) => op !== "rms_out" && op !== "lm_head"),
  );
  assert.deepEqual(pos1.map((e) => e.op), [...FROZEN_STEP_OPS, "sample"]);
  assert.ok(pos0.every((e) => e.scope === "prefill" && e.token === 3));
  assert.ok(pos1.filter((e) => e.op !== "sample").every((e) => e.scope === "decode" && e.token === 7));

  const lm = pos1.find((e) => e.op === "lm_head");
  const data = lm?.tensors["scratch.logits"]?.data;
  assert.ok(data);
  assert.equal(maxAbsDiff(data, GOLDEN_LOGITS), 0);
  assert.equal(maxAbsDiff(trace.goldenLogits, GOLDEN_LOGITS), 0);
  assert.equal(trace.sampledId, argmax(GOLDEN_LOGITS));

  const sample = pos1.find((e) => e.op === "sample");
  assert.equal(sample?.scope, "sample");
  assert.equal(sample?.tensors["scratch.logits"]?.argmax, trace.sampledId);
});

test("viz/trace-tiny.json matches a fresh record", () => {
  const file = recordedTracePath();
  assert.ok(fs.existsSync(file), `missing ${file}; run node src/viz/record.ts`);
  const disk = JSON.parse(fs.readFileSync(file, "utf8")) as ReturnType<typeof recordTinyTrace>;
  const fresh = JSON.parse(JSON.stringify(recordTinyTrace())) as ReturnType<typeof recordTinyTrace>;
  assert.deepEqual(disk, fresh);
});
