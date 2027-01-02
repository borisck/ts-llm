import assert from "node:assert/strict";
import { test } from "node:test";

import { explainOps, stepExplain } from "../src/viz/explain.ts";

const DECODE_OPS = [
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
  "sample",
];

test("every decode op has a beginner headline and body", () => {
  assert.deepEqual(explainOps("decode"), DECODE_OPS);
  for (const op of DECODE_OPS) {
    const e = stepExplain({ scene: "decode", op, pos: 1, token: 7 });
    assert.ok(e.headline.length > 12, op);
    assert.ok(e.paragraphs.join(" ").length > 80, op);
    assert.match(e.headline + e.paragraphs.join(" "), /scratch\.|token_embd|RMSNorm|RoPE|GQA|SiLU|argmax|lm_head|Wq|Wk|Wv/i);
  }
});

test("GEMV step-into names the output row as a scratch cell", () => {
  const q = stepExplain({
    scene: "decode",
    op: "gemv_q",
    into: { kind: "gemv", row: 8 },
    gemvRows: 16,
    headDim: 8,
  });
  assert.equal(q.intoActive, true);
  assert.match(q.into ?? "", /scratch\.q  head 1  dim 0/);
  assert.match(q.into ?? "", /Wq/);
  const head = stepExplain({
    scene: "decode",
    op: "lm_head",
    into: { kind: "gemv", row: 7 },
    gemvRows: 16,
    headDim: 8,
  });
  assert.match(head.into ?? "", /scratch\.logits\[7\]  t7/);
  assert.match(head.into ?? "", /tied/i);
});

test("softmax step-into distinguishes raw from probs", () => {
  const raw = stepExplain({ scene: "decode", op: "gqa", into: { kind: "softmax", frame: 0 } });
  const probs = stepExplain({ scene: "decode", op: "gqa", into: { kind: "softmax", frame: 3 } });
  assert.match(raw.into ?? "", /raw scores/);
  assert.match(probs.into ?? "", /L∞ = 0/);
  assert.notEqual(raw.into, probs.into);
});

test("tokenize / sample / q8 ops are covered", () => {
  assert.match(stepExplain({ scene: "tokenize", op: "split" }).headline, /t3/);
  assert.match(stepExplain({ scene: "tokenize", op: "merge" }).into ?? "", /merge/i);
  assert.match(stepExplain({ scene: "sample", op: "dart" }).paragraphs.join(" "), /0\.2664292087/);
  assert.match(stepExplain({ scene: "q8", op: "roundf" }).paragraphs.join(" "), /roundf/);
  const qs = stepExplain({ scene: "q8", op: "roundf", into: { kind: "roundf", j: 3 } });
  assert.match(qs.into ?? "", /qs\[3\]/);
});

test("traps scene keeps the decode lesson and mentions the toggle", () => {
  const e = stepExplain({ scene: "traps", op: "qk_norm", pos: 1, token: 7 });
  assert.match(e.headline, /Qwen3/);
  assert.match(e.paragraphs.join(" "), /Traps tab/);
});
