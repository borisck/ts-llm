import assert from "node:assert/strict";
import { test } from "node:test";

import {
  gemvWeightName,
  gemvXName,
  gemvYLabel,
  gqaIndex,
  qkvIndex,
  splitHead,
} from "../src/viz/cell-tip.ts";

test("splitHead maps GEMV row to [n_head, head_dim]", () => {
  assert.deepEqual(splitHead(0, 8), { head: 0, dim: 0 });
  assert.deepEqual(splitHead(7, 8), { head: 0, dim: 7 });
  assert.deepEqual(splitHead(8, 8), { head: 1, dim: 0 });
  assert.deepEqual(splitHead(15, 8), { head: 1, dim: 7 });
});

test("gemvYLabel names scratch.q vs tied logits", () => {
  assert.equal(gemvYLabel("gemv_q", 3, 8), "scratch.q  head 0  dim 3");
  assert.equal(gemvYLabel("gemv_q", 8, 8), "scratch.q  head 1  dim 0");
  assert.equal(gemvYLabel("gemv_k", 2, 8), "scratch.k  head 0  dim 2");
  assert.equal(gemvYLabel("lm_head", 7, 8), "scratch.logits[7]  t7");
  assert.equal(gemvWeightName("gemv_q"), "Wq  (attn_q)");
  assert.equal(gemvWeightName("lm_head"), "Wemb.T  (tied lm_head)");
  assert.match(gemvXName("gemv_q"), /scratch\.xn/);
});

test("qkv and GQA index strings name heads and positions", () => {
  assert.equal(qkvIndex("scratch.q", 1, 3, 2, 8), "scratch.q  head 1/1  dim 3/7");
  assert.equal(gqaIndex(1, 0, 2, 0), "query head 1  pos 0/1  → KV head 0");
});
