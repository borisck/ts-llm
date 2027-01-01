import assert from "node:assert/strict";
import { test } from "node:test";

import type { MathBackend } from "../src/math/backend.ts";
import { gemv, naiveBackend, rmsNorm, ropeNeoX } from "../src/math/naive.ts";
import type { Qwen3Config } from "../src/model/config.ts";
import { createKvCache, kvBytesPerToken, kvOffset } from "../src/model/kv-cache.ts";
import { createQwen3Model, forward } from "../src/model/qwen3.ts";
import { allocQwen3Weights, qDim, kvDim, validateQwen3Weights } from "../src/model/weights.ts";

/** Phase 5 tiny net: Qwen3-shaped, not a real GGUF. */
function tinyConfig(overrides: Partial<Qwen3Config> = {}): Qwen3Config {
  return {
    architecture: "qwen3",
    name: "tiny-qwen3",
    contextLength: 8,
    embeddingLength: 32,
    blockCount: 1,
    feedForwardLength: 64,
    headCount: 2,
    headCountKv: 1,
    keyLength: 8,
    valueLength: 8,
    ropeFreqBase: 10_000,
    rmsNormEps: 1e-6,
    vocabSize: 16,
    ...overrides,
  };
}

/** Norms near 1 (as in trained GGUFs); matrices small enough not to saturate. */
function tinyFill(i: number, name: string): number {
  if (name.includes("norm")) {
    return Math.fround(1 + 0.25 * Math.sin(i + 1));
  }
  return Math.fround(0.2 * Math.sin(i + 1));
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

function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) {
    m = Math.max(m, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  }
  return m;
}

function ropeInterleaved(
  qOrK: Float32Array,
  nHeads: number,
  headDim: number,
  pos: number,
  theta: number,
): void {
  const half = headDim / 2;
  for (let h = 0; h < nHeads; h++) {
    const base = h * headDim;
    for (let i = 0; i < half; i++) {
      const angle = pos * theta ** ((-2 * i) / headDim);
      const cos = Math.cos(angle);
      const sin = Math.sin(angle);
      const i0 = base + 2 * i;
      const i1 = base + 2 * i + 1;
      const x0 = qOrK[i0] ?? 0;
      const x1 = qOrK[i1] ?? 0;
      qOrK[i0] = x0 * cos - x1 * sin;
      qOrK[i1] = x0 * sin + x1 * cos;
    }
  }
}

function logitsAfter(tokens: number[], backend: MathBackend = naiveBackend): Float32Array {
  const config = tinyConfig();
  const weights = allocQwen3Weights(config, tinyFill);
  const model = createQwen3Model(config, weights, backend);
  const cache = createKvCache(config);
  const out = new Float32Array(config.vocabSize);
  for (let pos = 0; pos < tokens.length; pos++) {
    const tok = tokens[pos];
    if (tok === undefined) throw new Error("missing token");
    forward(model, tok, pos, cache, out);
  }
  return Float32Array.from(out);
}

// Two-token decode of [3, 7]. QK-Norm and RoPE are invisible at seq_len=1
// (softmax of one score is 1, output is V), so the fixture is the 2nd step.
const GOLDEN_LOGITS = Float32Array.from([
  -0.2643255889415741, -0.4537205696105957, -0.492683082818985, -0.3682948648929596,
  -0.12179724127054214, 0.16508261859416962, 0.397228866815567, 0.49767249822616577,
  0.4331112205982208, 0.22495052218437195, -0.057793278247117996, -0.3213755190372467,
  -0.4784046411514282, -0.47681716084480286, -0.31713932752609253, -0.052312955260276794,
]);

test("tiny net: weight and cache shapes, GQA, tied head", () => {
  const config = tinyConfig();
  assert.equal(qDim(config), 16);
  assert.equal(kvDim(config), 8);
  assert.equal(config.embeddingLength / config.headCount, 16);
  assert.equal(config.keyLength, 8, "Qwen3 head_dim is not hidden/n_heads");

  const weights = allocQwen3Weights(config, tinyFill);
  validateQwen3Weights(config, weights);

  assert.equal(weights.output, weights.tokenEmbd, "lm_head is tied to token_embd");
  assert.equal(weights.layers.length, 1);
  const layer = weights.layers[0]!;
  assert.equal(layer.qNorm.length, config.keyLength);
  assert.equal(layer.kNorm.length, config.keyLength);
  assert.notEqual(layer.qNorm.length, config.embeddingLength);
  assert.equal(layer.wq.length, 16 * 32);
  assert.equal(layer.wk.length, 8 * 32);
  assert.equal(layer.wo.length, 32 * 16);

  const cache = createKvCache(config);
  assert.equal(cache.nKvHead, 1);
  assert.equal(cache.k.length, 1 * 1 * 8 * 8);
  assert.equal(cache.k.length, cache.v.length);
  assert.equal(kvBytesPerToken(config), 1 * 2 * 8 * 4);

  const model = createQwen3Model(config, weights);
  const logits = forward(model, 3, 0, cache);
  assert.equal(logits.length, 16);
  for (const v of logits) assert.ok(Number.isFinite(v));

  const k0 = kvOffset(cache, 0, 0, 0);
  let kWritten = 0;
  for (let i = 0; i < cache.headDim; i++) kWritten += Math.abs(cache.k[k0 + i] ?? 0);
  assert.ok(kWritten > 0, "K written for the single kv head");
  assert.throws(() => kvOffset(cache, 0, 1, 0), /out of range/, "GQA must not index a second kv head");
});

test("tiny net: residual add is x + attn_out + ffn_out", () => {
  const config = tinyConfig();
  const weights = allocQwen3Weights(config, tinyFill);
  const layer = weights.layers[0]!;
  layer.wo.fill(0);
  layer.ffnDown.fill(0);

  const model = createQwen3Model(config, weights);
  const cache = createKvCache(config);
  const logits = forward(model, 5, 0, cache);

  const nEmbd = config.embeddingLength;
  const embed = weights.tokenEmbd.subarray(5 * nEmbd, 6 * nEmbd);
  const hidden = new Float32Array(nEmbd);
  rmsNorm(embed, weights.outputNorm, config.rmsNormEps, hidden);
  const expected = new Float32Array(config.vocabSize);
  gemv(weights.output, config.vocabSize, nEmbd, hidden, expected);
  closeArr(logits, expected);
});

test("tiny net: numeric fixture after two tokens", () => {
  const logits = logitsAfter([3, 7]);
  closeArr(logits, GOLDEN_LOGITS);
});

test("tiny net: skipping QK-Norm fails the numeric fixture", () => {
  const skipQK: MathBackend = {
    ...naiveBackend,
    rmsNorm(x, weight, eps, out) {
      if (x.length === tinyConfig().keyLength) {
        out.set(x);
        return;
      }
      naiveBackend.rmsNorm(x, weight, eps, out);
    },
  };
  const mutated = logitsAfter([3, 7], skipQK);
  assert.ok(
    maxAbsDiff(mutated, GOLDEN_LOGITS) > 1e-4,
    `QK-Norm skip should move logits, max abs diff ${maxAbsDiff(mutated, GOLDEN_LOGITS)}`,
  );
  assert.throws(() => closeArr(mutated, GOLDEN_LOGITS));
});

test("tiny net: interleaved RoPE fails the numeric fixture", () => {
  const interleaved: MathBackend = {
    ...naiveBackend,
    ropeNeoX: ropeInterleaved,
  };
  const mutated = logitsAfter([3, 7], interleaved);
  assert.ok(
    maxAbsDiff(mutated, GOLDEN_LOGITS) > 1e-4,
    `interleaved RoPE should move logits, max abs diff ${maxAbsDiff(mutated, GOLDEN_LOGITS)}`,
  );
  assert.throws(() => closeArr(mutated, GOLDEN_LOGITS));

  // pos=0 is identity for both pairings, so one token is not a RoPE test.
  const atPos0 = logitsAfter([3], interleaved);
  const neoX0 = logitsAfter([3]);
  closeArr(atPos0, neoX0);
});

test("tiny net: NeoX RoPE at pos=1 is not interleaved", () => {
  const x = Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]);
  const neo = Float32Array.from(x);
  const inter = Float32Array.from(x);
  ropeNeoX(neo, 1, 8, 1, 10_000);
  ropeInterleaved(inter, 1, 8, 1, 10_000);
  assert.ok(maxAbsDiff(neo, inter) > 0.1);
});
