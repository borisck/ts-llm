import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";

import { parseGgufBytes } from "../src/gguf/reader.ts";
import { GgmlType } from "../src/gguf/types.ts";
import { generate, load } from "../src/index.ts";
import type { GemvMatrix, MathBackend } from "../src/math/backend.ts";
import { gemv, naiveBackend, rmsNorm, ropeNeoX } from "../src/math/naive.ts";
import { qwen3ConfigFromGguf, type Qwen3Config } from "../src/model/config.ts";
import { createKvCache, kvBytesPerToken, kvOffset } from "../src/model/kv-cache.ts";
import { createQwen3Model, forward, prefill } from "../src/model/qwen3.ts";
import { allocQwen3Weights, loadQwen3Weights, qDim, kvDim, validateQwen3Weights } from "../src/model/weights.ts";
import { argmax, topK } from "../src/sample.ts";
import { encodeGguf } from "./helpers/gguf-encode.ts";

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
  assert.ok(layer.wq instanceof Float32Array);
  assert.ok(layer.wk instanceof Float32Array);
  assert.ok(layer.wo instanceof Float32Array);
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
  assert.ok(layer.wo instanceof Float32Array);
  assert.ok(layer.ffnDown instanceof Float32Array);
  layer.wo.fill(0);
  layer.ffnDown.fill(0);

  const model = createQwen3Model(config, weights);
  const cache = createKvCache(config);
  const logits = forward(model, 5, 0, cache);

  const nEmbd = config.embeddingLength;
  assert.ok(weights.tokenEmbd instanceof Float32Array);
  assert.ok(weights.output instanceof Float32Array);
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

function f32Payload(data: GemvMatrix): Uint8Array {
  if (!(data instanceof Float32Array)) {
    throw new Error("tiny GGUF helper expects f32 weights");
  }
  return new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
}

function tinyGguf(config = tinyConfig(), fill = tinyFill): Uint8Array {
  const w = allocQwen3Weights(config, fill);
  const nEmbd = config.embeddingLength;
  const nQ = qDim(config);
  const nKv = kvDim(config);
  const layer = w.layers[0];
  if (layer === undefined) throw new Error("missing layer");
  const tokens = Array.from({ length: config.vocabSize }, (_, i) => `t${i}`);
  return encodeGguf({
    kv: {
      "general.architecture": "qwen3",
      "general.name": "tiny-qwen3",
      "qwen3.context_length": config.contextLength,
      "qwen3.embedding_length": nEmbd,
      "qwen3.block_count": config.blockCount,
      "qwen3.feed_forward_length": config.feedForwardLength,
      "qwen3.attention.head_count": config.headCount,
      "qwen3.attention.head_count_kv": config.headCountKv,
      "qwen3.attention.key_length": config.keyLength,
      "qwen3.attention.value_length": config.valueLength,
      "qwen3.rope.freq_base": { f32: config.ropeFreqBase },
      "qwen3.attention.layer_norm_rms_epsilon": { f32: config.rmsNormEps },
      "qwen3.vocab_size": config.vocabSize,
      "tokenizer.ggml.model": "gpt2",
      "tokenizer.ggml.pre": "qwen2",
      "tokenizer.ggml.tokens": tokens,
      "tokenizer.ggml.merges": [],
      "tokenizer.ggml.add_bos_token": false,
    },
    tensors: [
      { name: "token_embd.weight", type: GgmlType.F32, shape: [nEmbd, config.vocabSize], data: f32Payload(w.tokenEmbd) },
      { name: "output_norm.weight", type: GgmlType.F32, shape: [nEmbd], data: f32Payload(w.outputNorm) },
      { name: "blk.0.attn_norm.weight", type: GgmlType.F32, shape: [nEmbd], data: f32Payload(layer.attnNorm) },
      { name: "blk.0.attn_q.weight", type: GgmlType.F32, shape: [nEmbd, nQ], data: f32Payload(layer.wq) },
      { name: "blk.0.attn_k.weight", type: GgmlType.F32, shape: [nEmbd, nKv], data: f32Payload(layer.wk) },
      { name: "blk.0.attn_v.weight", type: GgmlType.F32, shape: [nEmbd, nKv], data: f32Payload(layer.wv) },
      { name: "blk.0.attn_output.weight", type: GgmlType.F32, shape: [nQ, nEmbd], data: f32Payload(layer.wo) },
      { name: "blk.0.attn_q_norm.weight", type: GgmlType.F32, shape: [config.keyLength], data: f32Payload(layer.qNorm) },
      { name: "blk.0.attn_k_norm.weight", type: GgmlType.F32, shape: [config.keyLength], data: f32Payload(layer.kNorm) },
      { name: "blk.0.ffn_norm.weight", type: GgmlType.F32, shape: [nEmbd], data: f32Payload(layer.ffnNorm) },
      { name: "blk.0.ffn_gate.weight", type: GgmlType.F32, shape: [nEmbd, config.feedForwardLength], data: f32Payload(layer.ffnGate) },
      { name: "blk.0.ffn_up.weight", type: GgmlType.F32, shape: [nEmbd, config.feedForwardLength], data: f32Payload(layer.ffnUp) },
      { name: "blk.0.ffn_down.weight", type: GgmlType.F32, shape: [config.feedForwardLength, nEmbd], data: f32Payload(layer.ffnDown) },
    ],
  });
}

test("load F32 tiny GGUF matches the numeric fixture (tied head)", () => {
  const gguf = parseGgufBytes(tinyGguf());
  const config = qwen3ConfigFromGguf(gguf);
  const weights = loadQwen3Weights(gguf, config);
  assert.equal(weights.output, weights.tokenEmbd);
  const model = createQwen3Model(config, weights);
  const cache = createKvCache(config);
  const logits = prefill(model, [3, 7], cache);
  closeArr(logits, GOLDEN_LOGITS);
});

test("load() from a tiny GGUF file, stop-after-layer changes logits", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ts-llm-load-"));
  const file = path.join(dir, "tiny.gguf");
  try {
    fs.writeFileSync(file, tinyGguf());
    const loaded = load(file, { nCtx: 8 });
    assert.equal(loaded.config.blockCount, 1);
    assert.equal(loaded.nCtx, 8);
    assert.equal(loaded.tokenizer.tokens.length, 16);

    const full = Float32Array.from(
      prefill(loaded.model, [3, 7], createKvCache(loaded.config, loaded.nCtx)),
    );
    const skipped = Float32Array.from(
      prefill(loaded.model, [3, 7], createKvCache(loaded.config, loaded.nCtx), undefined, {
        stopAfterLayer: -1,
      }),
    );
    closeArr(full, GOLDEN_LOGITS);
    assert.ok(maxAbsDiff(skipped, GOLDEN_LOGITS) > 1e-4, "skipping all layers should move logits");

    const q8 = load(file, { nCtx: 8, backend: "q8" });
    const q8Logits = Float32Array.from(
      prefill(q8.model, [3, 7], createKvCache(q8.config, q8.nCtx)),
    );
    closeArr(q8Logits, GOLDEN_LOGITS);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("loadQwen3Weights rejects a transposed weight shape", () => {
  const config = tinyConfig();
  const w = allocQwen3Weights(config, tinyFill);
  const layer = w.layers[0]!;
  const nEmbd = config.embeddingLength;
  const nQ = qDim(config);
  const bytes = encodeGguf({
    kv: {
      "general.architecture": "qwen3",
      "qwen3.context_length": config.contextLength,
      "qwen3.embedding_length": nEmbd,
      "qwen3.block_count": 1,
      "qwen3.feed_forward_length": config.feedForwardLength,
      "qwen3.attention.head_count": config.headCount,
      "qwen3.attention.head_count_kv": config.headCountKv,
      "qwen3.attention.key_length": config.keyLength,
      "qwen3.attention.value_length": config.valueLength,
      "qwen3.rope.freq_base": { f32: config.ropeFreqBase },
      "qwen3.attention.layer_norm_rms_epsilon": { f32: config.rmsNormEps },
      "qwen3.vocab_size": config.vocabSize,
    },
    tensors: [
      { name: "token_embd.weight", type: GgmlType.F32, shape: [nEmbd, config.vocabSize], data: f32Payload(w.tokenEmbd) },
      { name: "output_norm.weight", type: GgmlType.F32, shape: [nEmbd], data: f32Payload(w.outputNorm) },
      { name: "blk.0.attn_norm.weight", type: GgmlType.F32, shape: [nEmbd], data: f32Payload(layer.attnNorm) },
      { name: "blk.0.attn_q.weight", type: GgmlType.F32, shape: [nQ, nEmbd], data: f32Payload(layer.wq) },
      { name: "blk.0.attn_k.weight", type: GgmlType.F32, shape: [nEmbd, kvDim(config)], data: f32Payload(layer.wk) },
      { name: "blk.0.attn_v.weight", type: GgmlType.F32, shape: [nEmbd, kvDim(config)], data: f32Payload(layer.wv) },
      { name: "blk.0.attn_output.weight", type: GgmlType.F32, shape: [nQ, nEmbd], data: f32Payload(layer.wo) },
      { name: "blk.0.attn_q_norm.weight", type: GgmlType.F32, shape: [config.keyLength], data: f32Payload(layer.qNorm) },
      { name: "blk.0.attn_k_norm.weight", type: GgmlType.F32, shape: [config.keyLength], data: f32Payload(layer.kNorm) },
      { name: "blk.0.ffn_norm.weight", type: GgmlType.F32, shape: [nEmbd], data: f32Payload(layer.ffnNorm) },
      { name: "blk.0.ffn_gate.weight", type: GgmlType.F32, shape: [nEmbd, config.feedForwardLength], data: f32Payload(layer.ffnGate) },
      { name: "blk.0.ffn_up.weight", type: GgmlType.F32, shape: [nEmbd, config.feedForwardLength], data: f32Payload(layer.ffnUp) },
      { name: "blk.0.ffn_down.weight", type: GgmlType.F32, shape: [config.feedForwardLength, nEmbd], data: f32Payload(layer.ffnDown) },
    ],
  });
  const gguf = parseGgufBytes(bytes);
  assert.throws(() => loadQwen3Weights(gguf, qwen3ConfigFromGguf(gguf)), /attn_q\.weight.*shape/);
});

test("argmax keeps the smallest index on a tie; topK is descending", () => {
  const x = Float32Array.from([1, 5, 5, 3, 4]);
  assert.equal(argmax(x), 1);
  assert.deepEqual(topK(x, 3), [
    { id: 1, logit: 5 },
    { id: 2, logit: 5 },
    { id: 4, logit: 4 },
  ]);
  assert.deepEqual(topK(x, 0), []);
});

test("prefill rejects an empty prompt", () => {
  const config = tinyConfig();
  const model = createQwen3Model(config, allocQwen3Weights(config, tinyFill));
  assert.throws(() => prefill(model, [], createKvCache(config)), /prompt is empty/);
});

function promptFromTokens(loaded: ReturnType<typeof load>, tokens: number[]) {
  const cache = createKvCache(loaded.config, loaded.nCtx);
  const logits = Float32Array.from(prefill(loaded.model, tokens, cache));
  return { tokens, logits, cache };
}

test("tiny net: generate n tokens, stop without emitting the stop id", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ts-llm-gen-"));
  const file = path.join(dir, "tiny.gguf");
  try {
    fs.writeFileSync(file, tinyGguf());
    const loaded = load(file, { nCtx: 8 });
    // Vocab is t0..t15; qwen2 splits letters from digits, so skip encode().
    const promptTokens = [3];
    const expected = promptFromTokens(loaded, promptTokens);
    const first = argmax(expected.logits);
    const second = argmax(forward(loaded.model, first, 1, expected.cache));

    const n1: number[] = [];
    for await (const t of generate(loaded, "", { n: 1, promptLogits: promptFromTokens(loaded, promptTokens) })) {
      n1.push(t.id);
    }
    assert.deepEqual(n1, [first]);

    const n3: number[] = [];
    for await (const t of generate(loaded, "", { n: 3, promptLogits: promptFromTokens(loaded, promptTokens) })) {
      n3.push(t.id);
    }
    assert.equal(n3.length, 3);
    assert.equal(n3[0], first);
    assert.equal(n3[1], second);

    const stopped: number[] = [];
    for await (const t of generate(loaded, "", {
      n: 8,
      stop: [first],
      promptLogits: promptFromTokens(loaded, promptTokens),
    })) {
      stopped.push(t.id);
    }
    assert.deepEqual(stopped, []);

    const none: number[] = [];
    for await (const t of generate(loaded, "", { n: 0, promptLogits: promptFromTokens(loaded, promptTokens) })) {
      none.push(t.id);
    }
    assert.deepEqual(none, []);

    const pieces: string[] = [];
    const ids: number[] = [];
    for await (const t of generate(loaded, "", { n: 3, promptLogits: promptFromTokens(loaded, promptTokens) })) {
      ids.push(t.id);
      pieces.push(t.piece);
    }
    assert.equal(pieces.join(""), loaded.tokenizer.decode(ids));
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("tiny net: temp 0 matches greedy; top-k 1 matches greedy; seed is deterministic", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ts-llm-gen-sample-"));
  const file = path.join(dir, "tiny.gguf");
  try {
    fs.writeFileSync(file, tinyGguf());
    const loaded = load(file, { nCtx: 8 });
    const promptTokens = [3];

    async function idsOf(opts: Parameters<typeof generate>[2]): Promise<number[]> {
      const out: number[] = [];
      for await (const t of generate(loaded, "", {
        ...opts,
        promptLogits: promptFromTokens(loaded, promptTokens),
      })) {
        out.push(t.id);
      }
      return out;
    }

    const greedy = await idsOf({ n: 4, temp: 0 });
    assert.deepEqual(await idsOf({ n: 4 }), greedy);
    assert.deepEqual(await idsOf({ n: 4, temp: 1, topK: 1, seed: 99 }), greedy);

    const a = await idsOf({ n: 4, temp: 1, seed: 1 });
    const b = await idsOf({ n: 4, temp: 1, seed: 1 });
    assert.deepEqual(a, b);
    assert.equal(a.length, 4);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});
