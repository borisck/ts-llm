import { attentionScale, type MathBackend } from "../math/backend.ts";
import { naiveBackend } from "../math/naive.ts";
import type { Qwen3Config } from "./config.ts";
import { createKvCache, kvOffset, writeKv, type KvCache } from "./kv-cache.ts";
import { qDim, kvDim, validateQwen3Weights, type Qwen3Weights } from "./weights.ts";

export type { KvCache, Qwen3Weights };

type Scratch = {
  x: Float32Array;
  xn: Float32Array;
  q: Float32Array;
  k: Float32Array;
  v: Float32Array;
  attn: Float32Array;
  dx: Float32Array;
  scores: Float32Array;
  gate: Float32Array;
  up: Float32Array;
  logits: Float32Array;
};

export type Qwen3Model = {
  readonly config: Qwen3Config;
  readonly weights: Qwen3Weights;
  readonly backend: MathBackend;
  readonly scratch: Scratch;
};

export function createQwen3Model(
  config: Qwen3Config,
  weights: Qwen3Weights,
  backend: MathBackend = naiveBackend,
): Qwen3Model {
  validateQwen3Weights(config, weights);
  const nEmbd = config.embeddingLength;
  const nQ = qDim(config);
  const nKv = kvDim(config);
  return {
    config,
    weights,
    backend,
    scratch: {
      x: new Float32Array(nEmbd),
      xn: new Float32Array(nEmbd),
      q: new Float32Array(nQ),
      k: new Float32Array(nKv),
      v: new Float32Array(nKv),
      attn: new Float32Array(nQ),
      dx: new Float32Array(nEmbd),
      scores: new Float32Array(config.contextLength),
      gate: new Float32Array(config.feedForwardLength),
      up: new Float32Array(config.feedForwardLength),
      logits: new Float32Array(config.vocabSize),
    },
  };
}

export { createKvCache };

export type ForwardOptions = {
  /** Inclusive last layer to run (0-based). `-1` skips all blocks. */
  stopAfterLayer?: number;
  /** Compute lm_head logits. Default true. Prefill sets false until the last token. */
  logits?: boolean;
};

function addInPlace(a: Float32Array, b: Float32Array): void {
  for (let i = 0; i < a.length; i++) {
    a[i] = (a[i] ?? 0) + (b[i] ?? 0);
  }
}

function mulInPlace(a: Float32Array, b: Float32Array): void {
  for (let i = 0; i < a.length; i++) {
    a[i] = (a[i] ?? 0) * (b[i] ?? 0);
  }
}

/** RMSNorm each head independently: last dim `headDim`, shared `weight`. */
function rmsNormHeads(
  backend: MathBackend,
  x: Float32Array,
  nHeads: number,
  headDim: number,
  weight: Float32Array,
  eps: number,
): void {
  for (let h = 0; h < nHeads; h++) {
    const a = h * headDim;
    const b = a + headDim;
    backend.rmsNorm(x.subarray(a, b), weight, eps, x.subarray(a, b));
  }
}

function gqa(
  backend: MathBackend,
  q: Float32Array,
  cache: KvCache,
  layer: number,
  pos: number,
  nHead: number,
  nKvHead: number,
  headDim: number,
  scores: Float32Array,
  out: Float32Array,
): void {
  const seq = pos + 1;
  const scale = attentionScale(headDim);
  const nRep = nHead / nKvHead;
  out.fill(0);
  for (let h = 0; h < nHead; h++) {
    const kvHead = Math.floor(h / nRep);
    const qOff = h * headDim;
    for (let t = 0; t < seq; t++) {
      const kOff = kvOffset(cache, layer, kvHead, t);
      let sum = 0;
      for (let d = 0; d < headDim; d++) {
        sum += (q[qOff + d] ?? 0) * (cache.k[kOff + d] ?? 0);
      }
      scores[t] = sum * scale;
    }
    const probs = scores.subarray(0, seq);
    backend.softmaxInPlace(probs);
    const oOff = h * headDim;
    for (let t = 0; t < seq; t++) {
      const vOff = kvOffset(cache, layer, kvHead, t);
      const p = probs[t] ?? 0;
      for (let d = 0; d < headDim; d++) {
        out[oOff + d] = (out[oOff + d] ?? 0) + p * (cache.v[vOff + d] ?? 0);
      }
    }
  }
}

/**
 * One decode step at `pos` for token id `token`. Writes K/V at `pos` and
 * attends over `0..=pos`. Returns logits `[n_vocab]` (the `out` buffer
 * if provided, otherwise the model's scratch logits).
 */
export function forward(
  model: Qwen3Model,
  token: number,
  pos: number,
  cache: KvCache,
  out?: Float32Array,
  opts?: ForwardOptions,
): Float32Array {
  const { config, weights, backend, scratch } = model;
  const nEmbd = config.embeddingLength;
  const nHead = config.headCount;
  const nKvHead = config.headCountKv;
  const headDim = config.keyLength;
  const nQ = qDim(config);
  const nKv = kvDim(config);
  const nFf = config.feedForwardLength;
  const vocab = config.vocabSize;
  const eps = config.rmsNormEps;
  const theta = config.ropeFreqBase;

  if (!Number.isInteger(token) || token < 0 || token >= vocab) {
    throw new Error(`token ${token} out of range 0..${vocab - 1}`);
  }
  if (pos < 0 || pos >= cache.nCtx) {
    throw new Error(`pos ${pos} out of range 0..${cache.nCtx - 1}`);
  }
  if (
    cache.nLayer !== config.blockCount ||
    cache.nKvHead !== nKvHead ||
    cache.headDim !== headDim ||
    cache.nCtx > scratch.scores.length
  ) {
    throw new Error("kv cache shape does not match model");
  }

  const logits = out ?? scratch.logits;
  if (logits.length !== vocab) {
    throw new Error(`logits length ${logits.length} != vocab ${vocab}`);
  }

  scratch.x.set(weights.tokenEmbd.subarray(token * nEmbd, token * nEmbd + nEmbd));

  const lastLayer = opts?.stopAfterLayer ?? config.blockCount - 1;
  for (let layer = 0; layer < config.blockCount; layer++) {
    if (layer > lastLayer) break;
    const w = weights.layers[layer];
    if (w === undefined) throw new Error(`missing layer ${layer}`);

    backend.rmsNorm(scratch.x, w.attnNorm, eps, scratch.xn);
    backend.gemv(w.wq, nQ, nEmbd, scratch.xn, scratch.q);
    backend.gemv(w.wk, nKv, nEmbd, scratch.xn, scratch.k);
    backend.gemv(w.wv, nKv, nEmbd, scratch.xn, scratch.v);

    rmsNormHeads(backend, scratch.q, nHead, headDim, w.qNorm, eps);
    rmsNormHeads(backend, scratch.k, nKvHead, headDim, w.kNorm, eps);
    backend.ropeNeoX(scratch.q, nHead, headDim, pos, theta);
    backend.ropeNeoX(scratch.k, nKvHead, headDim, pos, theta);

    writeKv(cache, layer, pos, scratch.k, scratch.v);
    gqa(backend, scratch.q, cache, layer, pos, nHead, nKvHead, headDim, scratch.scores, scratch.attn);

    backend.gemv(w.wo, nEmbd, nQ, scratch.attn, scratch.dx);
    addInPlace(scratch.x, scratch.dx);

    backend.rmsNorm(scratch.x, w.ffnNorm, eps, scratch.xn);
    backend.gemv(w.ffnGate, nFf, nEmbd, scratch.xn, scratch.gate);
    backend.gemv(w.ffnUp, nFf, nEmbd, scratch.xn, scratch.up);
    backend.siluInPlace(scratch.gate);
    mulInPlace(scratch.gate, scratch.up);
    backend.gemv(w.ffnDown, nEmbd, nFf, scratch.gate, scratch.dx);
    addInPlace(scratch.x, scratch.dx);
  }

  if (opts?.logits === false) {
    return logits;
  }

  backend.rmsNorm(scratch.x, weights.outputNorm, eps, scratch.xn);
  backend.gemv(weights.output, vocab, nEmbd, scratch.xn, logits);
  return logits;
}

/**
 * Decode-shaped prefill: one forward per prompt token. Only the last position
 * runs the tied lm_head. Returns last-position logits.
 */
export function prefill(
  model: Qwen3Model,
  tokens: readonly number[],
  cache: KvCache,
  out?: Float32Array,
  opts?: ForwardOptions,
): Float32Array {
  if (tokens.length === 0) {
    throw new Error("prompt is empty");
  }
  if (tokens.length > cache.nCtx) {
    throw new Error(`prompt length ${tokens.length} exceeds n_ctx ${cache.nCtx}`);
  }
  let logits = out ?? model.scratch.logits;
  for (let pos = 0; pos < tokens.length; pos++) {
    const tok = tokens[pos];
    if (tok === undefined) throw new Error(`missing token at pos ${pos}`);
    const last = pos === tokens.length - 1;
    logits = forward(model, tok, pos, cache, out, { ...opts, logits: last });
  }
  return logits;
}
