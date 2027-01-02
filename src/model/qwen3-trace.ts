/**
 * Traced sibling of `forward()`. Same math, plus a sink event after each
 * named op. Identity stays on `forward()`; this path is allowed to be slower.
 */
import { attentionScale } from "../math/backend.ts";
import { logitsDigest } from "../sample.ts";
import { kvOffset, writeKv, type KvCache } from "./kv-cache.ts";
import { copyWeightRow, qDim, kvDim } from "./weights.ts";
import { type ForwardOptions, type Qwen3Model } from "./qwen3.ts";

export type TraceScope = "tokenize" | "prefill" | "decode" | "sample" | "quant";

export type TensorView = {
  name: string;
  shape: number[];
  data?: Float32Array;
  min: number;
  max: number;
  mean: number;
  rms: number;
  argmax?: number;
  hash?: string;
  preview?: number[];
};

export type TraceEventInput = {
  scope: TraceScope;
  op: string;
  layer?: number;
  pos: number;
  token: number;
  tensors: Record<string, TensorView>;
  note?: string;
};

export type TraceEvent = TraceEventInput & { t: number };

export type TraceSink = {
  emit(event: TraceEventInput): void;
};

/** Collect events and stamp monotonic `t` across calls. */
export function createTraceSink(): TraceSink & { readonly events: TraceEvent[] } {
  const events: TraceEvent[] = [];
  return {
    events,
    emit(event) {
      events.push({ t: events.length, ...event });
    },
  };
}

function view(name: string, buf: ArrayLike<number>, shape: number[], extra?: Partial<TensorView>): TensorView {
  const n = buf.length;
  let cells = 1;
  for (const d of shape) cells *= d;
  if (cells !== n) {
    throw new Error(`${name}: shape [${shape.join(", ")}] has ${cells} cells, data has ${n}`);
  }
  const data = new Float32Array(n);
  if (n === 0) {
    return {
      name,
      shape,
      data,
      min: 0,
      max: 0,
      mean: 0,
      rms: 0,
      argmax: 0,
      preview: [],
      ...extra,
    };
  }
  let min = Infinity;
  let max = -Infinity;
  let sum = 0;
  let sumsq = 0;
  let argmax = 0;
  for (let i = 0; i < n; i++) {
    const v = buf[i] ?? 0;
    data[i] = v;
    if (v < min) min = v;
    if (v > max) {
      max = v;
      argmax = i;
    }
    sum += v;
    sumsq += v * v;
  }
  const previewLen = Math.min(8, n);
  const preview: number[] = [];
  for (let i = 0; i < previewLen; i++) preview.push(data[i] ?? 0);
  return {
    name,
    shape,
    data,
    min,
    max,
    mean: sum / n,
    rms: Math.sqrt(sumsq / n),
    argmax,
    preview,
    ...extra,
  };
}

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

function rmsNormHeads(
  backend: Qwen3Model["backend"],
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

/** Same GQA as `forward()`, plus raw/softmax scores for every head. */
function gqaTraced(
  backend: Qwen3Model["backend"],
  q: Float32Array,
  cache: KvCache,
  layer: number,
  pos: number,
  nHead: number,
  nKvHead: number,
  headDim: number,
  scores: Float32Array,
  out: Float32Array,
): { raw: Float32Array; probs: Float32Array } {
  const seq = pos + 1;
  const scale = attentionScale(headDim);
  const nRep = nHead / nKvHead;
  out.fill(0);
  const raw = new Float32Array(nHead * seq);
  const probsOut = new Float32Array(nHead * seq);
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
    raw.set(scores.subarray(0, seq), h * seq);
    const probs = scores.subarray(0, seq);
    backend.softmaxInPlace(probs);
    probsOut.set(probs, h * seq);
    const oOff = h * headDim;
    for (let t = 0; t < seq; t++) {
      const vOff = kvOffset(cache, layer, kvHead, t);
      const p = probs[t] ?? 0;
      for (let d = 0; d < headDim; d++) {
        out[oOff + d] = (out[oOff + d] ?? 0) + p * (cache.v[vOff + d] ?? 0);
      }
    }
  }
  return { raw, probs: probsOut };
}

/**
 * One decode step at `pos` for token id `token`, identical to `forward()`,
 * emitting one event per op after the buffer is written.
 */
export function forwardTraced(
  model: Qwen3Model,
  token: number,
  pos: number,
  cache: KvCache,
  sink: TraceSink,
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
  const scope: TraceScope = opts?.logits === false ? "prefill" : "decode";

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

  const emit = (
    op: string,
    tensors: Record<string, TensorView>,
    extra?: { layer?: number; note?: string },
  ): void => {
    sink.emit({ scope, op, pos, token, tensors, ...extra });
  };

  copyWeightRow(weights.tokenEmbd, token, nEmbd, scratch.x);
  emit("embed", { "scratch.x": view("scratch.x", scratch.x, [nEmbd]) }, {
    note: "copyWeightRow of token_embd; row index = token id",
  });

  const lastLayer = opts?.stopAfterLayer ?? config.blockCount - 1;
  for (let layer = 0; layer < config.blockCount; layer++) {
    if (layer > lastLayer) break;
    const w = weights.layers[layer];
    if (w === undefined) throw new Error(`missing layer ${layer}`);

    backend.rmsNorm(scratch.x, w.attnNorm, eps, scratch.xn);
    emit(
      "rms_attn",
      {
        "scratch.x": view("scratch.x", scratch.x, [nEmbd]),
        "scratch.xn": view("scratch.xn", scratch.xn, [nEmbd]),
      },
      { layer, note: "RMSNorm residual before attention; last dim is hidden, not head_dim" },
    );

    backend.gemv(w.wq, nQ, nEmbd, scratch.xn, scratch.q);
    emit(
      "gemv_q",
      { "scratch.q": view("scratch.q", scratch.q, [nHead, headDim]) },
      { layer, note: "n @ Wq; rows = n_head * head_dim, not hidden" },
    );

    backend.gemv(w.wk, nKv, nEmbd, scratch.xn, scratch.k);
    emit(
      "gemv_k",
      { "scratch.k": view("scratch.k", scratch.k, [nKvHead, headDim]) },
      { layer, note: "n @ Wk; GQA so rows = n_kv_head * head_dim" },
    );

    backend.gemv(w.wv, nKv, nEmbd, scratch.xn, scratch.v);
    emit(
      "gemv_v",
      { "scratch.v": view("scratch.v", scratch.v, [nKvHead, headDim]) },
      { layer, note: "n @ Wv" },
    );

    rmsNormHeads(backend, scratch.q, nHead, headDim, w.qNorm, eps);
    rmsNormHeads(backend, scratch.k, nKvHead, headDim, w.kNorm, eps);
    emit(
      "qk_norm",
      {
        "scratch.q": view("scratch.q", scratch.q, [nHead, headDim]),
        "scratch.k": view("scratch.k", scratch.k, [nKvHead, headDim]),
      },
      { layer, note: "per-head RMSNorm on Q and K; weight length is head_dim, before RoPE" },
    );

    backend.ropeNeoX(scratch.q, nHead, headDim, pos, theta);
    backend.ropeNeoX(scratch.k, nKvHead, headDim, pos, theta);
    emit(
      "rope",
      {
        "scratch.q": view("scratch.q", scratch.q, [nHead, headDim]),
        "scratch.k": view("scratch.k", scratch.k, [nKvHead, headDim]),
      },
      { layer, note: "NeoX RoPE: pair i with i + head_dim/2; identity at pos = 0" },
    );

    writeKv(cache, layer, pos, scratch.k, scratch.v);
    emit(
      "kv_write",
      {
        "scratch.k": view("scratch.k", scratch.k, [nKvHead, headDim]),
        "scratch.v": view("scratch.v", scratch.v, [nKvHead, headDim]),
      },
      { layer, note: "packed offset ((layer * nKv + h) * nCtx + pos) * head_dim" },
    );

    const seq = pos + 1;
    const { raw, probs } = gqaTraced(
      backend,
      scratch.q,
      cache,
      layer,
      pos,
      nHead,
      nKvHead,
      headDim,
      scratch.scores,
      scratch.attn,
    );
    emit(
      "gqa",
      {
        "scratch.q": view("scratch.q", scratch.q, [nHead, headDim]),
        "scratch.attn": view("scratch.attn", scratch.attn, [nHead, headDim]),
        scores: view("scores", raw, [nHead, seq]),
        probs: view("probs", probs, [nHead, seq]),
      },
      {
        layer,
        note: `GQA: head h reads KV floor(h / ${nHead / nKvHead}); scale 1/√${headDim}; causal 0..${pos}`,
      },
    );

    backend.gemv(w.wo, nEmbd, nQ, scratch.attn, scratch.dx);
    addInPlace(scratch.x, scratch.dx);
    emit(
      "residual_attn",
      {
        "scratch.dx": view("scratch.dx", scratch.dx, [nEmbd]),
        "scratch.x": view("scratch.x", scratch.x, [nEmbd]),
        "scratch.attn": view("scratch.attn", scratch.attn, [nHead, headDim]),
      },
      { layer, note: "x = x + attn @ Wo; most of x survives the skip" },
    );

    backend.rmsNorm(scratch.x, w.ffnNorm, eps, scratch.xn);
    emit(
      "rms_ffn",
      {
        "scratch.x": view("scratch.x", scratch.x, [nEmbd]),
        "scratch.xn": view("scratch.xn", scratch.xn, [nEmbd]),
      },
      { layer, note: "RMSNorm residual before SwiGLU" },
    );

    backend.gemv(w.ffnGate, nFf, nEmbd, scratch.xn, scratch.gate);
    backend.gemv(w.ffnUp, nFf, nEmbd, scratch.xn, scratch.up);
    const gatePre = Float32Array.from(scratch.gate);
    backend.siluInPlace(scratch.gate);
    const gateSilu = Float32Array.from(scratch.gate);
    mulInPlace(scratch.gate, scratch.up);
    const product = Float32Array.from(scratch.gate);
    backend.gemv(w.ffnDown, nEmbd, nFf, scratch.gate, scratch.dx);
    addInPlace(scratch.x, scratch.dx);
    emit(
      "swiglu",
      {
        gate: view("gate", gatePre, [nFf]),
        silu: view("silu", gateSilu, [nFf]),
        "scratch.up": view("scratch.up", scratch.up, [nFf]),
        product: view("product", product, [nFf]),
        "scratch.dx": view("scratch.dx", scratch.dx, [nEmbd]),
        "scratch.x": view("scratch.x", scratch.x, [nEmbd]),
      },
      { layer, note: "x = x + Wdown @ (SiLU(n @ Wgate) * (n @ Wup))" },
    );
  }

  if (opts?.logits === false) {
    return logits;
  }

  backend.rmsNorm(scratch.x, weights.outputNorm, eps, scratch.xn);
  emit(
    "rms_out",
    {
      "scratch.x": view("scratch.x", scratch.x, [nEmbd]),
      "scratch.xn": view("scratch.xn", scratch.xn, [nEmbd]),
    },
    { note: "final RMSNorm before tied lm_head" },
  );

  backend.gemv(weights.output, vocab, nEmbd, scratch.xn, logits);
  const logitsView = view("scratch.logits", logits, [vocab], { hash: logitsDigest(logits).hash });
  emit(
    "lm_head",
    { "scratch.logits": logitsView, "scratch.xn": view("scratch.xn", scratch.xn, [nEmbd]) },
    { note: "tied: same memory as token_embd; GEMV is x @ W.T" },
  );
  return logits;
}
