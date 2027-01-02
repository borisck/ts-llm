/**
 * Run the tiny net in-process: prefill + last-token decode + greedy sample.
 * No `fs`, no GGUF. Shared by the V1 recorder and the V2 in-tab bundle.
 */

import { isQ8Matrix, type GemvMatrix, type MathBackend } from "../math/backend.ts";
import { createKvCache } from "../model/kv-cache.ts";
import { createQwen3Model, type Qwen3Model } from "../model/qwen3.ts";
import {
  createTraceSink,
  forwardTraced,
  type TensorView,
  type TraceEvent,
} from "../model/qwen3-trace.ts";
import { kvDim, qDim, allocQwen3Weights } from "../model/weights.ts";
import { argmax, logitsDigest } from "../sample.ts";
import { GOLDEN_LOGITS, tinyConfig, tinyFill } from "./tiny.ts";
import { isGemvOp, type GemvInto } from "./step-into.ts";

export type JsonTensor = {
  name: string;
  shape: number[];
  data?: number[];
  min: number;
  max: number;
  mean: number;
  rms: number;
  argmax?: number;
  hash?: string;
  preview?: number[];
};

export type JsonEvent = {
  t: number;
  scope: TraceEvent["scope"];
  op: string;
  layer?: number;
  pos: number;
  token: number;
  tensors: Record<string, JsonTensor>;
  note?: string;
  gemv?: GemvInto;
};

export type RecordedTrace = {
  v: 1;
  tokens: number[];
  config: {
    contextLength: number;
    embeddingLength: number;
    blockCount: number;
    feedForwardLength: number;
    headCount: number;
    headCountKv: number;
    keyLength: number;
    rmsNormEps: number;
    ropeFreqBase: number;
    vocabSize: number;
  };
  goldenLogits: number[];
  goldenHash: string;
  sampledId: number;
  events: JsonEvent[];
};

export type RunTinyOptions = {
  /** Attach A/x/y on GEMV events for step-into. Default false (V1 JSON). */
  gemv?: boolean;
  /** Mutated kernels for Scene X. Default naive f32. Identity path stays naive. */
  backend?: MathBackend;
};

function tensorToJson(v: TensorView): JsonTensor {
  return {
    name: v.name,
    shape: v.shape,
    data: v.data !== undefined ? Array.from(v.data) : undefined,
    min: v.min,
    max: v.max,
    mean: v.mean,
    rms: v.rms,
    argmax: v.argmax,
    hash: v.hash,
    preview: v.preview,
  };
}

function eventToJson(e: TraceEvent): JsonEvent {
  const tensors: Record<string, JsonTensor> = {};
  for (const [k, v] of Object.entries(e.tensors)) {
    tensors[k] = tensorToJson(v);
  }
  return {
    t: e.t,
    scope: e.scope,
    op: e.op,
    layer: e.layer,
    pos: e.pos,
    token: e.token,
    tensors,
    note: e.note,
  };
}

function requireF32(A: GemvMatrix, name: string): Float32Array {
  if (isQ8Matrix(A)) {
    throw new Error(`${name}: tiny GEMV step-into needs f32 weights`);
  }
  return A;
}

function findData(events: JsonEvent[], i: number, op: string, name: string): number[] {
  const pos = events[i]?.pos;
  for (let j = i; j >= 0; j--) {
    const e = events[j];
    if (e === undefined || e.pos !== pos) break;
    if (e.op === op) {
      const data = e.tensors[name]?.data;
      if (data !== undefined) return data;
    }
  }
  throw new Error(`missing ${op} ${name} before event ${i}`);
}

function attachGemv(model: Qwen3Model, events: JsonEvent[]): void {
  const nEmbd = model.config.embeddingLength;
  const nQ = qDim(model.config);
  const nKv = kvDim(model.config);
  const vocab = model.config.vocabSize;

  for (let i = 0; i < events.length; i++) {
    const e = events[i];
    if (e === undefined || !isGemvOp(e.op)) continue;
    const y =
      e.op === "lm_head" ? e.tensors["scratch.logits"]?.data : e.tensors[`scratch.${e.op.slice(-1)}`]?.data;
    if (y === undefined) {
      throw new Error(`missing GEMV output on ${e.op} at t=${e.t}`);
    }

    if (e.op === "lm_head") {
      const x = findData(events, i, "rms_out", "scratch.xn");
      e.gemv = {
        rows: vocab,
        cols: nEmbd,
        A: Array.from(requireF32(model.weights.output, "output")),
        x,
        y,
      };
      continue;
    }

    const layer = e.layer ?? 0;
    const w = model.weights.layers[layer];
    if (w === undefined) throw new Error(`missing layer ${layer}`);
    const x = findData(events, i, "rms_attn", "scratch.xn");
    const spec =
      e.op === "gemv_q"
        ? { A: w.wq, rows: nQ, name: "attn_q" }
        : e.op === "gemv_k"
          ? { A: w.wk, rows: nKv, name: "attn_k" }
          : { A: w.wv, rows: nKv, name: "attn_v" };
    e.gemv = {
      rows: spec.rows,
      cols: nEmbd,
      A: Array.from(requireF32(spec.A, spec.name)),
      x,
      y,
    };
  }
}

/**
 * Prefill tokens `0..n-2` (no logits), decode the last token, greedy sample.
 * Default tokens are whatever the caller passes; V1 uses `[3, 7]`.
 */
export function runTinyTrace(tokens: number[], opts: RunTinyOptions = {}): RecordedTrace {
  const config = tinyConfig();
  if (tokens.length < 1 || tokens.length > config.contextLength) {
    throw new Error(`need 1..${config.contextLength} tokens, got ${tokens.length}`);
  }
  for (const t of tokens) {
    if (!Number.isInteger(t) || t < 0 || t >= config.vocabSize) {
      throw new Error(`token ${t} out of range 0..${config.vocabSize - 1}`);
    }
  }

  const weights = allocQwen3Weights(config, tinyFill);
  const model = createQwen3Model(config, weights, opts.backend);
  const cache = createKvCache(config);
  const sink = createTraceSink();
  const out = new Float32Array(config.vocabSize);

  for (let pos = 0; pos < tokens.length; pos++) {
    const token = tokens[pos];
    if (token === undefined) throw new Error("tokens");
    const last = pos === tokens.length - 1;
    forwardTraced(model, token, pos, cache, sink, out, last ? undefined : { logits: false });
  }

  let lm: TraceEvent | undefined;
  for (let i = sink.events.length - 1; i >= 0; i--) {
    const e = sink.events[i];
    if (e?.op === "lm_head") {
      lm = e;
      break;
    }
  }
  const logitsView = lm?.tensors["scratch.logits"];
  const logits = logitsView?.data;
  if (logitsView === undefined || logits === undefined) {
    throw new Error("missing lm_head logits in trace");
  }
  const sampledId = argmax(logits);
  const lastPos = tokens.length - 1;
  const lastToken = tokens[lastPos];
  if (lastToken === undefined) throw new Error("tokens");

  sink.emit({
    scope: "sample",
    op: "sample",
    pos: lastPos,
    token: lastToken,
    tensors: { "scratch.logits": logitsView },
    note: `temp = 0: argmax, ties keep the smallest index → t${sampledId}`,
  });

  const events = sink.events.map(eventToJson);
  if (opts.gemv === true) attachGemv(model, events);

  return {
    v: 1,
    tokens: [...tokens],
    config: {
      contextLength: config.contextLength,
      embeddingLength: config.embeddingLength,
      blockCount: config.blockCount,
      feedForwardLength: config.feedForwardLength,
      headCount: config.headCount,
      headCountKv: config.headCountKv,
      keyLength: config.keyLength,
      rmsNormEps: config.rmsNormEps,
      ropeFreqBase: config.ropeFreqBase,
      vocabSize: config.vocabSize,
    },
    goldenLogits: Array.from(GOLDEN_LOGITS),
    goldenHash: logitsDigest(GOLDEN_LOGITS).hash,
    sampledId,
    events,
  };
}
