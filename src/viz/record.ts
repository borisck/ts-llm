/**
 * Record a tiny-net trace as JSON for the static V1 page.
 * Prefill token 3 (no logits), decode token 7, then greedy sample.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { createKvCache } from "../model/kv-cache.ts";
import { createQwen3Model } from "../model/qwen3.ts";
import {
  createTraceSink,
  forwardTraced,
  type TensorView,
  type TraceEvent,
} from "../model/qwen3-trace.ts";
import { allocQwen3Weights } from "../model/weights.ts";
import { argmax, logitsDigest } from "../sample.ts";
import { GOLDEN_LOGITS, TINY_TOKENS, tinyConfig, tinyFill } from "./tiny.ts";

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

export function recordedTracePath(): string {
  const here = path.dirname(fileURLToPath(import.meta.url));
  return path.join(here, "..", "..", "viz", "trace-tiny.json");
}

export function recordTinyTrace(): RecordedTrace {
  const config = tinyConfig();
  const weights = allocQwen3Weights(config, tinyFill);
  const model = createQwen3Model(config, weights);
  const cache = createKvCache(config);
  const sink = createTraceSink();
  const out = new Float32Array(config.vocabSize);
  const [t0, t1] = TINY_TOKENS;
  if (t0 === undefined || t1 === undefined) throw new Error("TINY_TOKENS");

  forwardTraced(model, t0, 0, cache, sink, out, { logits: false });
  forwardTraced(model, t1, 1, cache, sink, out);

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

  sink.emit({
    scope: "sample",
    op: "sample",
    pos: 1,
    token: t1,
    tensors: { "scratch.logits": logitsView },
    note: `temp = 0: argmax, ties keep the smallest index → t${sampledId}`,
  });

  return {
    v: 1,
    tokens: [...TINY_TOKENS],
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
    events: sink.events.map(eventToJson),
  };
}

export function writeTinyTrace(file = recordedTracePath()): string {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, `${JSON.stringify(recordTinyTrace())}\n`);
  return file;
}

const entry = process.argv[1];
if (entry !== undefined && import.meta.url === pathToFileURL(entry).href) {
  const file = writeTinyTrace();
  console.log(`wrote ${file}`);
}
