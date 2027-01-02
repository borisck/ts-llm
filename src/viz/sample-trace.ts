/**
 * Scene S: temperature / top-k / seeded inverse-CDF on tiny-net logits.
 * Uses `sample()` for the id; frames are a teaching walk of the same math.
 */

import { softmaxInPlace } from "../math/naive.ts";
import { argmax, mulberry32, sample, topK } from "../sample.ts";

export type SampleOptions = {
  temp?: number;
  topK?: number;
  seed?: number;
};

export type SampleOp = "logits" | "scale" | "topk" | "softmax" | "dart" | "pick";

export type DartFrame = {
  i: number;
  acc: number;
  landed: boolean;
};

export type SampleEvent = {
  t: number;
  scope: "sample";
  op: SampleOp;
  pos: number;
  token: number;
  note?: string;
  tensors: Record<string, { name: string; shape: number[]; data: number[]; min: number; max: number }>;
  logits?: number[];
  scaled?: number[];
  kept?: boolean[];
  probs?: number[];
  cdf?: number[];
  u?: number;
  winner?: number;
  dart?: DartFrame[];
  grey?: boolean[];
};

export type SampleTrace = {
  greedyId: number;
  sampledId: number;
  temp: number;
  topK: number;
  seed: number;
  u?: number;
  rngCalled: boolean;
  events: SampleEvent[];
};

function stats(name: string, data: ArrayLike<number>) {
  let min = Infinity;
  let max = -Infinity;
  for (let i = 0; i < data.length; i++) {
    const v = data[i] ?? 0;
    if (v < min) min = v;
    if (v > max) max = v;
  }
  if (data.length === 0) {
    min = 0;
    max = 0;
  }
  return { name, shape: [data.length], data: Array.from(data), min, max };
}

function dartFrames(probs: ArrayLike<number>, u: number): DartFrame[] {
  const frames: DartFrame[] = [];
  let acc = 0;
  let landed = false;
  for (let i = 0; i < probs.length; i++) {
    acc += probs[i] ?? 0;
    const hit = !landed && u < acc;
    if (hit) landed = true;
    frames.push({ i, acc, landed: hit });
    if (hit) break;
  }
  if (!landed && frames.length > 0) {
    const last = frames[frames.length - 1];
    if (last !== undefined) last.landed = true;
  }
  return frames;
}

/**
 * Trace one sample of `logits`. `temp === 0` is argmax and does not call the RNG.
 * `sampledId` equals `sample(logits, mulberry32(seed), { temp, topK })`.
 */
export function runSampleTrace(logits: ArrayLike<number>, opts: SampleOptions = {}): SampleTrace {
  const temp = opts.temp ?? 0;
  const k = opts.topK ?? 0;
  const seed = opts.seed ?? 0;
  const buf = Float32Array.from(logits);
  const greedyId = argmax(buf);
  const rng = temp === 0 ? () => 0 : mulberry32(seed);
  const sampledId = sample(buf, rng, { temp, topK: k });

  const events: SampleEvent[] = [];
  const push = (e: Omit<SampleEvent, "t" | "scope" | "pos" | "token">): void => {
    events.push({ t: events.length, scope: "sample", pos: 0, token: 0, ...e });
  };

  push({
    op: "logits",
    note: "scratch.logits  16-wide tiny vocab",
    tensors: { "scratch.logits": stats("scratch.logits", buf) },
    logits: Array.from(buf),
    winner: greedyId,
  });

  if (temp === 0) {
    push({
      op: "pick",
      note: "temp = 0: argmax, ties keep the smallest index  RNG is not called",
      tensors: { "scratch.logits": stats("scratch.logits", buf) },
      logits: Array.from(buf),
      winner: greedyId,
    });
    return {
      greedyId,
      sampledId,
      temp,
      topK: k,
      seed,
      rngCalled: false,
      events,
    };
  }

  const keep = new Array<boolean>(buf.length).fill(true);
  let workIds: number[] = [];
  let workLogits: number[] = [];

  if (k > 0 && k < buf.length) {
    const rows = topK(buf, k);
    const keptIds = new Set(rows.map((r) => r.id));
    for (let i = 0; i < buf.length; i++) keep[i] = keptIds.has(i);
    workIds = rows.map((r) => r.id);
    workLogits = rows.map((r) => r.logit);
    push({
      op: "topk",
      note: `top-k = ${k}  dropped ids greyed  top-k = 1 equals greedy`,
      tensors: { "scratch.logits": stats("scratch.logits", buf) },
      logits: Array.from(buf),
      kept: keep,
      grey: keep.map((v) => !v),
      winner: greedyId,
    });
  } else {
    workIds = Array.from({ length: buf.length }, (_, i) => i);
    workLogits = Array.from(buf);
  }

  const scaled = Float32Array.from(workLogits, (v) => v / temp);
  const scaledFull = new Float32Array(buf.length);
  for (let i = 0; i < workIds.length; i++) {
    const id = workIds[i];
    if (id !== undefined) scaledFull[id] = scaled[i] ?? 0;
  }
  push({
    op: "scale",
    note: `logits / temp  temp = ${temp}  seed ${seed} first draw is mulberry32`,
    tensors: { scaled: stats("scaled", scaledFull) },
    scaled: Array.from(scaledFull),
    kept: keep,
    grey: keep.map((v) => !v),
  });

  const probsWork = Float32Array.from(scaled);
  softmaxInPlace(probsWork);
  const probsFull = new Float32Array(buf.length);
  for (let i = 0; i < workIds.length; i++) {
    const id = workIds[i];
    if (id !== undefined) probsFull[id] = probsWork[i] ?? 0;
  }
  push({
    op: "softmax",
    note: "softmax on the kept set",
    tensors: { probs: stats("probs", probsFull) },
    probs: Array.from(probsFull),
    kept: keep,
    grey: keep.map((v) => !v),
  });

  const dartRng = mulberry32(seed);
  const u = dartRng();
  const cdf = new Float32Array(buf.length);
  let acc = 0;
  for (let i = 0; i < buf.length; i++) {
    acc += probsFull[i] ?? 0;
    cdf[i] = acc;
  }
  const dart = dartFrames(probsWork, u);
  // Map dart indices from the kept set back to vocab ids.
  const dartMapped: DartFrame[] = dart.map((d) => ({
    i: workIds[d.i] ?? d.i,
    acc: d.acc,
    landed: d.landed,
  }));

  push({
    op: "dart",
    note: `u = mulberry32(${seed})() = ${u.toFixed(10)}  inverse-CDF`,
    tensors: { cdf: stats("cdf", cdf) },
    probs: Array.from(probsFull),
    cdf: Array.from(cdf),
    u,
    winner: sampledId,
    dart: dartMapped,
    kept: keep,
    grey: keep.map((v) => !v),
  });

  push({
    op: "pick",
    note: `sampled t${sampledId}  greedy would be t${greedyId}`,
    tensors: { "scratch.logits": stats("scratch.logits", buf) },
    logits: Array.from(buf),
    winner: sampledId,
    u,
  });

  return {
    greedyId,
    sampledId,
    temp,
    topK: k,
    seed,
    u,
    rngCalled: true,
    events,
  };
}
