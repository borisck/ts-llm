/**
 * Scene X: identity-trap toggles on the tiny net.
 * Mutations reuse the Phase 5 backends; `forward()` stays the oracle.
 */

import type { MathBackend } from "../math/backend.ts";
import { naiveBackend } from "../math/naive.ts";
import { runTinyTrace, type JsonEvent, type JsonTensor, type RecordedTrace } from "./run.ts";
import { GOLDEN_LOGITS, TINY_TOKENS, tinyConfig } from "./tiny.ts";

export type TrapFlags = {
  skipQKNorm: boolean;
  interleavedRope: boolean;
  fakeHeadDim: boolean;
};

export const DEFAULT_TRAPS: TrapFlags = {
  skipQKNorm: false,
  interleavedRope: false,
  fakeHeadDim: false,
};

/** Llama-interleaved pairing `(2i, 2i+1)` — the NeoX-vs-interleaved trap. */
export function ropeInterleaved(
  qOrK: Float32Array,
  nHeads: number,
  headDim: number,
  pos: number,
  theta: number,
): void {
  if (headDim % 2 !== 0) {
    throw new Error(`RoPE head_dim ${headDim} must be even`);
  }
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

export function trapBackend(flags: TrapFlags): MathBackend {
  const headDim = tinyConfig().keyLength;
  return {
    ...naiveBackend,
    rmsNorm(x, weight, eps, out) {
      if (flags.skipQKNorm && x.length === headDim) {
        out.set(x);
        return;
      }
      naiveBackend.rmsNorm(x, weight, eps, out);
    },
    ropeNeoX: flags.interleavedRope ? ropeInterleaved : naiveBackend.ropeNeoX,
  };
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const n = Math.max(a.length, b.length);
  let m = 0;
  for (let i = 0; i < n; i++) {
    m = Math.max(m, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  }
  return m;
}

export function lastLogits(trace: RecordedTrace, pos?: number): number[] {
  for (let i = trace.events.length - 1; i >= 0; i--) {
    const e = trace.events[i];
    if (e === undefined || e.op !== "lm_head") continue;
    if (pos !== undefined && e.pos !== pos) continue;
    const data = e.tensors["scratch.logits"]?.data;
    if (data !== undefined) return data;
  }
  throw new Error("missing lm_head logits");
}

export function findEvent(trace: RecordedTrace, pos: number, op: string): JsonEvent | undefined {
  return trace.events.find((e) => e.pos === pos && e.op === op);
}

function tensorData(trace: RecordedTrace, pos: number, op: string, name: string): number[] {
  const data = findEvent(trace, pos, op)?.tensors[name]?.data;
  if (data === undefined) throw new Error(`missing ${op} ${name} at pos ${pos}`);
  return data;
}

function reshapeQkv(t: JsonTensor, trueDim: number, fakeDim: number): JsonTensor {
  if (t.shape.length !== 2 || t.shape[1] !== trueDim) return t;
  return { ...t, shape: [t.shape[0] ?? 0, fakeDim] };
}

function applyFakeHeadDim(trace: RecordedTrace, trueDim: number, fakeDim: number): RecordedTrace {
  const events = trace.events.map((e) => {
    const tensors: Record<string, JsonTensor> = {};
    let changed = false;
    for (const [k, v] of Object.entries(e.tensors)) {
      const next = reshapeQkv(v, trueDim, fakeDim);
      tensors[k] = next;
      if (next !== v) changed = true;
    }
    if (!changed) return e;
    return {
      ...e,
      tensors,
      note: `${e.note ?? ""}  fake head_dim=${fakeDim} (hidden/n_heads); data is still ${trueDim}-wide`.trim(),
    };
  });
  return { ...trace, events };
}

function annotateMutated(trace: RecordedTrace, flags: TrapFlags): RecordedTrace {
  if (!flags.skipQKNorm && !flags.interleavedRope) return trace;
  const events = trace.events.map((e) => {
    if (e.op === "qk_norm" && flags.skipQKNorm) {
      return { ...e, note: "SKIPPED per-head RMS on Q/K — omitted QK-Norm smear" };
    }
    if (e.op === "rope" && flags.interleavedRope) {
      return {
        ...e,
        note: "INTERLEAVED RoPE: pair (2i, 2i+1) instead of (i, i+d/2); identity at pos = 0",
      };
    }
    return e;
  });
  return { ...trace, events };
}

export type TrapTrace = {
  tokens: number[];
  flags: TrapFlags;
  healthy: RecordedTrace;
  mutated: RecordedTrace;
  /** L∞ last-pos logits mutated vs healthy (view-only traps stay 0). */
  logitsDiff: number;
  /** Isolated interleaved vs NeoX at pos = 0 (one token). Always ~0. */
  pos0RopeDiff: number;
  /** Isolated interleaved vs NeoX at last pos of `tokens` (needs ≥2 tokens). */
  pos1RopeDiff: number;
  trueHeadDim: number;
  fakeHeadDim: number;
  qHealthyShape: number[];
  qMutatedShape: number[];
  goldenDiff: number;
};

/**
 * Healthy tiny-net trace plus the same tokens under Scene X toggles.
 * Isolated RoPE diffs always compare NeoX vs interleaved, even if that
 * toggle is off, so the pos = 0 identity caption is a number.
 */
export function runTrapTrace(
  tokens: number[] = [...TINY_TOKENS],
  flags: Partial<TrapFlags> = {},
  opts: { gemv?: boolean } = {},
): TrapTrace {
  const f: TrapFlags = { ...DEFAULT_TRAPS, ...flags };
  const config = tinyConfig();
  const trueHeadDim = config.keyLength;
  const fakeHeadDim = config.embeddingLength / config.headCount;
  const gemv = opts.gemv === true;

  const healthy = runTinyTrace(tokens, { gemv });
  let mutated = runTinyTrace(tokens, { gemv, backend: trapBackend(f) });
  mutated = annotateMutated(mutated, f);
  if (f.fakeHeadDim) mutated = applyFakeHeadDim(mutated, trueHeadDim, fakeHeadDim);

  const pos0Tokens = [tokens[0] ?? 0];
  const interFlags: TrapFlags = { skipQKNorm: false, interleavedRope: true, fakeHeadDim: false };
  const healthy0 = runTinyTrace(pos0Tokens);
  const inter0 = runTinyTrace(pos0Tokens, { backend: trapBackend(interFlags) });
  const inter1 = tokens.length >= 2 ? runTinyTrace(tokens, { backend: trapBackend(interFlags) }) : inter0;

  const logitsDiff = maxAbsDiff(lastLogits(mutated), lastLogits(healthy));
  const pos0RopeDiff = maxAbsDiff(lastLogits(inter0), lastLogits(healthy0));
  const pos1RopeDiff = maxAbsDiff(lastLogits(inter1), lastLogits(healthy));
  const qHealthy = findEvent(healthy, tokens.length - 1, "gemv_q")?.tensors["scratch.q"]?.shape ?? [];
  const qMutated = findEvent(mutated, tokens.length - 1, "gemv_q")?.tensors["scratch.q"]?.shape ?? [];

  return {
    tokens: [...tokens],
    flags: f,
    healthy,
    mutated,
    logitsDiff,
    pos0RopeDiff,
    pos1RopeDiff,
    trueHeadDim,
    fakeHeadDim,
    qHealthyShape: [...qHealthy],
    qMutatedShape: [...qMutated],
    goldenDiff: maxAbsDiff(lastLogits(mutated), GOLDEN_LOGITS),
  };
}

export function qkNormSkipped(trace: TrapTrace, pos: number): boolean {
  if (!trace.flags.skipQKNorm) return false;
  const gemvQ = tensorData(trace.mutated, pos, "gemv_q", "scratch.q");
  const qk = tensorData(trace.mutated, pos, "qk_norm", "scratch.q");
  return maxAbsDiff(gemvQ, qk) === 0;
}
