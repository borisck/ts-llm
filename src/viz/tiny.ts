/**
 * Phase 5 tiny net used as the visualisation teaching surface.
 * Shared by tests, the V1 recorder, and the V2 in-tab bundle.
 * Not imported by `forward()`.
 */
import type { Qwen3Config } from "../model/config.ts";

export const TINY_TOKENS = [3, 7] as const;

export function tinyConfig(overrides: Partial<Qwen3Config> = {}): Qwen3Config {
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
export function tinyFill(i: number, name: string): number {
  if (name.includes("norm")) {
    return Math.fround(1 + 0.25 * Math.sin(i + 1));
  }
  return Math.fround(0.2 * Math.sin(i + 1));
}

// Second decode step of tokens [3, 7]. QK-Norm and RoPE are invisible at
// seq_len=1, so the fixture is the 2nd step.
export const GOLDEN_LOGITS = Float32Array.from([
  -0.2643255889415741, -0.4537205696105957, -0.492683082818985, -0.3682948648929596,
  -0.12179724127054214, 0.16508261859416962, 0.397228866815567, 0.49767249822616577,
  0.4331112205982208, 0.22495052218437195, -0.057793278247117996, -0.3213755190372467,
  -0.4784046411514282, -0.47681716084480286, -0.31713932752609253, -0.052312955260276794,
]);
