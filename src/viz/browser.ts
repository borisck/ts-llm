/**
 * In-tab tiny-net entry. Bundled to viz/tiny-engine.js (esbuild, browser).
 * Must not import `fs`, GGUF, cli, or server.
 */

export { runTinyTrace } from "./run.ts";
export type { JsonEvent, JsonTensor, RecordedTrace, RunTinyOptions } from "./run.ts";
export {
  GEMV_OPS,
  SOFTMAX_FRAME_NAMES,
  gemvPrefixY,
  gemvRowDot,
  isGemvOp,
  softmaxFrames,
} from "./step-into.ts";
export type { GemvInto, GemvOp, SoftmaxFrame, SoftmaxFrameName } from "./step-into.ts";
export { GOLDEN_LOGITS, TINY_TOKENS, tinyConfig, tinyFill } from "./tiny.ts";
