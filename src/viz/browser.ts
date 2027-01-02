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
export { runTokenizeTrace, TOKENIZE_FIXTURES, QWEN2_SPLIT_PATTERN } from "./tokenize.ts";
export type { TokenizeEvent, TokenizeTrace } from "./tokenize.ts";
export { runSampleTrace } from "./sample-trace.ts";
export type { SampleEvent, SampleTrace } from "./sample-trace.ts";
export {
  packQ8Fixture,
  Q8_FIXTURE_QS,
  Q8_FIXTURE_SCALE_BITS,
  q8SynthRow,
  runQ8Trace,
} from "./q8-block.ts";
export type { Q8Event, Q8Trace } from "./q8-block.ts";
export { DEFAULT_TRAPS, runTrapTrace } from "./traps.ts";
export type { TrapFlags, TrapTrace } from "./traps.ts";
export {
  gemvWeightName,
  gemvXName,
  gemvYLabel,
  gqaIndex,
  qkvIndex,
  splitHead,
} from "./cell-tip.ts";
export type { CellTip } from "./cell-tip.ts";
export { explainOps, stepExplain } from "./explain.ts";
export type { IntoState, StepExplain, StepExplainInput } from "./explain.ts";
