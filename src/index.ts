/**
 * Public API: load a GGUF, prefill, generate.
 */

import { wasmBackend } from "./backend/wasm.ts";
import { openGguf } from "./gguf/reader.ts";
import type { MathBackend } from "./math/backend.ts";
import { naiveF32Backend } from "./math/naive.ts";
import { createQ8DotBackend, createQ8GemvBackend } from "./math/q8.ts";
import { qwen3ConfigFromGguf, type Qwen3Config } from "./model/config.ts";
import { createKvCache, type KvCache } from "./model/kv-cache.ts";
import {
  createQwen3Model,
  prefill,
  type ForwardOptions,
  type Qwen3Model,
} from "./model/qwen3.ts";
import { loadQwen3Weights, type WeightLoadProgress } from "./model/load-weights.ts";
import { loadTokenizer } from "./tokenizer/load.ts";
import type { Tokenizer } from "./tokenizer/bpe.ts";

export { wasmBackend } from "./backend/wasm.ts";
export { applyChatTemplate, splitThink } from "./chat.ts";
export type { ChatMessage, ChatRole, ChatTemplateOptions } from "./chat.ts";
export { generate, stopTokenIds, Utf8TokenDecoder } from "./generate.ts";
export type { GenerateOptions, GeneratedToken } from "./generate.ts";
export { OPENAPI } from "./openapi.ts";
export {
  createServer,
  engineFromLoaded,
  modelId,
  startServer,
} from "./server.ts";
export type {
  CreateServerOptions,
  InferenceParams,
  ServerDefaults,
  ServerEngine,
  StartedServer,
} from "./server.ts";
export { naiveBackend, naiveF32Backend } from "./math/naive.ts";
export { createQ8DotBackend, createQ8GemvBackend, q8DotBackend, q8GemvBackend } from "./math/q8.ts";

export const version = "0.0.1";

/** KV cache cap until generation needs more. GGUF context_length is 40960. */
export const DEFAULT_N_CTX = 512;

export type BackendName = "naive" | "q8" | "q8dot" | "wasm";

export type LoadOptions = {
  nCtx?: number;
  /**
   * Matmul backend. `"naive"` (default) dequantizes Q8_0 to f32 at load.
   * `"q8"` keeps packed Q8_0 and dequants one row per GEMV (same math, less RAM).
   * `"q8dot"` is the ggml-style integer vec_dot experiment.
   * `"wasm"` is an unimplemented stub.
   */
  backend?: MathBackend | BackendName;
  onProgress?: (p: WeightLoadProgress) => void;
};

export const BACKEND_NAMES: readonly BackendName[] = ["naive", "q8", "q8dot", "wasm"];

export function isBackendName(s: string): s is BackendName {
  return (BACKEND_NAMES as readonly string[]).includes(s);
}

function resolveBackend(backend: LoadOptions["backend"]): { math: MathBackend; keepQ8: boolean } {
  if (backend === undefined || backend === "naive") {
    return { math: naiveF32Backend, keepQ8: false };
  }
  if (backend === "q8") {
    return { math: createQ8GemvBackend(), keepQ8: true };
  }
  if (backend === "q8dot") {
    return { math: createQ8DotBackend(), keepQ8: true };
  }
  if (backend === "wasm") {
    return { math: wasmBackend, keepQ8: false };
  }
  return { math: backend, keepQ8: false };
}

export type LoadedModel = {
  path: string;
  config: Qwen3Config;
  tokenizer: Tokenizer;
  model: Qwen3Model;
  nCtx: number;
};

export function load(path: string, opts: LoadOptions = {}): LoadedModel {
  const file = openGguf(path);
  const config = qwen3ConfigFromGguf(file);
  const tokenizer = loadTokenizer(file);
  const nCtx = opts.nCtx ?? Math.min(DEFAULT_N_CTX, config.contextLength);
  if (!Number.isInteger(nCtx) || nCtx <= 0) {
    throw new Error(`n_ctx ${nCtx} must be a positive integer`);
  }
  const { math, keepQ8 } = resolveBackend(opts.backend);
  const weights = loadQwen3Weights(file, config, { onProgress: opts.onProgress, keepQ8 });
  const model = createQwen3Model(config, weights, math);
  return { path, config, tokenizer, model, nCtx };
}

export type PromptLogits = {
  tokens: number[];
  logits: Float32Array;
  cache: KvCache;
};

/** Tokenize a raw prompt and run prefill. Returns last-position logits. */
export function logitsForPrompt(
  loaded: LoadedModel,
  prompt: string,
  opts?: ForwardOptions,
): PromptLogits {
  const tokens = loaded.tokenizer.encode(prompt);
  if (tokens.length === 0) {
    throw new Error("prompt tokenizes to 0 tokens");
  }
  if (tokens.length > loaded.nCtx) {
    throw new Error(`prompt length ${tokens.length} exceeds n_ctx ${loaded.nCtx}`);
  }
  const cache = createKvCache(loaded.config, loaded.nCtx);
  const logits = Float32Array.from(prefill(loaded.model, tokens, cache, undefined, opts));
  return { tokens, logits, cache };
}

export type { MathBackend } from "./math/backend.ts";
export type { ForwardOptions, Qwen3Config, Qwen3Model, Tokenizer, WeightLoadProgress };
