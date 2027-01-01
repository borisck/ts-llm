/**
 * Public API: load a GGUF, prefill, generate.
 */

import { openGguf } from "./gguf/reader.ts";
import type { MathBackend } from "./math/backend.ts";
import { qwen3ConfigFromGguf, type Qwen3Config } from "./model/config.ts";
import { createKvCache, type KvCache } from "./model/kv-cache.ts";
import {
  createQwen3Model,
  prefill,
  type ForwardOptions,
  type Qwen3Model,
} from "./model/qwen3.ts";
import { loadQwen3Weights, type WeightLoadProgress } from "./model/weights.ts";
import { loadTokenizer, type Tokenizer } from "./tokenizer/bpe.ts";

export { applyChatTemplate, splitThink } from "./chat.ts";
export type { ChatMessage, ChatRole, ChatTemplateOptions } from "./chat.ts";
export { generate, stopTokenIds, Utf8TokenDecoder } from "./generate.ts";
export type { GenerateOptions, GeneratedToken } from "./generate.ts";

export const version = "0.0.1";

/** KV cache cap until generation needs more. GGUF context_length is 40960. */
export const DEFAULT_N_CTX = 512;

export type LoadOptions = {
  nCtx?: number;
  backend?: MathBackend;
  onProgress?: (p: WeightLoadProgress) => void;
};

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
  const weights = loadQwen3Weights(file, config, { onProgress: opts.onProgress });
  const model = createQwen3Model(config, weights, opts.backend);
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

export type { ForwardOptions, Qwen3Config, Qwen3Model, Tokenizer, WeightLoadProgress };
