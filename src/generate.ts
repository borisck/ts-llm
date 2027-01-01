/**
 * Prefill + decode loop. Yields one decoded piece per generated token.
 * `temp === 0` (default) is greedy argmax; otherwise temperature / top-k with a
 * seeded mulberry32 RNG. Stop tokens (EOS / EOT / <|im_end|> / <|endoftext|>)
 * are not emitted.
 */

import type { LoadedModel, PromptLogits } from "./index.ts";
import { createKvCache } from "./model/kv-cache.ts";
import { forward, prefill, type ForwardOptions } from "./model/qwen3.ts";
import { mulberry32, sample } from "./sample.ts";
import type { Tokenizer } from "./tokenizer/bpe.ts";

/** llama.cpp `is_eog` names that appear in Qwen3 (and common cousins). */
const EOG_TEXTS = ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end|>"] as const;

export type GeneratedToken = {
  id: number;
  piece: string;
};

export type GenerateOptions = ForwardOptions & {
  /** Max new tokens. Default 16. */
  n?: number;
  /** Extra stop ids on top of EOS / EOT / special EOG texts. */
  stop?: readonly number[];
  /**
   * Reuse a prefill already run for this prompt. Skips a second prefill so
   * the CLI can dump last-position logits without paying twice.
   */
  promptLogits?: PromptLogits;
  /** Temperature. 0 (default) is greedy argmax and ignores `seed`. */
  temp?: number;
  /** Keep the k highest logits before sampling. 0 (default) keeps the full vocab. */
  topK?: number;
  /** RNG seed for `temp > 0`. Default 0. Ignored when greedy. */
  seed?: number;
};

/** Incremental UTF-8 decoder for BPE byte pieces that may split a code point. */
export class Utf8TokenDecoder {
  private readonly decoder = new TextDecoder("utf-8");

  push(bytes: Uint8Array): string {
    return this.decoder.decode(bytes, { stream: true });
  }

  flush(): string {
    return this.decoder.decode();
  }
}

/** Token ids that end generation, matching llama.cpp's EOG set for this vocab. */
export function stopTokenIds(tokenizer: Tokenizer): Set<number> {
  const ids = new Set<number>();
  if (tokenizer.eosTokenId !== undefined) ids.add(tokenizer.eosTokenId);
  if (tokenizer.eotTokenId !== undefined) ids.add(tokenizer.eotTokenId);
  for (const text of EOG_TEXTS) {
    const id = tokenizer.tokens.indexOf(text);
    if (id >= 0) ids.add(id);
  }
  return ids;
}

function prefillPrompt(loaded: LoadedModel, prompt: string, opts?: ForwardOptions): PromptLogits {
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

/**
 * Prefill the raw prompt, then decode up to `n` tokens.
 * EOS / EOT are not yielded. Pieces use streaming UTF-8 (a piece may be empty
 * until a multi-byte character completes).
 */
export async function* generate(
  loaded: LoadedModel,
  prompt: string,
  opts: GenerateOptions = {},
): AsyncGenerator<GeneratedToken, void, undefined> {
  const n = opts.n ?? 16;
  if (!Number.isInteger(n) || n < 0) {
    throw new Error(`n ${n} must be a non-negative integer`);
  }

  const temp = opts.temp ?? 0;
  const k = opts.topK ?? 0;
  const seed = opts.seed ?? 0;
  if (!Number.isFinite(temp) || temp < 0) {
    throw new Error(`temp ${temp} must be a non-negative number`);
  }
  if (!Number.isInteger(k) || k < 0) {
    throw new Error(`topK ${k} must be a non-negative integer`);
  }
  if (!Number.isInteger(seed)) {
    throw new Error(`seed ${seed} must be an integer`);
  }
  const rng = temp === 0 ? () => 0 : mulberry32(seed);

  const started = opts.promptLogits ?? prefillPrompt(loaded, prompt, opts);
  const { cache } = started;
  let logits = started.logits;
  let pos = started.tokens.length;

  const stop = stopTokenIds(loaded.tokenizer);
  for (const id of opts.stop ?? []) stop.add(id);

  const decoder = new Utf8TokenDecoder();
  const forwardOpts: ForwardOptions = { stopAfterLayer: opts.stopAfterLayer };

  for (let i = 0; i < n; i++) {
    const id = sample(logits, rng, { temp, topK: k });
    if (stop.has(id)) break;

    const piece = decoder.push(loaded.tokenizer.tokenBytes(id));
    yield { id, piece };

    if (i === n - 1) break;
    if (pos >= loaded.nCtx) break;
    logits = forward(loaded.model, id, pos, cache, undefined, forwardOpts);
    pos++;
  }
}
