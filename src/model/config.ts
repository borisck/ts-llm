import {
  metadataArray,
  metadataNumber,
  metadataString,
  type GgufFile,
} from "../gguf/reader.ts";

export type Qwen3Config = {
  architecture: "qwen3";
  name: string | undefined;
  contextLength: number;
  embeddingLength: number;
  blockCount: number;
  feedForwardLength: number;
  headCount: number;
  headCountKv: number;
  /** Q/K head width. Qwen3-0.6B is 128, not embeddingLength / headCount. */
  keyLength: number;
  valueLength: number;
  ropeFreqBase: number;
  rmsNormEps: number;
  vocabSize: number;
};

function requireNumber(file: GgufFile, key: string): number {
  const v = metadataNumber(file.metadata, key);
  if (v === undefined) {
    throw new Error(`missing GGUF metadata key ${key}`);
  }
  return v;
}

function firstNumber(file: GgufFile, keys: string[]): number | undefined {
  for (const key of keys) {
    const v = metadataNumber(file.metadata, key);
    if (v !== undefined) return v;
  }
  return undefined;
}

export function qwen3ConfigFromGguf(file: GgufFile): Qwen3Config {
  const architecture = metadataString(file.metadata, "general.architecture");
  if (architecture !== "qwen3") {
    throw new Error(`expected general.architecture "qwen3", got ${JSON.stringify(architecture)}`);
  }

  const embeddingLength = requireNumber(file, "qwen3.embedding_length");
  const headCount = requireNumber(file, "qwen3.attention.head_count");
  const keyLength =
    metadataNumber(file.metadata, "qwen3.attention.key_length") ?? embeddingLength / headCount;
  if (!Number.isInteger(keyLength) || keyLength <= 0) {
    throw new Error(`invalid head_dim ${keyLength}`);
  }

  const tokens = metadataArray(file.metadata, "tokenizer.ggml.tokens");
  const vocabSize = metadataNumber(file.metadata, "qwen3.vocab_size") ?? tokens?.length;
  if (vocabSize === undefined) {
    throw new Error("missing qwen3.vocab_size and tokenizer.ggml.tokens");
  }

  const rmsNormEps = firstNumber(file, [
    "qwen3.attention.layer_norm_rms_epsilon",
    "qwen3.attention.layer_norm_rms_eps",
  ]);
  if (rmsNormEps === undefined) {
    throw new Error("missing qwen3.attention.layer_norm_rms_epsilon");
  }

  return {
    architecture: "qwen3",
    name: metadataString(file.metadata, "general.name"),
    contextLength: requireNumber(file, "qwen3.context_length"),
    embeddingLength,
    blockCount: requireNumber(file, "qwen3.block_count"),
    feedForwardLength: requireNumber(file, "qwen3.feed_forward_length"),
    headCount,
    headCountKv: metadataNumber(file.metadata, "qwen3.attention.head_count_kv") ?? headCount,
    keyLength,
    valueLength: metadataNumber(file.metadata, "qwen3.attention.value_length") ?? keyLength,
    ropeFreqBase: metadataNumber(file.metadata, "qwen3.rope.freq_base") ?? 10_000,
    rmsNormEps,
    vocabSize,
  };
}
