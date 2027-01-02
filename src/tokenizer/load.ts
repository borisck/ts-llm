/**
 * Load a GPT-2 / qwen2 tokenizer from GGUF metadata.
 * Not imported by the viz bundle.
 */

import {
  metadataArray,
  metadataNumber,
  metadataString,
  type GgufFile,
} from "../gguf/reader.ts";
import {
  createTokenizer,
  parseMerge,
  TokenType,
  type Tokenizer,
  type TokenizerSpec,
  type VocabMerge,
  type VocabPiece,
} from "./bpe.ts";

function requireStringArray(file: GgufFile, key: string): string[] {
  const raw = metadataArray(file.metadata, key);
  if (raw === undefined) {
    throw new Error(`missing GGUF metadata key ${key}`);
  }
  const out: string[] = [];
  for (let i = 0; i < raw.length; i++) {
    const v = raw[i];
    if (typeof v !== "string") {
      throw new Error(`${key}[${i}] is not a string`);
    }
    out.push(v === "" ? `[EMPTY_${i}]` : v);
  }
  return out;
}

/** Dense vocab spec from GGUF. Used by `loadTokenizer` and the viz vocab extractor. */
export function tokenizerSpecFromGguf(file: GgufFile): TokenizerSpec {
  const model = metadataString(file.metadata, "tokenizer.ggml.model") ?? "";
  const pre = metadataString(file.metadata, "tokenizer.ggml.pre") ?? "";
  const tokens = requireStringArray(file, "tokenizer.ggml.tokens");
  const mergesRaw = requireStringArray(file, "tokenizer.ggml.merges");
  const rawTypes = metadataArray(file.metadata, "tokenizer.ggml.token_type");

  const pieces: VocabPiece[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const text = tokens[i];
    if (text === undefined) continue;
    const t = rawTypes?.[i];
    pieces.push({
      id: i,
      text,
      type: typeof t === "number" ? t : TokenType.Normal,
    });
  }

  const merges: VocabMerge[] = [];
  for (let i = 0; i < mergesRaw.length; i++) {
    const merge = mergesRaw[i];
    if (merge === undefined) continue;
    const { left, right } = parseMerge(merge);
    merges.push({ rank: i, left, right });
  }

  return {
    model,
    pre,
    pieces,
    merges,
    addBos: file.metadata.get("tokenizer.ggml.add_bos_token") === true,
    addEos: file.metadata.get("tokenizer.ggml.add_eos_token") === true,
    bosTokenId: metadataNumber(file.metadata, "tokenizer.ggml.bos_token_id"),
    eosTokenId: metadataNumber(file.metadata, "tokenizer.ggml.eos_token_id"),
    eotTokenId: metadataNumber(file.metadata, "tokenizer.ggml.eot_token_id"),
  };
}

export function loadTokenizer(file: GgufFile): Tokenizer {
  return createTokenizer(tokenizerSpecFromGguf(file));
}
