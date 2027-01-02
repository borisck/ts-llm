import assert from "node:assert/strict";
import { test } from "node:test";

import { parseGgufBytes } from "../src/gguf/reader.ts";
import { stopTokenIds, Utf8TokenDecoder } from "../src/generate.ts";
import { TokenType } from "../src/tokenizer/bpe.ts";
import { loadTokenizer } from "../src/tokenizer/load.ts";
import { encodeGguf } from "./helpers/gguf-encode.ts";

function toyTokenizer(overrides: Parameters<typeof encodeGguf>[0]["kv"] = {}) {
  const tokens = ["a", "b", "ab", "<|im_end|>", "<|endoftext|>", "<s>"];
  const types = [
    TokenType.Normal,
    TokenType.Normal,
    TokenType.Normal,
    TokenType.Control,
    TokenType.Control,
    TokenType.Control,
  ];
  const bytes = encodeGguf({
    kv: {
      "general.architecture": "qwen3",
      "tokenizer.ggml.model": "gpt2",
      "tokenizer.ggml.pre": "qwen2",
      "tokenizer.ggml.tokens": tokens,
      "tokenizer.ggml.merges": ["a b"],
      "tokenizer.ggml.token_type": types,
      "tokenizer.ggml.bos_token_id": 5,
      "tokenizer.ggml.eos_token_id": 3,
      "tokenizer.ggml.add_bos_token": false,
      ...overrides,
    },
  });
  return loadTokenizer(parseGgufBytes(bytes));
}

test("Utf8TokenDecoder holds incomplete sequences until the next bytes", () => {
  const dec = new Utf8TokenDecoder();
  // U+00E9 "é" is c3 a9
  assert.equal(dec.push(Uint8Array.of(0xc3)), "");
  assert.equal(dec.push(Uint8Array.of(0xa9)), "é");
  assert.equal(dec.flush(), "");
});

test("stopTokenIds includes EOS, EOT, and EOG specials", () => {
  const tok = toyTokenizer();
  assert.equal(tok.eosTokenId, 3);
  assert.equal(tok.eotTokenId, 3);
  assert.deepEqual([...stopTokenIds(tok)].sort((a, b) => a - b), [3, 4]);
});

test("stopTokenIds is empty when the vocab has no EOG tokens", () => {
  const tokens = ["a", "b"];
  const bytes = encodeGguf({
    kv: {
      "tokenizer.ggml.model": "gpt2",
      "tokenizer.ggml.pre": "qwen2",
      "tokenizer.ggml.tokens": tokens,
      "tokenizer.ggml.merges": [],
      "tokenizer.ggml.token_type": [TokenType.Normal, TokenType.Normal],
    },
  });
  const tok = loadTokenizer(parseGgufBytes(bytes));
  assert.equal(tok.eosTokenId, undefined);
  assert.equal(tok.eotTokenId, undefined);
  assert.equal(stopTokenIds(tok).size, 0);
});
