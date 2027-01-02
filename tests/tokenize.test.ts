import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { openGguf, parseGgufBytes } from "../src/gguf/reader.ts";
import { TokenType } from "../src/tokenizer/bpe.ts";
import { loadTokenizer } from "../src/tokenizer/load.ts";
import {
  foldContraction,
  gpt2ByteDecode,
  gpt2ByteEncode,
  GPT2_BYTE_TO_CP,
  splitQwen2,
} from "../src/tokenizer/pre.ts";
import { encodeGguf } from "./helpers/gguf-encode.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const defaultModel = path.join(here, "..", "models", "Qwen3-0.6B-Q8_0.gguf");
const modelPath = process.env.TS_LLM_MODEL ?? (fs.existsSync(defaultModel) ? defaultModel : undefined);

const fixture = JSON.parse(
  fs.readFileSync(path.join(here, "fixtures", "qwen3-0.6b-tokenize.json"), "utf8"),
) as {
  cases: { text: string; ids: number[] }[];
};

function toyTokenizer(overrides: Parameters<typeof encodeGguf>[0]["kv"] = {}) {
  const tokens = ["a", "b", "ab", "Ġ", "Hello", "<s>", "c"];
  const types = [
    TokenType.Normal,
    TokenType.Normal,
    TokenType.Normal,
    TokenType.Normal,
    TokenType.Normal,
    TokenType.Control,
    TokenType.Normal,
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
      "tokenizer.ggml.add_bos_token": false,
      ...overrides,
    },
  });
  return loadTokenizer(parseGgufBytes(bytes));
}

test("GPT-2 byte map is a permutation of 256 bytes", () => {
  assert.equal(GPT2_BYTE_TO_CP.length, 256);
  const seen = new Set(GPT2_BYTE_TO_CP);
  assert.equal(seen.size, 256);
  assert.equal(GPT2_BYTE_TO_CP[0x21], 0x21);
  assert.equal(GPT2_BYTE_TO_CP[0x20], 0x0120); // space → Ġ
  assert.equal(gpt2ByteEncode(" "), "Ġ");
  assert.equal(gpt2ByteDecode("Ġ"), " ");
  assert.equal(gpt2ByteDecode(gpt2ByteEncode("Hello\n")), "Hello\n");
});

test("long s folds to s for contractions", () => {
  assert.equal(foldContraction(0x017f), 0x73);
  assert.equal(foldContraction(0x53), 0x73); // S
});

test("qwen2 split matches llama.cpp on the usual identity traps", () => {
  assert.deepEqual(splitQwen2(""), []);
  assert.deepEqual(splitQwen2("Hello"), ["Hello"]);
  assert.deepEqual(splitQwen2(" Hello"), [" Hello"]);
  assert.deepEqual(splitQwen2("It's"), ["It", "'s"]);
  assert.deepEqual(splitQwen2("it's"), ["it", "'s"]);
  assert.deepEqual(splitQwen2("你好世界"), ["你好世界"]);
  assert.deepEqual(splitQwen2("Hello\nWorld\n"), ["Hello", "\n", "World", "\n"]);
  assert.deepEqual(splitQwen2("  spaces  "), [" ", " spaces", "  "]);
  assert.deepEqual(splitQwen2("The capital of France is"), [
    "The",
    " capital",
    " of",
    " France",
    " is",
  ]);
  assert.deepEqual(splitQwen2("Hello, my name is"), ["Hello", ",", " my", " name", " is"]);
  assert.deepEqual(splitQwen2("123"), ["1", "2", "3"]);
});

test("toy BPE merges and special partition", () => {
  const tok = toyTokenizer();
  assert.deepEqual(tok.encode("ab"), [2]);
  assert.deepEqual(tok.encode("a"), [0]);
  assert.deepEqual(tok.encode("ba"), [1, 0]);
  assert.deepEqual(tok.encode("<s>ab"), [5, 2]);
  assert.deepEqual(tok.encode("ab", { parseSpecial: false }), [2]);

  assert.equal(tok.decode([2]), "ab");
  assert.equal(tok.decode([5, 2]), "<s>ab");
  assert.equal(tok.decode([5, 2], { special: false }), "ab");
  assert.equal(tok.addBos, false);
  assert.equal(tok.eotTokenId, undefined);
  assert.deepEqual([...tok.tokenBytes(2)], [...new TextEncoder().encode("ab")]);
  assert.equal(tok.tokenBytes(5, { special: false }).length, 0);
});

test("toy BPE add_bos prepends when the file asks", () => {
  const tok = toyTokenizer({ "tokenizer.ggml.add_bos_token": true });
  assert.equal(tok.addBos, true);
  assert.deepEqual(tok.encode("ab"), [5, 2]);
  assert.deepEqual(tok.encode("ab", { addSpecial: false }), [2]);
  assert.deepEqual(tok.encode(""), [5]);
});

test("rejects non-gpt2 / non-qwen2 GGUF vocabs", () => {
  const spm = encodeGguf({
    kv: {
      "tokenizer.ggml.model": "llama",
      "tokenizer.ggml.pre": "qwen2",
      "tokenizer.ggml.tokens": ["a"],
      "tokenizer.ggml.merges": [],
    },
  });
  assert.throws(() => loadTokenizer(parseGgufBytes(spm)), /gpt2/);

  const llama3 = encodeGguf({
    kv: {
      "tokenizer.ggml.model": "gpt2",
      "tokenizer.ggml.pre": "llama3",
      "tokenizer.ggml.tokens": ["a"],
      "tokenizer.ggml.merges": [],
    },
  });
  assert.throws(() => loadTokenizer(parseGgufBytes(llama3)), /qwen2/);
});

test("Qwen3 GGUF encode/decode matches the llama.cpp fixture", { skip: modelPath === undefined }, () => {
  assert.ok(modelPath);
  const tok = loadTokenizer(openGguf(modelPath));
  assert.equal(tok.model, "gpt2");
  assert.equal(tok.pre, "qwen2");
  assert.equal(tok.addBos, false);
  assert.equal(tok.bosTokenId, 151643);
  assert.equal(tok.eosTokenId, 151645);
  assert.equal(tok.eotTokenId, 151645);
  assert.equal(tok.tokens.length, 151936);

  for (const { text, ids } of fixture.cases) {
    const got = tok.encode(text);
    assert.deepEqual(got, ids, `encode(${JSON.stringify(text)})`);
    assert.equal(tok.decode(got), text, `decode(encode(${JSON.stringify(text)}))`);
  }
});
