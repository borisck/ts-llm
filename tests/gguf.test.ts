import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { formatGgufInfo } from "../src/gguf/info.ts";
import {
  findTensor,
  openGguf,
  parseGgufBytes,
  readTensorData,
} from "../src/gguf/reader.ts";
import { GgmlType, tensorNBytes } from "../src/gguf/types.ts";
import { qwen3ConfigFromGguf } from "../src/model/config.ts";
import { encodeGguf } from "./helpers/gguf-encode.ts";

const cliPath = fileURLToPath(new URL("../src/cli.ts", import.meta.url));

function qwen3Mini(overrides: Parameters<typeof encodeGguf>[0]["kv"] = {}) {
  const f32 = (n: number) => new Uint8Array(new Float32Array(n).buffer);
  const q8 = (blocks: number) => {
    const data = new Uint8Array(blocks * 34);
    for (let i = 0; i < blocks; i++) {
      // fp16 scale = 1.0 → 0x3c00
      data[i * 34] = 0x00;
      data[i * 34 + 1] = 0x3c;
      data[i * 34 + 2] = 7;
    }
    return data;
  };

  return encodeGguf({
    kv: {
      "general.architecture": "qwen3",
      "general.name": "Qwen3-0.6B-test",
      "qwen3.context_length": 40960,
      "qwen3.embedding_length": 1024,
      "qwen3.block_count": 28,
      "qwen3.feed_forward_length": 3072,
      "qwen3.attention.head_count": 16,
      "qwen3.attention.head_count_kv": 8,
      "qwen3.attention.key_length": 128,
      "qwen3.attention.value_length": 128,
      "qwen3.rope.freq_base": { f32: 1_000_000 },
      "qwen3.attention.layer_norm_rms_epsilon": { f32: 1e-6 },
      "qwen3.vocab_size": 151936,
      "tokenizer.ggml.model": "gpt2",
      "tokenizer.ggml.tokens": ["a", "b", "c"],
      "tokenizer.ggml.bos_token_id": 1,
      "qwen3.attention.causal": true,
      ...overrides,
    },
    tensors: [
      {
        name: "token_embd.weight",
        type: GgmlType.Q8_0,
        shape: [32, 2],
        data: q8(2),
      },
      {
        name: "blk.0.attn_q_norm.weight",
        type: GgmlType.F32,
        shape: [8],
        data: f32(8),
      },
      {
        name: "blk.0.ffn_gate.weight",
        type: GgmlType.Q8_0,
        shape: [32, 2],
        data: q8(2),
      },
      {
        name: "output_norm.weight",
        type: GgmlType.F32,
        shape: [8],
        data: f32(8),
      },
    ],
  });
}

test("rejects bad magic", () => {
  assert.throws(() => parseGgufBytes(new Uint8Array([1, 2, 3, 4, 3, 0, 0, 0])), /not a GGUF file/);
});

test("rejects GGUF v1", () => {
  const bytes = encodeGguf({ kv: { "general.architecture": "qwen3" }, version: 1 });
  assert.throws(() => parseGgufBytes(bytes), /unsupported GGUF version 1/);
});

test("parses metadata value types and tensor table", () => {
  const payload = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);
  const bytes = encodeGguf({
    kv: {
      "general.architecture": "toy",
      "toy.count": { u64: 99 },
      "toy.neg": { i32: -7 },
      "toy.pi": { f32: 3.5 },
      "toy.flag": true,
      "toy.tags": ["x", "y"],
    },
    tensors: [
      { name: "weight", type: GgmlType.F32, shape: [2], data: payload },
    ],
  });

  const gguf = parseGgufBytes(bytes);
  assert.equal(gguf.version, 3);
  assert.equal(gguf.alignment, 32);
  assert.equal(gguf.metadata.get("general.architecture"), "toy");
  assert.equal(gguf.metadata.get("toy.count"), 99);
  assert.equal(gguf.metadata.get("toy.neg"), -7);
  assert.equal(gguf.metadata.get("toy.pi"), 3.5);
  assert.equal(gguf.metadata.get("toy.flag"), true);
  assert.deepEqual(gguf.metadata.get("toy.tags"), ["x", "y"]);
  assert.equal(gguf.tensorDataOffset % 32, 0);

  const weight = findTensor(gguf, "weight");
  assert.ok(weight);
  assert.deepEqual(weight.shape, [2]);
  assert.equal(weight.type, GgmlType.F32);
  assert.equal(weight.nBytes, 8);
  assert.deepEqual([...readTensorData(gguf, "weight")], [1, 2, 3, 4, 5, 6, 7, 8]);
});

test("Q8_0 nbytes is 34 bytes per 32 weights", () => {
  assert.equal(tensorNBytes(GgmlType.Q8_0, [32]), 34);
  assert.equal(tensorNBytes(GgmlType.Q8_0, [32, 2]), 68);
  assert.equal(tensorNBytes(GgmlType.F32, [8]), 32);
});

test("Qwen3 inspector prints hparams and expected tensor names", () => {
  const gguf = parseGgufBytes(qwen3Mini());
  const cfg = qwen3ConfigFromGguf(gguf);
  assert.equal(cfg.blockCount, 28);
  assert.equal(cfg.keyLength, 128);
  assert.equal(cfg.vocabSize, 151936);
  assert.equal(cfg.rmsNormEps, Math.fround(1e-6));
  assert.equal(cfg.ropeFreqBase, 1_000_000);

  const text = formatGgufInfo(gguf);
  assert.match(text, /architecture: qwen3/);
  assert.match(text, /layers: 28/);
  assert.match(text, /head_dim\s+128/);
  assert.match(text, /vocab_size\s+151936/);
  assert.match(text, /token_embd\.weight/);
  assert.match(text, /blk\.0\.attn_q_norm\.weight/);
  assert.match(text, /blk\.0\.ffn_gate\.weight/);
  assert.match(text, /output_norm\.weight/);
  assert.match(text, /tokenizer\.ggml\.tokens\s+array\[3\]/);
});

test("openGguf reads the same tensor bytes from disk", () => {
  const bytes = qwen3Mini();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ts-llm-gguf-"));
  const file = path.join(dir, "mini.gguf");
  try {
    fs.writeFileSync(file, bytes);
    const gguf = openGguf(file);
    const fromFile = readTensorData(gguf, "token_embd.weight");
    const fromMem = readTensorData(parseGgufBytes(bytes), "token_embd.weight");
    assert.deepEqual([...fromFile], [...fromMem]);
    assert.equal(fromFile.byteLength, 68);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("cli --info prints the tensor table", () => {
  const bytes = qwen3Mini();
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "ts-llm-gguf-"));
  const file = path.join(dir, "mini.gguf");
  try {
    fs.writeFileSync(file, bytes);
    const r = spawnSync(process.execPath, [cliPath, "--model", file, "--info"], {
      encoding: "utf8",
    });
    assert.equal(r.status, 0, r.stderr);
    assert.match(r.stdout, /head_dim\s+128/);
    assert.match(r.stdout, /layers: 28/);
    assert.match(r.stdout, /token_embd\.weight/);
    assert.match(r.stdout, /Q8_0/);
  } finally {
    fs.rmSync(dir, { recursive: true, force: true });
  }
});

test("cli --info requires --model", () => {
  const r = spawnSync(process.execPath, [cliPath, "--info"], { encoding: "utf8" });
  assert.notEqual(r.status, 0);
  assert.match(r.stderr, /--info requires --model/);
});

const liveModel = process.env.TS_LLM_MODEL;

test("live Qwen3 GGUF --info", { skip: liveModel === undefined }, () => {
  assert.ok(liveModel);
  const r = spawnSync(process.execPath, [cliPath, "--model", liveModel, "--info"], {
    encoding: "utf8",
    timeout: 60_000,
  });
  assert.equal(r.status, 0, r.stderr);
  assert.match(r.stdout, /architecture: qwen3/);
  assert.match(r.stdout, /layers: 28/);
  assert.match(r.stdout, /head_dim\s+128/);
  assert.match(r.stdout, /vocab_size\s+151936/);
  assert.match(r.stdout, /token_embd\.weight/);
  assert.match(r.stdout, /blk\.0\.attn_q_norm\.weight/);
  assert.match(r.stdout, /blk\.0\.ffn_gate\.weight/);
  assert.match(r.stdout, /output_norm\.weight/);
});
