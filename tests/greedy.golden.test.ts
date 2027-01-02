/**
 * Phase 6 identity: greedy first generated token vs llama.cpp on the same GGUF.
 * Skips unless TS_LLM_MODEL is set (full dequant is ~2.4 GB).
 *
 * Run:
 *   TS_LLM_MODEL=models/Qwen3-0.6B-Q8_0.gguf npm test -- tests/greedy.golden.test.ts
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { generate, load, logitsForPrompt } from "../src/index.ts";
import { argmax } from "../src/sample.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixture = JSON.parse(
  fs.readFileSync(path.join(here, "fixtures", "qwen3-0.6b-greedy-first.json"), "utf8"),
) as {
  cases: { prompt: string; prompt_ids: number[]; first: number; piece: string }[];
};

const modelPath = process.env.TS_LLM_MODEL;
const skip = modelPath === undefined;

test("greedy first token matches llama.cpp on three prompts", { skip, timeout: 600_000 }, () => {
  assert.ok(modelPath);
  const loaded = load(modelPath, { nCtx: 64 });
  for (const { prompt, prompt_ids, first, piece } of fixture.cases) {
    const { tokens, logits } = logitsForPrompt(loaded, prompt);
    const got = argmax(logits);
    const gotPiece = loaded.tokenizer.decode([got]);
    assert.deepEqual(tokens, prompt_ids, `tokenize ${JSON.stringify(prompt)}`);
    assert.equal(
      got,
      first,
      `prompt ${JSON.stringify(prompt)}: got ${got} ${JSON.stringify(gotPiece)}, want ${first} ${JSON.stringify(piece)}`,
    );
    assert.equal(gotPiece, piece);
  }
});

const fixture16 = JSON.parse(
  fs.readFileSync(path.join(here, "fixtures", "qwen3-0.6b-greedy-n16.json"), "utf8"),
) as {
  prompt: string;
  n: number;
  ids: number[];
  text: string;
};

test("greedy n=16 matches llama.cpp on Hello, my name is", { skip, timeout: 600_000 }, async () => {
  assert.ok(modelPath);
  const loaded = load(modelPath, { nCtx: 64 });
  const ids: number[] = [];
  let text = "";
  for await (const t of generate(loaded, fixture16.prompt, { n: fixture16.n })) {
    ids.push(t.id);
    text += t.piece;
  }
  assert.deepEqual(ids, fixture16.ids);
  assert.equal(text, fixture16.text);
});

test("q8 GEMV greedy tokens match the f32 / llama.cpp fixtures", { skip, timeout: 900_000 }, async () => {
  assert.ok(modelPath);
  const loaded = load(modelPath, { nCtx: 64, backend: "q8" });
  assert.equal(loaded.model.weights.tokenEmbd instanceof Float32Array, false);

  for (const { prompt, prompt_ids, first, piece } of fixture.cases) {
    const { tokens, logits } = logitsForPrompt(loaded, prompt);
    const got = argmax(logits);
    const gotPiece = loaded.tokenizer.decode([got]);
    assert.deepEqual(tokens, prompt_ids, `tokenize ${JSON.stringify(prompt)}`);
    assert.equal(
      got,
      first,
      `q8 prompt ${JSON.stringify(prompt)}: got ${got} ${JSON.stringify(gotPiece)}, want ${first} ${JSON.stringify(piece)}`,
    );
    assert.equal(gotPiece, piece);
  }

  const ids: number[] = [];
  let text = "";
  for await (const t of generate(loaded, fixture16.prompt, { n: fixture16.n })) {
    ids.push(t.id);
    text += t.piece;
  }
  assert.deepEqual(ids, fixture16.ids);
  assert.equal(text, fixture16.text);
});
