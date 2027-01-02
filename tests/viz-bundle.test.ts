import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

// @ts-expect-error no declaration file for scripts/viz-build.mjs
import { buildTinyEngine } from "../scripts/viz-build.mjs";

const diskPath = path.join(path.dirname(fileURLToPath(import.meta.url)), "..", "viz", "tiny-engine.js");

test("tiny-engine bundle has no fs / GGUF / server and matches disk", async () => {
  const result = await buildTinyEngine(false);
  assert.equal(result.errors.length, 0);
  const text = result.outputFiles?.[0]?.text;
  assert.ok(text);
  assert.doesNotMatch(text, /node:fs/);
  assert.doesNotMatch(text, /node:http/);
  assert.doesNotMatch(text, /openGguf/);
  assert.doesNotMatch(text, /loadQwen3Weights/);
  assert.doesNotMatch(text, /createServer/);
  assert.match(text, /runTinyTrace/);
  assert.match(text, /forwardTraced/);
  assert.match(text, /allocQwen3Weights/);
  assert.match(text, /runTokenizeTrace/);
  assert.match(text, /runSampleTrace/);
  assert.match(text, /runQ8Trace/);
  assert.match(text, /runTrapTrace/);
  assert.match(text, /gemvYLabel/);
  assert.match(text, /stepExplain/);
  assert.doesNotMatch(text, /tokenizerSpecFromGguf/);

  assert.ok(fs.existsSync(diskPath), `missing ${diskPath}; run npm run viz:build`);
  const disk = fs.readFileSync(diskPath, "utf8");
  assert.equal(disk, text);
});
