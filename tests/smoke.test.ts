import assert from "node:assert/strict";
import { test } from "node:test";

import { HELP, parseArgs } from "../src/cli.ts";

test("smoke", () => {
  assert.equal(1 + 1, 2);
});

test("parseArgs --help", () => {
  assert.equal(parseArgs(["--help"]).help, true);
  assert.match(HELP, /--model/);
  assert.match(HELP, /--ids/);
  assert.match(HELP, /--n <int>/);
  assert.match(HELP, /--top-k/);
  assert.match(HELP, /--seed/);
});

test("parseArgs defaults and values", () => {
  const args = parseArgs(["--model", "m.gguf", "--prompt", "Hello", "--n", "8", "--temp", "0.5"]);
  assert.equal(args.model, "m.gguf");
  assert.equal(args.prompt, "Hello");
  assert.equal(args.n, 8);
  assert.equal(args.temp, 0.5);
  assert.equal(args.topK, 0);
  assert.equal(args.seed, 0);
  assert.equal(args.info, false);
  assert.equal(args.dumpLogits, false);
  assert.equal(args.ids, false);
  assert.equal(args.nCtx, undefined);
});

test("parseArgs --top-k and --seed", () => {
  const args = parseArgs([
    "--model",
    "m.gguf",
    "--prompt",
    "Hi",
    "--temp",
    "0.8",
    "--top-k",
    "40",
    "--seed",
    "7",
  ]);
  assert.equal(args.temp, 0.8);
  assert.equal(args.topK, 40);
  assert.equal(args.seed, 7);
  assert.throws(() => parseArgs(["--top-k", "-1"]), /--top-k/);
  assert.throws(() => parseArgs(["--seed", "1.5"]), /--seed/);
});

test("parseArgs dump-logits, n-ctx, stop-after-layer, ids", () => {
  const args = parseArgs([
    "--model",
    "m.gguf",
    "--prompt",
    "Hi",
    "--dump-logits",
    "--ids",
    "--n-ctx",
    "128",
    "--stop-after-layer",
    "3",
  ]);
  assert.equal(args.dumpLogits, true);
  assert.equal(args.ids, true);
  assert.equal(args.nCtx, 128);
  assert.equal(args.stopAfterLayer, 3);
});

test("parseArgs rejects unknown flags", () => {
  assert.throws(() => parseArgs(["--nope"]), /unknown argument/);
});
