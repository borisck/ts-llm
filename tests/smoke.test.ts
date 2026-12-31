import assert from "node:assert/strict";
import { test } from "node:test";

import { HELP, parseArgs } from "../src/cli.ts";

test("smoke", () => {
  assert.equal(1 + 1, 2);
});

test("parseArgs --help", () => {
  assert.equal(parseArgs(["--help"]).help, true);
  assert.match(HELP, /--model/);
});

test("parseArgs defaults and values", () => {
  const args = parseArgs(["--model", "m.gguf", "--prompt", "Hello", "--n", "8", "--temp", "0.5"]);
  assert.equal(args.model, "m.gguf");
  assert.equal(args.prompt, "Hello");
  assert.equal(args.n, 8);
  assert.equal(args.temp, 0.5);
  assert.equal(args.info, false);
});

test("parseArgs rejects unknown flags", () => {
  assert.throws(() => parseArgs(["--nope"]), /unknown argument/);
});
