import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { applyChatTemplate } from "../src/chat.ts";
import { formatTokenTiming, HELP, oneShotPrompt, parseArgs } from "../src/cli.ts";

const cliPath = fileURLToPath(new URL("../src/cli.ts", import.meta.url));

test("smoke", () => {
  assert.equal(1 + 1, 2);
});

test("formatTokenTiming includes tokens/sec", () => {
  assert.equal(formatTokenTiming(12, 45_000), "12 token(s) in 45.0s  0.27 tokens/sec");
  assert.equal(formatTokenTiming(16, 16_000), "16 token(s) in 16.0s  1.00 tokens/sec");
  assert.equal(formatTokenTiming(0, 1000), "0 token(s) in 1.0s  0.00 tokens/sec");
  assert.equal(formatTokenTiming(8, 0), "8 token(s) in 0.0s");
});

test("parseArgs --help", () => {
  assert.equal(parseArgs(["--help"]).help, true);
  assert.match(HELP, /--model/);
  assert.match(HELP, /--ids/);
  assert.match(HELP, /--n <int>/);
  assert.match(HELP, /--top-k/);
  assert.match(HELP, /--seed/);
  assert.match(HELP, /--system/);
  assert.match(HELP, /--interactive/);
  assert.match(HELP, /--no-think/);
  assert.match(HELP, /--serve/);
  assert.match(HELP, /--host/);
  assert.match(HELP, /--port/);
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
  assert.equal(args.interactive, false);
  assert.equal(args.noThink, false);
  assert.equal(args.serve, false);
  assert.equal(args.host, "127.0.0.1");
  assert.equal(args.port, 8080);
  assert.equal(args.system, undefined);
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

test("parseArgs --backend", () => {
  assert.equal(parseArgs(["--model", "m.gguf", "--prompt", "Hi"]).backend, "naive");
  assert.equal(parseArgs(["--backend", "q8"]).backend, "q8");
  assert.equal(parseArgs(["--backend", "q8dot"]).backend, "q8dot");
  assert.equal(parseArgs(["--backend", "wasm"]).backend, "wasm");
  assert.throws(() => parseArgs(["--backend", "gpu"]), /--backend/);
  assert.match(HELP, /--backend/);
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

test("parseArgs --system --interactive --no-think", () => {
  const args = parseArgs([
    "--model",
    "m.gguf",
    "--system",
    "You are helpful.",
    "--prompt",
    "Hi",
    "--interactive",
    "--no-think",
  ]);
  assert.equal(args.system, "You are helpful.");
  assert.equal(args.interactive, true);
  assert.equal(args.noThink, true);
  assert.equal(parseArgs(["-i"]).interactive, true);
  assert.throws(() => parseArgs(["--system"]), /--system requires a value/);
});

test("cli --no-think and --system require chat mode", () => {
  const noThink = spawnSync(
    process.execPath,
    [cliPath, "--model", "m.gguf", "--prompt", "Hi", "--no-think"],
    { encoding: "utf8" },
  );
  assert.notEqual(noThink.status, 0);
  assert.match(noThink.stderr, /--no-think requires --system, --interactive, or --serve/);

  const systemOnly = spawnSync(process.execPath, [cliPath, "--model", "m.gguf", "--system", "Be brief."], {
    encoding: "utf8",
  });
  assert.notEqual(systemOnly.status, 0);
  assert.match(systemOnly.stderr, /--system requires --prompt or --interactive/);
});

test("parseArgs --serve --host --port", () => {
  const args = parseArgs(["--model", "m.gguf", "--serve", "--host", "0.0.0.0", "--port", "9090"]);
  assert.equal(args.serve, true);
  assert.equal(args.host, "0.0.0.0");
  assert.equal(args.port, 9090);
  assert.throws(() => parseArgs(["--port", "0"]), /--port/);
  assert.throws(() => parseArgs(["--port", "65536"]), /--port/);
});

test("cli --serve requires --model and is exclusive of --prompt", () => {
  const noModel = spawnSync(process.execPath, [cliPath, "--serve"], { encoding: "utf8" });
  assert.notEqual(noModel.status, 0);
  assert.match(noModel.stderr, /--serve requires --model/);

  const withPrompt = spawnSync(
    process.execPath,
    [cliPath, "--model", "m.gguf", "--serve", "--prompt", "Hi"],
    { encoding: "utf8" },
  );
  assert.notEqual(withPrompt.status, 0);
  assert.match(withPrompt.stderr, /--serve cannot be combined with --prompt/);
});

test("oneShotPrompt keeps --prompt raw unless --system is set", () => {
  const raw = parseArgs(["--model", "m.gguf", "--prompt", "Hello"]);
  assert.equal(oneShotPrompt(raw, "Hello"), "Hello");

  const chat = parseArgs(["--model", "m.gguf", "--system", "Be brief.", "--prompt", "Hello"]);
  assert.equal(
    oneShotPrompt(chat, "Hello"),
    applyChatTemplate([
      { role: "system", content: "Be brief." },
      { role: "user", content: "Hello" },
    ]),
  );

  const quiet = parseArgs(["--system", "Be brief.", "--prompt", "Hello", "--no-think"]);
  assert.equal(
    oneShotPrompt(quiet, "Hello"),
    applyChatTemplate(
      [
        { role: "system", content: "Be brief." },
        { role: "user", content: "Hello" },
      ],
      { enableThinking: false },
    ),
  );
});
