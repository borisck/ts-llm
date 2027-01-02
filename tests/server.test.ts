/**
 * Phase 11: OpenAI-compatible HTTP mapping. Fake generate() — no GGUF.
 * Live greedy identity vs generate() skips unless TS_LLM_MODEL is set.
 */

import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { applyChatTemplate } from "../src/chat.ts";
import { oneShotPrompt, parseArgs } from "../src/cli.ts";
import { generate, type GeneratedToken } from "../src/generate.ts";
import { engineFromLoaded, load } from "../src/index.ts";
import { OPENAPI } from "../src/openapi.ts";
import {
  firstStopIndex,
  startServer,
  tokensWithStop,
  type InferenceParams,
  type ServerEngine,
} from "../src/server.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const modelPath = process.env.TS_LLM_MODEL;
const skipLive = modelPath === undefined;

type Call = { prompt: string; opts: InferenceParams };

function fakeEngine(
  tokens: GeneratedToken[],
  extra: {
    id?: string;
    promptTokens?: number;
    delayMs?: number;
    onStart?: () => void;
    onEnd?: () => void;
  } = {},
): { engine: ServerEngine; calls: Call[] } {
  const calls: Call[] = [];
  const engine: ServerEngine = {
    id: extra.id ?? "fake-model",
    promptTokenCount: () => extra.promptTokens ?? 4,
    generate: async function* (prompt, opts) {
      extra.onStart?.();
      calls.push({ prompt, opts });
      if (extra.delayMs !== undefined) {
        await new Promise<void>((resolve) => {
          setTimeout(resolve, extra.delayMs);
        });
      }
      try {
        const n = Math.min(opts.n, tokens.length);
        for (let i = 0; i < n; i++) {
          const t = tokens[i];
          if (t === undefined) break;
          yield t;
        }
      } finally {
        extra.onEnd?.();
      }
    },
  };
  return { engine, calls };
}

function parseSse(text: string): unknown[] {
  const frames: unknown[] = [];
  for (const block of text.split("\n\n")) {
    const trimmed = block.trim();
    if (trimmed === "") continue;
    assert.ok(trimmed.startsWith("data: "), trimmed);
    const data = trimmed.slice("data: ".length);
    frames.push(data === "[DONE]" ? "[DONE]" : JSON.parse(data));
  }
  return frames;
}

test("firstStopIndex picks the earliest stop substring", () => {
  assert.equal(firstStopIndex("hello world", ["world", "lo"]), 3);
  assert.equal(firstStopIndex("hello", ["x"]), -1);
  assert.equal(firstStopIndex("hello", [""]), -1);
});

test("tokensWithStop truncates the piece that completes a stop string", async () => {
  async function* src(): AsyncGenerator<GeneratedToken> {
    yield { id: 1, piece: "hello" };
    yield { id: 2, piece: " world" };
    yield { id: 3, piece: "!" };
  }
  const out: { piece: string; stopped: boolean }[] = [];
  for await (const t of tokensWithStop(src(), [" world"])) {
    out.push({ piece: t.piece, stopped: t.stopped });
  }
  assert.deepEqual(out, [
    { piece: "hello", stopped: false },
    { piece: "", stopped: true },
  ]);
});

test("GET /v1/models and /openapi.json", async () => {
  const { engine } = fakeEngine([]);
  const started = await startServer({
    engine,
    now: () => 1_700_000_000,
    completionId: () => "x",
  });
  try {
    const models = await (await fetch(`${started.url}/v1/models`)).json();
    assert.deepEqual(models, {
      object: "list",
      data: [{ id: "fake-model", object: "model", created: 1_700_000_000, owned_by: "ts-llm" }],
    });

    const specRes = await fetch(`${started.url}/openapi.json`);
    assert.equal(specRes.headers.get("content-type"), "application/json; charset=utf-8");
    const spec = (await specRes.json()) as { openapi: string; paths: Record<string, unknown> };
    assert.equal(spec.openapi, "3.1.0");
    assert.deepEqual(Object.keys(spec.paths).sort(), [
      "/openapi.json",
      "/v1/chat/completions",
      "/v1/completions",
      "/v1/models",
    ]);
    assert.equal(spec.openapi, OPENAPI.openapi);

    const yaml = fs.readFileSync(path.join(here, "..", "openapi.yaml"), "utf8");
    for (const p of Object.keys(spec.paths)) {
      assert.ok(yaml.includes(p), p);
    }
    assert.match(yaml, /openapi: "3.1.0"/);
  } finally {
    await started.close();
  }
});

test("POST /v1/chat/completions templates messages like the CLI", async () => {
  const tokens: GeneratedToken[] = [
    { id: 10, piece: "Hey" },
    { id: 11, piece: " there" },
  ];
  const { engine, calls } = fakeEngine(tokens, { promptTokens: 7 });
  const started = await startServer({
    engine,
    now: () => 42,
    completionId: () => "chatcmpl-test",
  });
  try {
    const messages = [
      { role: "system" as const, content: "Be brief." },
      { role: "user" as const, content: "Hello" },
    ];
    const res = await fetch(`${started.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ messages, max_tokens: 8, temperature: 0 }),
    });
    assert.equal(res.status, 200);
    const body = (await res.json()) as {
      id: string;
      object: string;
      created: number;
      model: string;
      choices: { index: number; message: { role: string; content: string }; finish_reason: string }[];
      usage: { prompt_tokens: number; completion_tokens: number; total_tokens: number };
    };
    assert.equal(body.id, "chatcmpl-test");
    assert.equal(body.object, "chat.completion");
    assert.equal(body.created, 42);
    assert.equal(body.model, "fake-model");
    assert.equal(body.choices[0]?.message.role, "assistant");
    assert.equal(body.choices[0]?.message.content, "Hey there");
    assert.equal(body.choices[0]?.finish_reason, "stop");
    assert.deepEqual(body.usage, { prompt_tokens: 7, completion_tokens: 2, total_tokens: 9 });

    const want = applyChatTemplate(messages);
    assert.equal(calls[0]?.prompt, want);
    const cli = oneShotPrompt(
      parseArgs(["--model", "m.gguf", "--system", "Be brief.", "--prompt", "Hello"]),
      "Hello",
    );
    assert.equal(calls[0]?.prompt, cli);
    assert.deepEqual(calls[0]?.opts, { n: 8, temp: 0, topK: 0, seed: 0 });
  } finally {
    await started.close();
  }
});

test("POST /v1/completions is the raw prompt (no ChatML)", async () => {
  const { engine, calls } = fakeEngine(
    [
      { id: 1, piece: " Lina" },
      { id: 2, piece: "." },
    ],
    { promptTokens: 5 },
  );
  const started = await startServer({
    engine,
    now: () => 1,
    completionId: (kind) => (kind === "cmpl" ? "cmpl-test" : "chatcmpl-x"),
  });
  try {
    const res = await fetch(`${started.url}/v1/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        model: "echo-me",
        prompt: "Hello, my name is",
        max_tokens: 2,
      }),
    });
    assert.equal(res.status, 200);
    const body = (await res.json()) as {
      id: string;
      object: string;
      model: string;
      choices: { text: string; finish_reason: string }[];
      usage: { completion_tokens: number };
    };
    assert.equal(body.id, "cmpl-test");
    assert.equal(body.object, "text_completion");
    assert.equal(body.model, "echo-me");
    assert.equal(body.choices[0]?.text, " Lina.");
    assert.equal(body.choices[0]?.finish_reason, "length");
    assert.equal(body.usage.completion_tokens, 2);
    assert.equal(calls[0]?.prompt, "Hello, my name is");
  } finally {
    await started.close();
  }
});

test("stream: true wraps generate() in OpenAI SSE frames", async () => {
  const { engine } = fakeEngine(
    [
      { id: 1, piece: "A" },
      { id: 2, piece: "B" },
    ],
    { promptTokens: 3 },
  );
  const started = await startServer({
    engine,
    now: () => 9,
    completionId: () => "chatcmpl-sse",
  });
  try {
    const res = await fetch(`${started.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "Hi" }],
        max_tokens: 2,
        stream: true,
      }),
    });
    assert.equal(res.status, 200);
    assert.match(res.headers.get("content-type") ?? "", /text\/event-stream/);
    const frames = parseSse(await res.text());
    assert.equal(frames.at(-1), "[DONE]");
    const chunks = frames.slice(0, -1) as {
      object: string;
      choices: { delta: { role?: string; content?: string }; finish_reason: string | null }[];
    }[];
    assert.ok(chunks.every((c) => c.object === "chat.completion.chunk"));
    assert.equal(chunks[0]?.choices[0]?.delta.role, "assistant");
    const content = chunks
      .map((c) => c.choices[0]?.delta.content ?? "")
      .join("");
    assert.equal(content, "AB");
    assert.equal(chunks.at(-1)?.choices[0]?.finish_reason, "length");
    assert.equal(chunks.at(-1)?.choices[0]?.delta.content, undefined);
  } finally {
    await started.close();
  }
});

test("stop truncates decoded text", async () => {
  const { engine } = fakeEngine([
    { id: 1, piece: "foo" },
    { id: 2, piece: "bar" },
    { id: 3, piece: "baz" },
  ]);
  const started = await startServer({ engine, now: () => 1, completionId: () => "c" });
  try {
    const res = await fetch(`${started.url}/v1/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt: "x", max_tokens: 8, stop: "bar" }),
    });
    const body = (await res.json()) as {
      choices: { text: string; finish_reason: string }[];
    };
    assert.equal(body.choices[0]?.text, "foo");
    assert.equal(body.choices[0]?.finish_reason, "stop");
  } finally {
    await started.close();
  }
});

test("enable_thinking false matches CLI --no-think", async () => {
  const { engine, calls } = fakeEngine([{ id: 1, piece: "." }]);
  const started = await startServer({ engine, now: () => 1, completionId: () => "c" });
  try {
    await fetch(`${started.url}/v1/chat/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({
        messages: [{ role: "user", content: "Hello" }],
        max_tokens: 1,
        enable_thinking: false,
      }),
    });
    assert.equal(
      calls[0]?.prompt,
      applyChatTemplate([{ role: "user", content: "Hello" }], { enableThinking: false }),
    );
    const cli = oneShotPrompt(
      parseArgs(["--system", "s", "--prompt", "Hello", "--no-think"]),
      "Hello",
    );
    // CLI --no-think still wraps a system message; compare the think prefill only.
    assert.ok(calls[0]?.prompt.includes("<think>\n\n</think>\n\n"));
    assert.ok(cli.includes("<think>\n\n</think>\n\n"));
  } finally {
    await started.close();
  }
});

test("single-flight queue runs one generate at a time", async () => {
  let concurrent = 0;
  let maxConcurrent = 0;
  const { engine } = fakeEngine([{ id: 1, piece: "a" }], {
    delayMs: 40,
    onStart: () => {
      concurrent++;
      maxConcurrent = Math.max(maxConcurrent, concurrent);
    },
    onEnd: () => {
      concurrent--;
    },
  });
  const started = await startServer({ engine, now: () => 1, completionId: () => "c" });
  try {
    const body = JSON.stringify({ prompt: "x", max_tokens: 1 });
    const headers = { "content-type": "application/json" };
    const [a, b] = await Promise.all([
      fetch(`${started.url}/v1/completions`, { method: "POST", headers, body }),
      fetch(`${started.url}/v1/completions`, { method: "POST", headers, body }),
    ]);
    assert.equal(a.status, 200);
    assert.equal(b.status, 200);
    assert.equal(maxConcurrent, 1);
  } finally {
    await started.close();
  }
});

test("bad JSON, unknown path, n>1", async () => {
  const { engine } = fakeEngine([]);
  const started = await startServer({ engine, now: () => 1, completionId: () => "c" });
  try {
    const bad = await fetch(`${started.url}/v1/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: "{",
    });
    assert.equal(bad.status, 400);
    const badBody = (await bad.json()) as { error: { message: string; type: string } };
    assert.equal(badBody.error.type, "invalid_request_error");
    assert.match(badBody.error.message, /JSON/);

    const missing = await fetch(`${started.url}/nope`);
    assert.equal(missing.status, 404);

    const n = await fetch(`${started.url}/v1/completions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ prompt: "x", n: 2 }),
    });
    assert.equal(n.status, 400);
    assert.match(((await n.json()) as { error: { message: string } }).error.message, /n > 1/);

    const opt = await fetch(`${started.url}/v1/models`, { method: "OPTIONS" });
    assert.equal(opt.status, 204);
  } finally {
    await started.close();
  }
});

test(
  "POST /v1/chat/completions greedy text matches generate() on ChatML",
  { skip: skipLive, timeout: 600_000 },
  async () => {
    assert.ok(modelPath);
    const loaded = load(modelPath, { nCtx: 64 });
    const messages = [{ role: "user" as const, content: "Hello" }];
    const prompt = applyChatTemplate(messages);
    const n = 2;
    let expected = "";
    for await (const t of generate(loaded, prompt, { n })) expected += t.piece;

    const started = await startServer({
      engine: engineFromLoaded(loaded),
      now: () => 1,
      completionId: () => "chatcmpl-live",
    });
    try {
      const res = await fetch(`${started.url}/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ messages, max_tokens: n, temperature: 0 }),
      });
      assert.equal(res.status, 200);
      const body = (await res.json()) as {
        choices: { message: { content: string } }[];
      };
      assert.equal(body.choices[0]?.message.content, expected);
    } finally {
      await started.close();
    }
  },
);
