import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { applyChatTemplate, splitThink, type ChatMessage } from "../src/chat.ts";
import { openGguf } from "../src/gguf/reader.ts";
import { loadTokenizer } from "../src/tokenizer/load.ts";

const here = path.dirname(fileURLToPath(import.meta.url));
const defaultModel = path.join(here, "..", "models", "Qwen3-0.6B-Q8_0.gguf");
const modelPath = process.env.TS_LLM_MODEL ?? (fs.existsSync(defaultModel) ? defaultModel : undefined);

const greedyFirst = JSON.parse(
  fs.readFileSync(path.join(here, "fixtures", "qwen3-0.6b-greedy-first.json"), "utf8"),
) as { cases: { prompt: string; prompt_ids: number[] }[] };

test("user turn matches the Phase 6 ChatML golden prompt", () => {
  const prompt = applyChatTemplate([{ role: "user", content: "Hello" }]);
  assert.equal(prompt, "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n");
});

test("system + user wrap in ChatML", () => {
  const prompt = applyChatTemplate([
    { role: "system", content: "You are helpful." },
    { role: "user", content: "Hello" },
  ]);
  assert.equal(
    prompt,
    "<|im_start|>system\nYou are helpful.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n",
  );
});

test("enableThinking false prefills an empty think block", () => {
  const prompt = applyChatTemplate([{ role: "user", content: "Hello" }], {
    enableThinking: false,
  });
  assert.equal(
    prompt,
    "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
  );
});

test("addGenerationPrompt false stops after the last message", () => {
  const prompt = applyChatTemplate([{ role: "user", content: "Hello" }], {
    addGenerationPrompt: false,
  });
  assert.equal(prompt, "<|im_start|>user\nHello<|im_end|>\n");
});

test("history assistant think blocks are stripped after the next user turn", () => {
  const messages: ChatMessage[] = [
    { role: "user", content: "Hi" },
    { role: "assistant", content: "<think>\nreason\n</think>\n\nHey" },
    { role: "user", content: "Bye" },
  ];
  assert.equal(
    applyChatTemplate(messages),
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHey<|im_end|>\n<|im_start|>user\nBye<|im_end|>\n<|im_start|>assistant\n",
  );
});

test("completed assistant turn re-wraps think when it is after the last user", () => {
  const prompt = applyChatTemplate(
    [
      { role: "user", content: "Hi" },
      { role: "assistant", content: "<think>\nr\n</think>\n\nHello" },
    ],
    { addGenerationPrompt: false },
  );
  assert.equal(
    prompt,
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\nr\n</think>\n\nHello<|im_end|>\n",
  );
});

test("splitThink follows the Jinja split on </think>", () => {
  assert.deepEqual(splitThink("plain"), { reasoning: "", content: "plain" });
  assert.deepEqual(splitThink("<think>\nabc\n</think>\n\nhello"), {
    reasoning: "abc",
    content: "hello",
  });
});

test("applyChatTemplate rejects empty messages and unknown roles", () => {
  assert.throws(() => applyChatTemplate([]), /empty/);
  assert.throws(
    () => applyChatTemplate([{ role: "tool", content: "x" }] as unknown as ChatMessage[]),
    /unsupported role/,
  );
});

test("non-first system messages are emitted in the loop", () => {
  const prompt = applyChatTemplate(
    [
      { role: "system", content: "A" },
      { role: "user", content: "Hi" },
      { role: "system", content: "B" },
    ],
    { addGenerationPrompt: false },
  );
  assert.equal(
    prompt,
    "<|im_start|>system\nA<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>system\nB<|im_end|>\n",
  );
});

test(
  "ChatML user Hello encodes to the greedy-first fixture ids",
  { skip: modelPath === undefined },
  () => {
    assert.ok(modelPath);
    const chatCase = greedyFirst.cases.find((c) => c.prompt.startsWith("<|im_start|>"));
    assert.ok(chatCase);
    const prompt = applyChatTemplate([{ role: "user", content: "Hello" }]);
    assert.equal(prompt, chatCase.prompt);
    const tok = loadTokenizer(openGguf(modelPath));
    assert.deepEqual(tok.encode(prompt), chatCase.prompt_ids);
  },
);

test("last assistant without think is wrapped in an empty think block", () => {
  const prompt = applyChatTemplate(
    [
      { role: "user", content: "Hi" },
      { role: "assistant", content: "Hello" },
    ],
    { addGenerationPrompt: false },
  );
  assert.equal(
    prompt,
    "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHello<|im_end|>\n",
  );
});
