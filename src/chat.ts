/**
 * Hardcoded Qwen3 ChatML. Matches the GGUF `tokenizer.chat_template` no-tools
 * path (Jinja is out of scope). Used by the CLI and later by the HTTP server.
 *
 * Thinking: Qwen3 default is on. `enableThinking: false` prefills an empty
 * `<think>\n\n</think>\n\n` block so the model skips reasoning. Past assistant
 * turns drop their think block, same as the official template.
 */

export type ChatRole = "system" | "user" | "assistant";

export type ChatMessage = {
  role: ChatRole;
  content: string;
};

export type ChatTemplateOptions = {
  /** Append `<|im_start|>assistant\n` (and optional empty think). Default true. */
  addGenerationPrompt?: boolean;
  /** Qwen3 default: model writes `<think>` itself. Default true. */
  enableThinking?: boolean;
};

const IM_START = "<|im_start|>";
const IM_END = "<|im_end|>";
const THINK_OPEN = "<think>";
const THINK_CLOSE = "</think>";

function lstripNewlines(s: string): string {
  let i = 0;
  while (i < s.length && s[i] === "\n") i++;
  return s.slice(i);
}

function rstripNewlines(s: string): string {
  let i = s.length;
  while (i > 0 && s[i - 1] === "\n") i--;
  return s.slice(0, i);
}

function stripNewlines(s: string): string {
  return lstripNewlines(rstripNewlines(s));
}

function isRole(role: string): role is ChatRole {
  return role === "system" || role === "user" || role === "assistant";
}

function wrap(role: ChatRole, content: string): string {
  return `${IM_START}${role}\n${content}${IM_END}\n`;
}

/**
 * Split an assistant string into reasoning + visible content, matching
 * `content.split('</think>')` in the Qwen3 Jinja template.
 */
export function splitThink(content: string): { reasoning: string; content: string } {
  const close = content.indexOf(THINK_CLOSE);
  if (close < 0) return { reasoning: "", content };
  const before = content.slice(0, close);
  const after = content.slice(close + THINK_CLOSE.length);
  const open = before.lastIndexOf(THINK_OPEN);
  const rawReason = open >= 0 ? before.slice(open + THINK_OPEN.length) : before;
  return {
    reasoning: lstripNewlines(rstripNewlines(rawReason)),
    content: lstripNewlines(after),
  };
}

function lastUserIndex(messages: readonly ChatMessage[]): number {
  for (let i = messages.length - 1; i >= 0; i--) {
    const m = messages[i];
    if (m !== undefined && m.role === "user") return i;
  }
  return messages.length - 1;
}

function assistantTurn(
  message: ChatMessage,
  index: number,
  lastQueryIndex: number,
  isLast: boolean,
): string {
  const split = message.content.includes(THINK_CLOSE)
    ? splitThink(message.content)
    : { reasoning: "", content: message.content };
  const afterQuery = index > lastQueryIndex;
  if (afterQuery && (isLast || split.reasoning.length > 0)) {
    return (
      `${IM_START}assistant\n${THINK_OPEN}\n${stripNewlines(split.reasoning)}\n${THINK_CLOSE}\n\n` +
      `${lstripNewlines(split.content)}${IM_END}\n`
    );
  }
  return `${IM_START}assistant\n${split.content}${IM_END}\n`;
}

/** Render `messages` as Qwen3 ChatML. Does not add BOS (Qwen3 `add_bos` is false). */
export function applyChatTemplate(
  messages: readonly ChatMessage[],
  opts: ChatTemplateOptions = {},
): string {
  if (messages.length === 0) {
    throw new Error("applyChatTemplate: messages is empty");
  }
  for (let i = 0; i < messages.length; i++) {
    const m = messages[i];
    if (m === undefined) {
      throw new Error(`applyChatTemplate: messages[${i}] is missing`);
    }
    if (!isRole(m.role)) {
      throw new Error(`applyChatTemplate: unsupported role ${JSON.stringify(m.role)}`);
    }
    if (typeof m.content !== "string") {
      throw new Error(`applyChatTemplate: messages[${i}].content must be a string`);
    }
  }

  const addGenerationPrompt = opts.addGenerationPrompt ?? true;
  const enableThinking = opts.enableThinking ?? true;
  const lastQueryIndex = lastUserIndex(messages);

  let out = "";
  const first = messages[0];
  if (first !== undefined && first.role === "system") {
    out += wrap("system", first.content);
  }

  for (let i = 0; i < messages.length; i++) {
    const m = messages[i];
    if (m === undefined) continue;
    if (m.role === "system") {
      if (i === 0) continue;
      out += wrap("system", m.content);
      continue;
    }
    if (m.role === "user") {
      out += wrap("user", m.content);
      continue;
    }
    out += assistantTurn(m, i, lastQueryIndex, i === messages.length - 1);
  }

  if (addGenerationPrompt) {
    out += `${IM_START}assistant\n`;
    if (!enableThinking) {
      out += `${THINK_OPEN}\n\n${THINK_CLOSE}\n\n`;
    }
  }
  return out;
}
