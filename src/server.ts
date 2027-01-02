/**
 * OpenAI-compatible HTTP frontend. Node `http` only.
 * Chat routes use applyChatTemplate(); completions use the raw prompt.
 * generate() is an async iterator of pieces; streaming is SSE around it.
 */

import http from "node:http";
import path from "node:path";

import { applyChatTemplate, type ChatMessage } from "./chat.ts";
import { generate, type GeneratedToken } from "./generate.ts";
import type { LoadedModel } from "./index.ts";
import { OPENAPI } from "./openapi.ts";

const BODY_LIMIT = 1_000_000;

export type InferenceParams = {
  n: number;
  temp: number;
  topK: number;
  seed: number;
};

export type ServerEngine = {
  id: string;
  promptTokenCount: (prompt: string) => number;
  generate: (prompt: string, opts: InferenceParams) => AsyncIterable<GeneratedToken>;
};

export type ServerDefaults = {
  n: number;
  temp: number;
  topK: number;
  seed: number;
  enableThinking: boolean;
};

const DEFAULTS: ServerDefaults = {
  n: 16,
  temp: 0,
  topK: 0,
  seed: 0,
  enableThinking: true,
};

export type CreateServerOptions = {
  engine: ServerEngine;
  defaults?: Partial<ServerDefaults>;
  now?: () => number;
  completionId?: (kind: "chatcmpl" | "cmpl") => string;
};

export class HttpError extends Error {
  readonly status: number;
  readonly type: string;
  constructor(status: number, message: string, type = "invalid_request_error") {
    super(message);
    this.name = "HttpError";
    this.status = status;
    this.type = type;
  }
}

function basenameNoExt(filePath: string): string {
  const base = path.basename(filePath);
  return base.replace(/\.gguf$/i, "") || base;
}

/** Model id: GGUF `general.name`, else the filename without `.gguf`. */
export function modelId(loaded: LoadedModel): string {
  return loaded.config.name ?? basenameNoExt(loaded.path);
}

export function engineFromLoaded(loaded: LoadedModel): ServerEngine {
  return {
    id: modelId(loaded),
    promptTokenCount: (prompt) => loaded.tokenizer.encode(prompt).length,
    generate: (prompt, opts) => generate(loaded, prompt, opts),
  };
}

function createQueue(): <T>(fn: () => Promise<T>) => Promise<T> {
  let tail: Promise<void> = Promise.resolve();
  return function enqueue<T>(fn: () => Promise<T>): Promise<T> {
    const run = tail.then(fn, fn);
    tail = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  };
}

function setCors(res: http.ServerResponse): void {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Headers", "*");
  res.setHeader("Access-Control-Allow-Methods", "GET, POST, OPTIONS");
}

function writeJson(res: http.ServerResponse, status: number, body: unknown): void {
  const json = JSON.stringify(body);
  setCors(res);
  res.writeHead(status, {
    "Content-Type": "application/json; charset=utf-8",
    "Content-Length": Buffer.byteLength(json),
  });
  res.end(json);
}

function writeError(res: http.ServerResponse, err: HttpError): void {
  writeJson(res, err.status, {
    error: { message: err.message, type: err.type, code: null },
  });
}

function beginSse(res: http.ServerResponse): void {
  setCors(res);
  res.writeHead(200, {
    "Content-Type": "text/event-stream; charset=utf-8",
    "Cache-Control": "no-cache, no-transform",
    Connection: "keep-alive",
    "X-Accel-Buffering": "no",
  });
}

function writeSse(res: http.ServerResponse, data: unknown): void {
  if (data === "[DONE]") {
    res.write("data: [DONE]\n\n");
    return;
  }
  res.write(`data: ${JSON.stringify(data)}\n\n`);
}

async function readBody(req: http.IncomingMessage): Promise<string> {
  const declared = req.headers["content-length"];
  if (declared !== undefined) {
    const n = Number(declared);
    if (Number.isFinite(n) && n > BODY_LIMIT) {
      throw new HttpError(413, "request body too large");
    }
  }
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of req) {
    const buf = typeof chunk === "string" ? Buffer.from(chunk) : chunk;
    size += buf.length;
    if (size > BODY_LIMIT) {
      throw new HttpError(413, "request body too large");
    }
    chunks.push(buf);
  }
  return Buffer.concat(chunks).toString("utf8");
}

function parseJsonBody(text: string): Record<string, unknown> {
  if (text.trim() === "") {
    throw new HttpError(400, "request body is empty");
  }
  let value: unknown;
  try {
    value = JSON.parse(text);
  } catch {
    throw new HttpError(400, "request body is not valid JSON");
  }
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new HttpError(400, "request body must be a JSON object");
  }
  return value as Record<string, unknown>;
}

function optBoolean(value: unknown, name: string): boolean | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "boolean") {
    throw new HttpError(400, `${name} must be a boolean`);
  }
  return value;
}

function optNumber(value: unknown, name: string): number | undefined {
  if (value === undefined || value === null) return undefined;
  if (typeof value !== "number" || !Number.isFinite(value)) {
    throw new HttpError(400, `${name} must be a number`);
  }
  return value;
}

function requireNonNegInt(value: number, name: string): number {
  if (!Number.isInteger(value) || value < 0) {
    throw new HttpError(400, `${name} must be a non-negative integer`);
  }
  return value;
}

function parseStop(value: unknown): string[] {
  if (value === undefined || value === null) return [];
  if (typeof value === "string") return value.length === 0 ? [] : [value];
  if (!Array.isArray(value)) {
    throw new HttpError(400, "stop must be a string or array of strings");
  }
  const out: string[] = [];
  for (const item of value) {
    if (typeof item !== "string") {
      throw new HttpError(400, "stop must be a string or array of strings");
    }
    if (item.length > 0) out.push(item);
  }
  return out;
}

function parsePrompt(value: unknown): string {
  if (typeof value === "string") return value;
  if (Array.isArray(value) && value.every((x) => typeof x === "string")) {
    return (value as string[]).join("");
  }
  throw new HttpError(400, "prompt must be a string");
}

function parseMessages(value: unknown): ChatMessage[] {
  if (!Array.isArray(value) || value.length === 0) {
    throw new HttpError(400, "messages must be a non-empty array");
  }
  const out: ChatMessage[] = [];
  for (let i = 0; i < value.length; i++) {
    const m = value[i];
    if (m === null || typeof m !== "object" || Array.isArray(m)) {
      throw new HttpError(400, `messages[${i}] must be an object`);
    }
    const rec = m as Record<string, unknown>;
    const role = rec.role;
    if (role !== "system" && role !== "user" && role !== "assistant") {
      throw new HttpError(400, `messages[${i}].role is unsupported`);
    }
    if (typeof rec.content !== "string") {
      throw new HttpError(400, `messages[${i}].content must be a string`);
    }
    out.push({ role, content: rec.content });
  }
  return out;
}

function parseEnableThinking(body: Record<string, unknown>, fallback: boolean): boolean {
  const direct = optBoolean(body.enable_thinking, "enable_thinking");
  if (direct !== undefined) return direct;
  const kw = body.chat_template_kwargs;
  if (kw !== null && typeof kw === "object" && !Array.isArray(kw)) {
    const nested = optBoolean(
      (kw as Record<string, unknown>).enable_thinking,
      "chat_template_kwargs.enable_thinking",
    );
    if (nested !== undefined) return nested;
  }
  return fallback;
}

function parseInference(body: Record<string, unknown>, defaults: ServerDefaults): InferenceParams {
  const nRaw = optNumber(body.max_tokens, "max_tokens");
  const tempRaw = optNumber(body.temperature, "temperature");
  const topKRaw = optNumber(body.top_k, "top_k");
  const seedRaw = optNumber(body.seed, "seed");

  const n = nRaw === undefined ? defaults.n : requireNonNegInt(nRaw, "max_tokens");
  const temp = tempRaw === undefined ? defaults.temp : tempRaw;
  if (temp < 0) throw new HttpError(400, "temperature must be a non-negative number");
  const topK = topKRaw === undefined ? defaults.topK : requireNonNegInt(topKRaw, "top_k");
  let seed = seedRaw === undefined ? defaults.seed : seedRaw;
  if (!Number.isInteger(seed)) throw new HttpError(400, "seed must be an integer");
  seed = seed | 0;

  const nChoices = optNumber(body.n, "n");
  if (nChoices !== undefined && nChoices !== 1) {
    throw new HttpError(400, "n > 1 is not supported");
  }

  return { n, temp, topK, seed };
}

function responseModel(body: Record<string, unknown>, engineId: string): string {
  return typeof body.model === "string" && body.model.length > 0 ? body.model : engineId;
}

/** Index of the earliest stop substring, or -1. */
export function firstStopIndex(text: string, stops: readonly string[]): number {
  let best = -1;
  for (const s of stops) {
    if (s.length === 0) continue;
    const i = text.indexOf(s);
    if (i >= 0 && (best < 0 || i < best)) best = i;
  }
  return best;
}

export async function* tokensWithStop(
  tokens: AsyncIterable<GeneratedToken>,
  stops: readonly string[],
): AsyncGenerator<{ id: number; piece: string; stopped: boolean }> {
  let acc = "";
  for await (const tok of tokens) {
    const prev = acc.length;
    acc += tok.piece;
    const cut = firstStopIndex(acc, stops);
    if (cut >= 0) {
      yield { id: tok.id, piece: acc.slice(prev, cut), stopped: true };
      return;
    }
    yield { id: tok.id, piece: tok.piece, stopped: false };
  }
}

function usage(promptTokens: number, completionTokens: number) {
  return {
    prompt_tokens: promptTokens,
    completion_tokens: completionTokens,
    total_tokens: promptTokens + completionTokens,
  };
}

function mapEngineError(err: unknown): HttpError {
  if (err instanceof HttpError) return err;
  const message = err instanceof Error ? err.message : String(err);
  if (
    /tokenizes to 0 tokens/.test(message) ||
    /exceeds n_ctx/.test(message) ||
    /must be a/.test(message) ||
    /applyChatTemplate/.test(message)
  ) {
    return new HttpError(400, message);
  }
  return new HttpError(500, message, "server_error");
}

type RunResult = {
  text: string;
  completionTokens: number;
  promptTokens: number;
  finishReason: "stop" | "length";
};

async function runEngine(
  engine: ServerEngine,
  prompt: string,
  params: InferenceParams,
  stops: readonly string[],
): Promise<RunResult> {
  let promptTokens: number;
  try {
    promptTokens = engine.promptTokenCount(prompt);
  } catch (err) {
    throw mapEngineError(err);
  }
  let text = "";
  let completionTokens = 0;
  let hitStop = false;
  try {
    for await (const tok of tokensWithStop(engine.generate(prompt, params), stops)) {
      completionTokens++;
      text += tok.piece;
      if (tok.stopped) {
        hitStop = true;
        break;
      }
    }
  } catch (err) {
    throw mapEngineError(err);
  }
  const finishReason: "stop" | "length" =
    hitStop || completionTokens < params.n ? "stop" : "length";
  return { text, completionTokens, promptTokens, finishReason };
}

function chatPayload(
  id: string,
  created: number,
  model: string,
  result: RunResult,
): Record<string, unknown> {
  return {
    id,
    object: "chat.completion",
    created,
    model,
    choices: [
      {
        index: 0,
        message: { role: "assistant", content: result.text },
        finish_reason: result.finishReason,
        logprobs: null,
      },
    ],
    usage: usage(result.promptTokens, result.completionTokens),
  };
}

function completionPayload(
  id: string,
  created: number,
  model: string,
  result: RunResult,
): Record<string, unknown> {
  return {
    id,
    object: "text_completion",
    created,
    model,
    choices: [
      {
        index: 0,
        text: result.text,
        finish_reason: result.finishReason,
        logprobs: null,
      },
    ],
    usage: usage(result.promptTokens, result.completionTokens),
  };
}

async function streamEngine(
  res: http.ServerResponse,
  engine: ServerEngine,
  prompt: string,
  params: InferenceParams,
  stops: readonly string[],
  meta: { id: string; created: number; model: string; kind: "chat" | "completion" },
): Promise<void> {
  try {
    engine.promptTokenCount(prompt);
  } catch (err) {
    throw mapEngineError(err);
  }

  beginSse(res);
  let first = true;
  let completionTokens = 0;
  let hitStop = false;
  try {
    for await (const tok of tokensWithStop(engine.generate(prompt, params), stops)) {
      completionTokens++;
      if (tok.stopped) hitStop = true;
      if (meta.kind === "chat") {
        const delta: Record<string, string> = {};
        if (first) {
          delta.role = "assistant";
          first = false;
        }
        if (tok.piece.length > 0) delta.content = tok.piece;
        writeSse(res, {
          id: meta.id,
          object: "chat.completion.chunk",
          created: meta.created,
          model: meta.model,
          choices: [{ index: 0, delta, finish_reason: null, logprobs: null }],
        });
      } else {
        writeSse(res, {
          id: meta.id,
          object: "text_completion",
          created: meta.created,
          model: meta.model,
          choices: [{ index: 0, text: tok.piece, finish_reason: null, logprobs: null }],
        });
      }
      if (tok.stopped) break;
    }
  } catch (err) {
    const mapped = mapEngineError(err);
    writeSse(res, { error: { message: mapped.message, type: mapped.type, code: null } });
    res.end();
    return;
  }

  if (first && meta.kind === "chat") {
    writeSse(res, {
      id: meta.id,
      object: "chat.completion.chunk",
      created: meta.created,
      model: meta.model,
      choices: [
        {
          index: 0,
          delta: { role: "assistant" },
          finish_reason: null,
          logprobs: null,
        },
      ],
    });
  }

  const finishReason: "stop" | "length" =
    hitStop || completionTokens < params.n ? "stop" : "length";
  if (meta.kind === "chat") {
    writeSse(res, {
      id: meta.id,
      object: "chat.completion.chunk",
      created: meta.created,
      model: meta.model,
      choices: [{ index: 0, delta: {}, finish_reason: finishReason, logprobs: null }],
    });
  } else {
    writeSse(res, {
      id: meta.id,
      object: "text_completion",
      created: meta.created,
      model: meta.model,
      choices: [{ index: 0, text: "", finish_reason: finishReason, logprobs: null }],
    });
  }
  writeSse(res, "[DONE]");
  res.end();
}

function pathnameOf(req: http.IncomingMessage): string {
  try {
    return new URL(req.url ?? "/", "http://localhost").pathname;
  } catch {
    return "/";
  }
}

export function createServer(opts: CreateServerOptions): http.Server {
  const engine = opts.engine;
  const defaults: ServerDefaults = { ...DEFAULTS, ...opts.defaults };
  const now = opts.now ?? (() => Math.floor(Date.now() / 1000));
  let seq = 0;
  const completionId =
    opts.completionId ??
    ((kind: "chatcmpl" | "cmpl") => {
      seq += 1;
      return `${kind}-${seq}`;
    });
  const enqueue = createQueue();

  const server = http.createServer((req, res) => {
    void (async () => {
      try {
        setCors(res);
        const method = (req.method ?? "GET").toUpperCase();
        if (method === "OPTIONS") {
          res.writeHead(204);
          res.end();
          return;
        }

        const pathname = pathnameOf(req);

        if (method === "GET" && pathname === "/openapi.json") {
          writeJson(res, 200, OPENAPI);
          return;
        }

        if (method === "GET" && pathname === "/v1/models") {
          writeJson(res, 200, {
            object: "list",
            data: [
              {
                id: engine.id,
                object: "model",
                created: now(),
                owned_by: "ts-llm",
              },
            ],
          });
          return;
        }

        if (method === "POST" && pathname === "/v1/chat/completions") {
          const body = parseJsonBody(await readBody(req));
          const messages = parseMessages(body.messages);
          const params = parseInference(body, defaults);
          const stop = parseStop(body.stop);
          const stream = optBoolean(body.stream, "stream") ?? false;
          const enableThinking = parseEnableThinking(body, defaults.enableThinking);
          const model = responseModel(body, engine.id);
          let prompt: string;
          try {
            prompt = applyChatTemplate(messages, { enableThinking });
          } catch (err) {
            throw mapEngineError(err);
          }
          const created = now();
          const id = completionId("chatcmpl");
          await enqueue(async () => {
            if (stream) {
              await streamEngine(res, engine, prompt, params, stop, {
                id,
                created,
                model,
                kind: "chat",
              });
              return;
            }
            const result = await runEngine(engine, prompt, params, stop);
            writeJson(res, 200, chatPayload(id, created, model, result));
          });
          return;
        }

        if (method === "POST" && pathname === "/v1/completions") {
          const body = parseJsonBody(await readBody(req));
          const prompt = parsePrompt(body.prompt);
          const params = parseInference(body, defaults);
          const stop = parseStop(body.stop);
          const stream = optBoolean(body.stream, "stream") ?? false;
          const model = responseModel(body, engine.id);
          const created = now();
          const id = completionId("cmpl");
          await enqueue(async () => {
            if (stream) {
              await streamEngine(res, engine, prompt, params, stop, {
                id,
                created,
                model,
                kind: "completion",
              });
              return;
            }
            const result = await runEngine(engine, prompt, params, stop);
            writeJson(res, 200, completionPayload(id, created, model, result));
          });
          return;
        }

        if (method === "GET" && (pathname === "/v1/chat/completions" || pathname === "/v1/completions")) {
          throw new HttpError(405, `${pathname} is POST only`);
        }

        throw new HttpError(404, `unknown path ${pathname}`);
      } catch (err) {
        const mapped = mapEngineError(err);
        if (res.headersSent) {
          if (!res.writableEnded) res.end();
          return;
        }
        writeError(res, mapped);
      }
    })();
  });

  return server;
}

function clientHost(host: string): string {
  if (host === "0.0.0.0" || host === "::") return "127.0.0.1";
  return host.includes(":") ? `[${host}]` : host;
}

export type StartedServer = {
  server: http.Server;
  url: string;
  host: string;
  port: number;
  close: () => Promise<void>;
};

export async function startServer(
  opts: CreateServerOptions & { host?: string; port?: number },
): Promise<StartedServer> {
  const host = opts.host ?? "127.0.0.1";
  const port = opts.port ?? 0;
  const server = createServer(opts);
  await new Promise<void>((resolve, reject) => {
    const onError = (err: Error) => reject(err);
    server.once("error", onError);
    server.listen(port, host, () => {
      server.off("error", onError);
      resolve();
    });
  });
  const addr = server.address();
  if (addr === null || typeof addr === "string") {
    server.close();
    throw new Error("listen failed");
  }
  const bound = addr.port;
  const url = `http://${clientHost(host)}:${bound}`;
  return {
    server,
    url,
    host,
    port: bound,
    close: () =>
      new Promise((resolve, reject) => {
        server.close((err) => (err ? reject(err) : resolve()));
      }),
  };
}
