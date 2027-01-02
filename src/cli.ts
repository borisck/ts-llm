/**
 * Thin argv front-end: --info, raw --prompt, and optional Qwen3 ChatML.
 */

import { createInterface } from "node:readline/promises";
import { pathToFileURL } from "node:url";
import v8 from "node:v8";

import { applyChatTemplate, type ChatMessage } from "./chat.ts";
import { formatGgufInfo } from "./gguf/info.ts";
import { openGguf } from "./gguf/reader.ts";
import {
  generate,
  DEFAULT_N_CTX,
  engineFromLoaded,
  isBackendName,
  load,
  logitsForPrompt,
  modelId,
  startServer,
  type BackendName,
  type LoadedModel,
} from "./index.ts";
import { argmax, logitsDigest, topK } from "./sample.ts";
import type { Tokenizer } from "./tokenizer/bpe.ts";

export const HELP = `ts-llm — pure TypeScript LLM inference

Usage:
  ts-llm --help
  ts-llm --model <path> --info
  ts-llm --model <path> --prompt <text> [options]
  ts-llm --model <path> --prompt <text> --system <text> [options]
  ts-llm --model <path> --interactive [--system <text>] [--prompt <text>] [options]
  ts-llm --model <path> --serve [--host <addr>] [--port <int>] [options]

Default load dequantizes Q8_0 weights to f32 (~2.4 GB for Qwen3-0.6B). Run with
  node --max-old-space-size=8192
or npm run cli -- ...
--backend q8 keeps packed Q8_0 (~0.6 GB) and dequants one row per GEMV.

--prompt alone is raw bytes (no chat template), for greedy identity vs llama.cpp.
--system and --interactive wrap turns in hardcoded Qwen3 ChatML.
--serve is an OpenAI-compatible HTTP frontend on the same generate() path.

Options:
  --model <path>           Path to a GGUF file
  --prompt <text>          Raw prompt, or user turn with --system/--interactive
  --system <text>          System message; applies Qwen3 ChatML
  --interactive            Chat REPL (ChatML). /exit to quit, /reset to clear
  --no-think               Disable Qwen3 thinking (empty <think> block)
  --n <int>                Tokens to generate (default: 16; raise this for chat)
  --ids                    Print generated token ids instead of decoded text
  --temp <float>           Temperature (default: 0 = greedy)
  --top-k <int>            Sample from the k highest logits (default: 0 = all)
  --seed <int>             RNG seed for temp > 0 (default: 0)
  --n-ctx <int>            KV cache length (default: ${DEFAULT_N_CTX})
  --backend <name>         naive (default, dequant-at-load), q8 (row-wise Q8_0 GEMV),
                           q8dot (experimental integer vec_dot), wasm (stub)
  --dump-logits            Print last-position hash, argmax, min/max, top-8 (stderr)
  --stop-after-layer <k>   Run layers 0..=k only, then the lm_head (debug)
  --serve                  OpenAI-compatible HTTP server
  --host <addr>            Bind address for --serve (default: 127.0.0.1)
  --port <int>             Bind port for --serve (default: 8080)
  --info                   Print GGUF metadata and exit
  --help                   Show this help
`;

export type CliArgs = {
  help: boolean;
  info: boolean;
  dumpLogits: boolean;
  ids: boolean;
  interactive: boolean;
  noThink: boolean;
  serve: boolean;
  model: string | undefined;
  prompt: string | undefined;
  system: string | undefined;
  host: string;
  port: number;
  n: number;
  temp: number;
  topK: number;
  seed: number;
  nCtx: number | undefined;
  stopAfterLayer: number | undefined;
  backend: BackendName;
};

export function parseArgs(argv: string[]): CliArgs {
  const args: CliArgs = {
    help: false,
    info: false,
    dumpLogits: false,
    ids: false,
    interactive: false,
    noThink: false,
    serve: false,
    model: undefined,
    prompt: undefined,
    system: undefined,
    host: "127.0.0.1",
    port: 8080,
    n: 16,
    temp: 0,
    topK: 0,
    seed: 0,
    nCtx: undefined,
    stopAfterLayer: undefined,
    backend: "naive",
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === undefined) break;

    const take = (flag: string): string => {
      const value = argv[++i];
      if (value === undefined) {
        throw new Error(`${flag} requires a value`);
      }
      return value;
    };

    switch (arg) {
      case "--help":
      case "-h":
        args.help = true;
        break;
      case "--info":
        args.info = true;
        break;
      case "--dump-logits":
        args.dumpLogits = true;
        break;
      case "--ids":
        args.ids = true;
        break;
      case "--model":
        args.model = take("--model");
        break;
      case "--prompt":
        args.prompt = take("--prompt");
        break;
      case "--system":
        args.system = take("--system");
        break;
      case "--interactive":
      case "-i":
        args.interactive = true;
        break;
      case "--no-think":
        args.noThink = true;
        break;
      case "--serve":
        args.serve = true;
        break;
      case "--host":
        args.host = take("--host");
        break;
      case "--port":
        args.port = Number(take("--port"));
        if (!Number.isInteger(args.port) || args.port < 1 || args.port > 65535) {
          throw new Error("--port must be an integer 1..65535");
        }
        break;
      case "--n":
        args.n = Number(take("--n"));
        if (!Number.isInteger(args.n) || args.n < 0) {
          throw new Error("--n must be a non-negative integer");
        }
        break;
      case "--temp":
        args.temp = Number(take("--temp"));
        if (!Number.isFinite(args.temp) || args.temp < 0) {
          throw new Error("--temp must be a non-negative number");
        }
        break;
      case "--top-k":
        args.topK = Number(take("--top-k"));
        if (!Number.isInteger(args.topK) || args.topK < 0) {
          throw new Error("--top-k must be a non-negative integer");
        }
        break;
      case "--seed":
        args.seed = Number(take("--seed"));
        if (!Number.isInteger(args.seed)) {
          throw new Error("--seed must be an integer");
        }
        break;
      case "--n-ctx":
        args.nCtx = Number(take("--n-ctx"));
        if (!Number.isInteger(args.nCtx) || args.nCtx <= 0) {
          throw new Error("--n-ctx must be a positive integer");
        }
        break;
      case "--backend": {
        const name = take("--backend");
        if (!isBackendName(name)) {
          throw new Error(`--backend must be naive, q8, q8dot, or wasm (got ${JSON.stringify(name)})`);
        }
        args.backend = name;
        break;
      }
      case "--stop-after-layer":
        args.stopAfterLayer = Number(take("--stop-after-layer"));
        if (!Number.isInteger(args.stopAfterLayer) || args.stopAfterLayer < -1) {
          throw new Error("--stop-after-layer must be an integer >= -1");
        }
        break;
      default:
        throw new Error(`unknown argument: ${arg}`);
    }
  }

  return args;
}

function pad(text: string, width: number): string {
  return text.length >= width ? text : text + " ".repeat(width - text.length);
}

function formatPiece(tokenizer: Tokenizer, id: number): string {
  try {
    return JSON.stringify(tokenizer.decode([id]));
  } catch {
    return `"<id ${id}>"`;
  }
}

function formatTop(tokenizer: Tokenizer, logits: Float32Array, k: number): string {
  const rows = topK(logits, k);
  const lines = [`top ${k}:`, `  ${pad("id", 8)}  ${pad("logit", 12)}  token`];
  for (const row of rows) {
    lines.push(
      `  ${pad(String(row.id), 8)}  ${row.logit.toFixed(6).padStart(12)}  ${formatPiece(tokenizer, row.id)}`,
    );
  }
  return lines.join("\n") + "\n";
}

function formatIds(ids: readonly number[]): string {
  return `[${ids.join(", ")}]`;
}

/** `12 token(s) in 45.0s  0.27 tokens/sec`. Omits the rate if elapsed is 0. */
export function formatTokenTiming(n: number, elapsedMs: number): string {
  const sec = elapsedMs / 1000;
  const line = `${n} token(s) in ${sec.toFixed(1)}s`;
  if (elapsedMs <= 0) return line;
  return `${line}  ${(n / sec).toFixed(2)} tokens/sec`;
}

function heapLimitMb(): number {
  return v8.getHeapStatistics().heap_size_limit / (1024 * 1024);
}

function warnHeap(backend: BackendName): void {
  const limit = heapLimitMb();
  const packed = backend === "q8" || backend === "q8dot";
  const need = packed ? 1500 : 4000;
  if (limit < need) {
    const hint = packed
      ? "Q8_0 packed weights are ~0.6 GB"
      : "use node --max-old-space-size=8192 (Q8_0 dequant is ~2.4 GB)";
    console.error(`ts-llm: heap limit is ${limit.toFixed(0)} MB; ${hint}`);
  }
}

function loadModel(model: string, nCtx: number | undefined, backend: BackendName): LoadedModel {
  warnHeap(backend);
  const t0 = Date.now();
  const loaded = load(model, {
    nCtx,
    backend,
    onProgress: (p) => {
      if (process.stderr.isTTY) {
        process.stderr.write(`\rloading weights ${p.done}/${p.total}`.padEnd(40));
      }
    },
  });
  if (process.stderr.isTTY) process.stderr.write("\r".padEnd(40) + "\r");
  process.stderr.write(
    `loaded ${loaded.config.name ?? "qwen3"} in ${((Date.now() - t0) / 1000).toFixed(1)}s  n_ctx=${loaded.nCtx}  backend=${backend}\n`,
  );
  return loaded;
}

export function oneShotPrompt(args: CliArgs, user: string): string {
  if (args.system === undefined) return user;
  return applyChatTemplate(
    [
      { role: "system", content: args.system },
      { role: "user", content: user },
    ],
    { enableThinking: !args.noThink },
  );
}

async function runPrompt(args: CliArgs): Promise<void> {
  if (args.model === undefined) {
    console.error("ts-llm: --prompt requires --model <path>");
    process.exitCode = 1;
    return;
  }
  if (args.prompt === undefined) {
    console.error("ts-llm: missing --prompt");
    process.exitCode = 1;
    return;
  }

  const loaded = loadModel(args.model, args.nCtx, args.backend);
  const prompt = oneShotPrompt(args, args.prompt);
  if (args.system !== undefined) {
    process.stderr.write(`chat template: Qwen3 ChatML  think=${args.noThink ? "off" : "on"}\n`);
  }

  process.stderr.write("running prefill...\n");
  const t1 = Date.now();
  const promptLogits = logitsForPrompt(loaded, prompt, {
    stopAfterLayer: args.stopAfterLayer,
  });
  process.stderr.write(`prefill ${formatTokenTiming(promptLogits.tokens.length, Date.now() - t1)}\n`);
  process.stderr.write(`prompt tokens (${promptLogits.tokens.length}): ${formatIds(promptLogits.tokens)}\n`);

  if (args.dumpLogits) {
    const d = logitsDigest(promptLogits.logits);
    process.stderr.write(
      `logits: n=${promptLogits.logits.length} argmax=${d.argmax} max=${d.max} min=${d.min} hash=${d.hash}\n`,
    );
    process.stderr.write(formatTop(loaded.tokenizer, promptLogits.logits, 8));
    process.stderr.write(
      `greedy first token: ${d.argmax} ${formatPiece(loaded.tokenizer, argmax(promptLogits.logits))}\n`,
    );
  }

  const ids: number[] = [];
  const t2 = Date.now();
  // `\r` on stderr shares the cursor with stdout on a TTY, so it would
  // overwrite streamed pieces. Only show a decode spinner when stdout is piped.
  const decodeProgress = process.stderr.isTTY && !process.stdout.isTTY;
  let produced = 0;
  for await (const tok of generate(loaded, prompt, {
    n: args.n,
    temp: args.temp,
    topK: args.topK,
    seed: args.seed,
    stopAfterLayer: args.stopAfterLayer,
    promptLogits,
  })) {
    ids.push(tok.id);
    produced++;
    if (decodeProgress) {
      process.stderr.write(`\rdecode ${produced}/${args.n}`.padEnd(40));
    }
    if (!args.ids) process.stdout.write(tok.piece);
  }
  if (decodeProgress) process.stderr.write("\r".padEnd(40) + "\r");
  if (args.ids) {
    process.stdout.write(formatIds(ids) + "\n");
  } else {
    process.stdout.write("\n");
  }
  process.stderr.write(`generated ${formatTokenTiming(ids.length, Date.now() - t2)}\n`);
}

function baseMessages(system: string | undefined): ChatMessage[] {
  return system === undefined ? [] : [{ role: "system", content: system }];
}

async function generateTurn(
  loaded: LoadedModel,
  args: CliArgs,
  messages: ChatMessage[],
): Promise<string> {
  const prompt = applyChatTemplate(messages, { enableThinking: !args.noThink });
  process.stderr.write("running prefill...\n");
  const t1 = Date.now();
  const promptLogits = logitsForPrompt(loaded, prompt, {
    stopAfterLayer: args.stopAfterLayer,
  });
  process.stderr.write(`prefill ${formatTokenTiming(promptLogits.tokens.length, Date.now() - t1)}\n`);

  let text = "";
  let nTok = 0;
  const t2 = Date.now();
  for await (const tok of generate(loaded, prompt, {
    n: args.n,
    temp: args.temp,
    topK: args.topK,
    seed: args.seed,
    stopAfterLayer: args.stopAfterLayer,
    promptLogits,
  })) {
    nTok++;
    text += tok.piece;
    process.stdout.write(tok.piece);
  }
  if (!text.endsWith("\n")) process.stdout.write("\n");
  process.stderr.write(`generated ${formatTokenTiming(nTok, Date.now() - t2)}\n`);
  return text;
}

async function runServe(args: CliArgs): Promise<void> {
  if (args.model === undefined) {
    console.error("ts-llm: --serve requires --model <path>");
    process.exitCode = 1;
    return;
  }
  if (args.interactive) {
    console.error("ts-llm: --serve cannot be combined with --interactive");
    process.exitCode = 1;
    return;
  }
  if (args.prompt !== undefined) {
    console.error("ts-llm: --serve cannot be combined with --prompt; POST /v1/completions instead");
    process.exitCode = 1;
    return;
  }
  if (args.system !== undefined) {
    console.error("ts-llm: --serve cannot be combined with --system; pass system in messages");
    process.exitCode = 1;
    return;
  }

  const loaded = loadModel(args.model, args.nCtx, args.backend);
  const engine = engineFromLoaded(loaded);
  const started = await startServer({
    engine,
    host: args.host,
    port: args.port,
    defaults: {
      n: args.n,
      temp: args.temp,
      topK: args.topK,
      seed: args.seed,
      enableThinking: !args.noThink,
    },
  });
  process.stderr.write(
    `serving ${started.url}  model=${modelId(loaded)}  think=${args.noThink ? "off" : "on"}\n` +
      `  GET  /v1/models  GET /openapi.json\n` +
      `  POST /v1/chat/completions  POST /v1/completions\n`,
  );
  await new Promise<void>(() => {
    /* run until SIGINT */
  });
}

async function runInteractive(args: CliArgs): Promise<void> {
  if (args.model === undefined) {
    console.error("ts-llm: --interactive requires --model <path>");
    process.exitCode = 1;
    return;
  }

  const loaded = loadModel(args.model, args.nCtx, args.backend);
  process.stderr.write(
    `chat template: Qwen3 ChatML  think=${args.noThink ? "off" : "on"}  /exit to quit, /reset to clear\n`,
  );

  const messages = baseMessages(args.system);
  const rl = createInterface({
    input: process.stdin,
    output: process.stderr,
    terminal: process.stdin.isTTY,
  });

  const turn = async (user: string): Promise<void> => {
    messages.push({ role: "user", content: user });
    const reply = await generateTurn(loaded, args, messages);
    messages.push({ role: "assistant", content: reply });
  };

  try {
    if (args.prompt !== undefined && args.prompt.length > 0) {
      process.stderr.write(`> ${args.prompt}\n`);
      await turn(args.prompt);
    }
    for (;;) {
      let line: string;
      try {
        line = await rl.question("> ");
      } catch {
        break;
      }
      const trimmed = line.trim();
      if (trimmed === "/exit" || trimmed === "/quit") break;
      if (trimmed === "/reset") {
        messages.length = 0;
        messages.push(...baseMessages(args.system));
        process.stderr.write("history cleared\n");
        continue;
      }
      if (trimmed === "") continue;
      await turn(line);
    }
  } finally {
    rl.close();
  }
}

export async function main(argv: string[] = process.argv.slice(2)): Promise<void> {
  let args: CliArgs;
  try {
    args = parseArgs(argv);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    console.error(`ts-llm: ${message}`);
    process.exitCode = 1;
    return;
  }

  if (args.help || argv.length === 0) {
    process.stdout.write(HELP);
    return;
  }

  if (args.info) {
    if (args.model === undefined) {
      console.error("ts-llm: --info requires --model <path>");
      process.exitCode = 1;
      return;
    }
    try {
      const gguf = openGguf(args.model);
      process.stdout.write(formatGgufInfo(gguf));
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`ts-llm: ${message}`);
      process.exitCode = 1;
    }
    return;
  }

  if (args.noThink && args.system === undefined && !args.interactive && !args.serve) {
    console.error("ts-llm: --no-think requires --system, --interactive, or --serve");
    process.exitCode = 1;
    return;
  }
  if (args.system !== undefined && args.prompt === undefined && !args.interactive && !args.serve) {
    console.error("ts-llm: --system requires --prompt or --interactive");
    process.exitCode = 1;
    return;
  }

  if (args.serve) {
    try {
      await runServe(args);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`ts-llm: ${message}`);
      process.exitCode = 1;
    }
    return;
  }

  if (args.interactive) {
    try {
      await runInteractive(args);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`ts-llm: ${message}`);
      process.exitCode = 1;
    }
    return;
  }

  if (args.prompt !== undefined) {
    try {
      await runPrompt(args);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`ts-llm: ${message}`);
      process.exitCode = 1;
    }
    return;
  }

  console.error("ts-llm: need --info, --prompt, --interactive, or --serve");
  process.exitCode = 1;
}

const entry = process.argv[1];
if (entry !== undefined && import.meta.url === pathToFileURL(entry).href) {
  await main();
}
