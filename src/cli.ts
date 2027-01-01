/**
 * Thin argv front-end. Phase 6: --info, and --prompt → last-position top-5.
 */

import { pathToFileURL } from "node:url";
import v8 from "node:v8";

import { formatGgufInfo } from "./gguf/info.ts";
import { openGguf } from "./gguf/reader.ts";
import { DEFAULT_N_CTX, load, logitsForPrompt } from "./index.ts";
import { argmax, logitsDigest, topK } from "./sample.ts";
import type { Tokenizer } from "./tokenizer/bpe.ts";

export const HELP = `ts-llm — pure TypeScript LLM inference

Usage:
  ts-llm --help
  ts-llm --model <path> --info
  ts-llm --model <path> --prompt <text> [--n-ctx <int>] [--dump-logits]

Load dequantizes Q8_0 weights to f32 (~2.4 GB for Qwen3-0.6B). Run with
  node --max-old-space-size=8192
or npm run cli -- ...

Options:
  --model <path>           Path to a GGUF file
  --prompt <text>          Raw prompt (no chat template)
  --n <int>                Tokens to generate (phase 7; ignored for now)
  --temp <float>           Temperature; only 0 (greedy) is implemented
  --n-ctx <int>            KV cache length (default: ${DEFAULT_N_CTX})
  --dump-logits            Print last-position hash, argmax, min/max, top-8
  --stop-after-layer <k>   Run layers 0..=k only, then the lm_head (debug)
  --info                   Print GGUF metadata and exit
  --help                   Show this help
`;

export type CliArgs = {
  help: boolean;
  info: boolean;
  dumpLogits: boolean;
  model: string | undefined;
  prompt: string | undefined;
  n: number;
  temp: number;
  nCtx: number | undefined;
  stopAfterLayer: number | undefined;
};

export function parseArgs(argv: string[]): CliArgs {
  const args: CliArgs = {
    help: false,
    info: false,
    dumpLogits: false,
    model: undefined,
    prompt: undefined,
    n: 16,
    temp: 0,
    nCtx: undefined,
    stopAfterLayer: undefined,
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
      case "--model":
        args.model = take("--model");
        break;
      case "--prompt":
        args.prompt = take("--prompt");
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
      case "--n-ctx":
        args.nCtx = Number(take("--n-ctx"));
        if (!Number.isInteger(args.nCtx) || args.nCtx <= 0) {
          throw new Error("--n-ctx must be a positive integer");
        }
        break;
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

function heapLimitMb(): number {
  return v8.getHeapStatistics().heap_size_limit / (1024 * 1024);
}

function runPrompt(args: CliArgs): void {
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
  if (args.temp !== 0) {
    console.error("ts-llm: only greedy sampling (temp 0) is implemented");
    process.exitCode = 1;
    return;
  }

  const limit = heapLimitMb();
  if (limit < 4000) {
    console.error(
      `ts-llm: heap limit is ${limit.toFixed(0)} MB; use node --max-old-space-size=8192 (Q8_0 dequant is ~2.4 GB)`,
    );
  }

  const t0 = Date.now();
  const loaded = load(args.model, {
    nCtx: args.nCtx,
    onProgress: (p) => {
      if (process.stderr.isTTY) {
        process.stderr.write(`\rloading weights ${p.done}/${p.total}`.padEnd(40));
      }
    },
  });
  if (process.stderr.isTTY) process.stderr.write("\r".padEnd(40) + "\r");
  process.stderr.write(
    `loaded ${loaded.config.name ?? "qwen3"} in ${((Date.now() - t0) / 1000).toFixed(1)}s  n_ctx=${loaded.nCtx}\n`,
  );

  process.stderr.write("running prefill...\n");
  const t1 = Date.now();
  const { tokens, logits } = logitsForPrompt(loaded, args.prompt, {
    stopAfterLayer: args.stopAfterLayer,
  });
  process.stderr.write(`prefill ${tokens.length} token(s) in ${((Date.now() - t1) / 1000).toFixed(1)}s\n`);

  process.stdout.write(`prompt tokens (${tokens.length}): [${tokens.join(", ")}]\n`);
  if (args.dumpLogits) {
    const d = logitsDigest(logits);
    process.stdout.write(
      `logits: n=${logits.length} argmax=${d.argmax} max=${d.max} min=${d.min} hash=${d.hash}\n`,
    );
    process.stdout.write(formatTop(loaded.tokenizer, logits, 8));
  } else {
    process.stdout.write(formatTop(loaded.tokenizer, logits, 5));
  }
  const id = argmax(logits);
  process.stdout.write(`greedy first token: ${id} ${formatPiece(loaded.tokenizer, id)}\n`);
}

export function main(argv: string[] = process.argv.slice(2)): void {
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

  if (args.prompt !== undefined) {
    try {
      runPrompt(args);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      console.error(`ts-llm: ${message}`);
      process.exitCode = 1;
    }
    return;
  }

  console.error("ts-llm: need --info or --prompt");
  process.exitCode = 1;
}

const entry = process.argv[1];
if (entry !== undefined && import.meta.url === pathToFileURL(entry).href) {
  main();
}
