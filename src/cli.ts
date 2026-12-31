/**
 * Thin argv front-end. Phase 1: --help and --info. Generation comes later.
 */

import { pathToFileURL } from "node:url";

import { formatGgufInfo } from "./gguf/info.ts";
import { openGguf } from "./gguf/reader.ts";

export const HELP = `ts-llm — pure TypeScript LLM inference

Usage:
  ts-llm --help
  ts-llm --model <path> --info
  ts-llm --model <path> --prompt <text> [--n <int>] [--temp <float>]

Options:
  --model <path>   Path to a GGUF file
  --prompt <text>  Raw prompt (no chat template)
  --n <int>        Tokens to generate (default: 16)
  --temp <float>   Temperature; 0 is greedy (default: 0)
  --info           Print GGUF metadata and exit
  --help           Show this help
`;

export type CliArgs = {
  help: boolean;
  info: boolean;
  model: string | undefined;
  prompt: string | undefined;
  n: number;
  temp: number;
};

export function parseArgs(argv: string[]): CliArgs {
  const args: CliArgs = {
    help: false,
    info: false,
    model: undefined,
    prompt: undefined,
    n: 16,
    temp: 0,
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
      default:
        throw new Error(`unknown argument: ${arg}`);
    }
  }

  return args;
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

  console.error("ts-llm: generation is not implemented yet (phase 6+)");
  process.exitCode = 1;
}

const entry = process.argv[1];
if (entry !== undefined && import.meta.url === pathToFileURL(entry).href) {
  main();
}
