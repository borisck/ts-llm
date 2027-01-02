/**
 * Record a tiny-net trace as JSON for the static V1 page.
 * Prefill token 3 (no logits), decode token 7, then greedy sample.
 */
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

import { runTinyTrace, type RecordedTrace } from "./run.ts";
import { TINY_TOKENS } from "./tiny.ts";

export type { JsonEvent, JsonTensor, RecordedTrace, RunTinyOptions } from "./run.ts";
export { runTinyTrace } from "./run.ts";

export function recordedTracePath(): string {
  const here = path.dirname(fileURLToPath(import.meta.url));
  return path.join(here, "..", "..", "viz", "trace-tiny.json");
}

export function recordTinyTrace(): RecordedTrace {
  return runTinyTrace([...TINY_TOKENS]);
}

export function writeTinyTrace(file = recordedTracePath()): string {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, `${JSON.stringify(recordTinyTrace())}\n`);
  return file;
}

const entry = process.argv[1];
if (entry !== undefined && import.meta.url === pathToFileURL(entry).href) {
  const file = writeTinyTrace();
  console.log(`wrote ${file}`);
}
