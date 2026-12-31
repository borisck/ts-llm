import { qwen3ConfigFromGguf } from "../model/config.ts";
import { ggmlTypeName } from "./types.ts";
import { metadataString, type GgufFile, type GgufMetadataValue } from "./reader.ts";

function isBulky(key: string, value: GgufMetadataValue): boolean {
  if (key.startsWith("tokenizer.ggml.tokens") || key.startsWith("tokenizer.ggml.merges")) return true;
  if (key.includes("scores") || key.includes("token_type")) return true;
  return Array.isArray(value) && value.length > 16;
}

function formatNumber(n: number): string {
  if (Number.isInteger(n)) return String(n);
  for (let digits = 1; digits <= 8; digits++) {
    const candidate = Number(n.toPrecision(digits));
    if (Math.fround(candidate) === Math.fround(n)) {
      if (candidate !== 0 && (Math.abs(candidate) < 1e-3 || Math.abs(candidate) >= 1e7)) {
        return candidate.toExponential();
      }
      return String(candidate);
    }
  }
  return String(n);
}

function formatScalar(value: GgufMetadataValue): string {
  if (typeof value === "string") return JSON.stringify(value);
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return formatNumber(value);
  if (Array.isArray(value)) {
    if (value.length <= 8) return `[${value.map(formatScalar).join(", ")}]`;
    return `array[${value.length}]`;
  }
  return String(value);
}

function pad(text: string, width: number): string {
  return text.length >= width ? text : text + " ".repeat(width - text.length);
}

function formatHparams(file: GgufFile): string | undefined {
  const arch = metadataString(file.metadata, "general.architecture");
  if (arch !== "qwen3") return undefined;

  const cfg = qwen3ConfigFromGguf(file);
  const rows: [string, string][] = [
    ["context_length", String(cfg.contextLength)],
    ["embedding_length", String(cfg.embeddingLength)],
    ["block_count", String(cfg.blockCount)],
    ["feed_forward_length", String(cfg.feedForwardLength)],
    ["attention.head_count", String(cfg.headCount)],
    ["attention.head_count_kv", String(cfg.headCountKv)],
    ["attention.key_length", String(cfg.keyLength)],
    ["attention.value_length", String(cfg.valueLength)],
    ["head_dim", String(cfg.keyLength)],
    ["rope.freq_base", formatNumber(cfg.ropeFreqBase)],
    ["attention.layer_norm_rms_epsilon", formatNumber(cfg.rmsNormEps)],
    ["vocab_size", String(cfg.vocabSize)],
  ];
  const keyWidth = Math.max(...rows.map(([k]) => k.length));
  const lines = [`layers: ${cfg.blockCount}`, "hyperparameters:"];
  for (const [k, v] of rows) {
    lines.push(`  ${pad(k, keyWidth)}  ${v}`);
  }
  return lines.join("\n");
}

export function formatGgufInfo(file: GgufFile): string {
  const arch = metadataString(file.metadata, "general.architecture") ?? "(unknown)";
  const name = metadataString(file.metadata, "general.name");
  const lines: string[] = [];

  if (file.path !== undefined) lines.push(`file: ${file.path}`);
  lines.push(`gguf version: ${file.version}`);
  lines.push(`alignment: ${file.alignment}`);
  lines.push(`architecture: ${arch}`);
  if (name !== undefined) lines.push(`name: ${name}`);
  lines.push(`tensors: ${file.tensorCount}`);
  lines.push("");

  const hparams = formatHparams(file);
  if (hparams !== undefined) {
    lines.push(hparams);
    lines.push("");
  }

  lines.push("metadata:");
  const keys = [...file.metadata.keys()].sort();
  const metaWidth = Math.max(8, ...keys.map((k) => k.length));
  for (const key of keys) {
    const value = file.metadata.get(key);
    if (value === undefined) continue;
    if (isBulky(key, value)) {
      const n = Array.isArray(value) ? value.length : 1;
      lines.push(`  ${pad(key, metaWidth)}  array[${n}]`);
    } else {
      lines.push(`  ${pad(key, metaWidth)}  ${formatScalar(value)}`);
    }
  }
  lines.push("");

  const nameWidth = Math.max(16, ...file.tensors.map((t) => t.name.length));
  lines.push("tensor table:");
  lines.push(`  ${pad("name", nameWidth)}  ${pad("type", 6)}  shape  nbytes`);
  for (const t of file.tensors) {
    const shape = `[${t.shape.join(", ")}]`;
    lines.push(`  ${pad(t.name, nameWidth)}  ${pad(ggmlTypeName(t.type), 6)}  ${shape}  ${t.nBytes}`);
  }
  lines.push("");
  return lines.join("\n");
}
