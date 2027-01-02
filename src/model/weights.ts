import {
  findTensor,
  readTensorData,
  requireTensor,
  type GgufFile,
} from "../gguf/reader.ts";
import { elementCount, GgmlType } from "../gguf/types.ts";
import { isQ8Matrix, type GemvMatrix, type Q8Matrix } from "../math/backend.ts";
import { dequantTensor } from "../quant/dequant.ts";
import { dequantRowQ8_0, q8_0RowBytes } from "../quant/q8_0.ts";
import type { Qwen3Config } from "./config.ts";

/**
 * One Qwen3 block, dequantized to f32.
 *
 * Layout matches ggml `mul_mat`: each weight is row-major `[rows, cols]`
 * with `y = W x`. GGUF lists dims innermost-first, so a tensor tagged
 * `{n_embd, n_out}` is `rows = n_out`, `cols = n_embd`.
 */
export type Qwen3LayerWeights = {
  /** `[n_embd]` */
  attnNorm: Float32Array;
  /** `[n_head * head_dim, n_embd]` */
  wq: GemvMatrix;
  /** `[n_kv * head_dim, n_embd]` */
  wk: GemvMatrix;
  /** `[n_kv * head_dim, n_embd]` */
  wv: GemvMatrix;
  /** `[n_embd, n_head * head_dim]` */
  wo: GemvMatrix;
  /** `[head_dim]` — RMSNorm each Q head before RoPE. */
  qNorm: Float32Array;
  /** `[head_dim]` — RMSNorm each K head before RoPE. */
  kNorm: Float32Array;
  /** `[n_embd]` */
  ffnNorm: Float32Array;
  /** `[n_ff, n_embd]` */
  ffnGate: GemvMatrix;
  /** `[n_ff, n_embd]` */
  ffnUp: GemvMatrix;
  /** `[n_embd, n_ff]` */
  ffnDown: GemvMatrix;
};

export type Qwen3Weights = {
  /** `[n_vocab, n_embd]` — row `t` is token `t`'s embedding. */
  tokenEmbd: GemvMatrix;
  /** `[n_embd]` */
  outputNorm: Float32Array;
  /**
   * `[n_vocab, n_embd]` lm_head. Same object as `tokenEmbd` when the
   * GGUF omits `output.weight` (Qwen3-0.6B).
   */
  output: GemvMatrix;
  layers: Qwen3LayerWeights[];
};

export function qDim(config: Qwen3Config): number {
  return config.headCount * config.keyLength;
}

export function kvDim(config: Qwen3Config): number {
  return config.headCountKv * config.keyLength;
}

export function validateQwen3Config(config: Qwen3Config): void {
  if (config.architecture !== "qwen3") {
    throw new Error(`expected architecture "qwen3", got ${JSON.stringify(config.architecture)}`);
  }
  if (config.headCount <= 0 || config.headCountKv <= 0) {
    throw new Error(`invalid head counts ${config.headCount}/${config.headCountKv}`);
  }
  if (config.headCount % config.headCountKv !== 0) {
    throw new Error(
      `head_count ${config.headCount} is not a multiple of head_count_kv ${config.headCountKv}`,
    );
  }
  if (config.keyLength !== config.valueLength) {
    throw new Error(`key_length ${config.keyLength} != value_length ${config.valueLength}`);
  }
  if (config.keyLength <= 0 || config.keyLength % 2 !== 0) {
    throw new Error(`head_dim ${config.keyLength} must be a positive even integer`);
  }
}

function requireLen(name: string, buf: Float32Array, n: number): void {
  if (buf.length !== n) {
    throw new Error(`${name} length ${buf.length} != ${n}`);
  }
}

function requireMatrix(name: string, A: GemvMatrix, rows: number, cols: number): void {
  if (isQ8Matrix(A)) {
    if (A.rows !== rows || A.cols !== cols) {
      throw new Error(`${name}: q8_0 [${A.rows}, ${A.cols}] != [${rows}, ${cols}]`);
    }
    const need = q8_0RowBytes(cols) * rows;
    if (A.data.byteLength !== need) {
      throw new Error(`${name}: q8_0 payload ${A.data.byteLength} != ${need}`);
    }
    return;
  }
  requireLen(name, A, rows * cols);
}

/** Copy row `row` of a gemv matrix into `out` (dequant one Q8_0 row if needed). */
export function copyWeightRow(A: GemvMatrix, row: number, cols: number, out: Float32Array): void {
  requireLen("out", out, cols);
  if (A instanceof Float32Array) {
    const n = A.length;
    if (n % cols !== 0) {
      throw new Error(`f32 matrix length ${n} is not a multiple of cols ${cols}`);
    }
    const rows = n / cols;
    if (!Number.isInteger(row) || row < 0 || row >= rows) {
      throw new Error(`row ${row} out of range 0..${rows - 1}`);
    }
    out.set(A.subarray(row * cols, row * cols + cols));
    return;
  }
  if (A.cols !== cols) {
    throw new Error(`q8_0 cols ${A.cols} != ${cols}`);
  }
  if (!Number.isInteger(row) || row < 0 || row >= A.rows) {
    throw new Error(`row ${row} out of range 0..${A.rows - 1}`);
  }
  const rowBytes = q8_0RowBytes(cols);
  dequantRowQ8_0(A.data.subarray(row * rowBytes, row * rowBytes + rowBytes), cols, out);
}

export function validateQwen3Weights(config: Qwen3Config, weights: Qwen3Weights): void {
  validateQwen3Config(config);
  const nEmbd = config.embeddingLength;
  const nFf = config.feedForwardLength;
  const nQ = qDim(config);
  const nKv = kvDim(config);
  const headDim = config.keyLength;

  requireMatrix("token_embd.weight", weights.tokenEmbd, config.vocabSize, nEmbd);
  requireLen("output_norm.weight", weights.outputNorm, nEmbd);
  requireMatrix("output.weight", weights.output, config.vocabSize, nEmbd);

  if (weights.layers.length !== config.blockCount) {
    throw new Error(`expected ${config.blockCount} layers, got ${weights.layers.length}`);
  }

  for (let i = 0; i < weights.layers.length; i++) {
    const layer = weights.layers[i];
    if (layer === undefined) throw new Error(`missing layer ${i}`);
    const p = `blk.${i}`;
    requireLen(`${p}.attn_norm.weight`, layer.attnNorm, nEmbd);
    requireMatrix(`${p}.attn_q.weight`, layer.wq, nQ, nEmbd);
    requireMatrix(`${p}.attn_k.weight`, layer.wk, nKv, nEmbd);
    requireMatrix(`${p}.attn_v.weight`, layer.wv, nKv, nEmbd);
    requireMatrix(`${p}.attn_output.weight`, layer.wo, nEmbd, nQ);
    requireLen(`${p}.attn_q_norm.weight`, layer.qNorm, headDim);
    requireLen(`${p}.attn_k_norm.weight`, layer.kNorm, headDim);
    requireLen(`${p}.ffn_norm.weight`, layer.ffnNorm, nEmbd);
    requireMatrix(`${p}.ffn_gate.weight`, layer.ffnGate, nFf, nEmbd);
    requireMatrix(`${p}.ffn_up.weight`, layer.ffnUp, nFf, nEmbd);
    requireMatrix(`${p}.ffn_down.weight`, layer.ffnDown, nEmbd, nFf);
  }
}

/**
 * Allocate f32 weights. `fill(i, name)` is called once per scalar in a
 * stable order so tests can build a deterministic tiny net. `output`
 * aliases `tokenEmbd` (tied head).
 */
export function allocQwen3Weights(
  config: Qwen3Config,
  fill: (i: number, name: string) => number = () => 0,
): Qwen3Weights {
  validateQwen3Config(config);
  let i = 0;
  const vec = (n: number, name: string): Float32Array => {
    const a = new Float32Array(n);
    for (let k = 0; k < n; k++) a[k] = fill(i++, name);
    return a;
  };

  const nEmbd = config.embeddingLength;
  const nFf = config.feedForwardLength;
  const nQ = qDim(config);
  const nKv = kvDim(config);
  const headDim = config.keyLength;

  const tokenEmbd = vec(config.vocabSize * nEmbd, "token_embd");
  const layers: Qwen3LayerWeights[] = [];
  for (let layer = 0; layer < config.blockCount; layer++) {
    layers.push({
      attnNorm: vec(nEmbd, "attn_norm"),
      wq: vec(nQ * nEmbd, "attn_q"),
      wk: vec(nKv * nEmbd, "attn_k"),
      wv: vec(nKv * nEmbd, "attn_v"),
      wo: vec(nEmbd * nQ, "attn_output"),
      qNorm: vec(headDim, "attn_q_norm"),
      kNorm: vec(headDim, "attn_k_norm"),
      ffnNorm: vec(nEmbd, "ffn_norm"),
      ffnGate: vec(nFf * nEmbd, "ffn_gate"),
      ffnUp: vec(nFf * nEmbd, "ffn_up"),
      ffnDown: vec(nEmbd * nFf, "ffn_down"),
    });
  }

  return {
    tokenEmbd,
    outputNorm: vec(nEmbd, "output_norm"),
    output: tokenEmbd,
    layers,
  };
}

export type WeightLoadProgress = {
  done: number;
  total: number;
  name: string;
};

export type LoadWeightsOptions = {
  onProgress?: (p: WeightLoadProgress) => void;
  /**
   * Keep 2D Q8_0 tensors packed for row-wise GEMV. F32/F16 still dequant
   * to f32. Default false (dequant every weight at load).
   */
  keepQ8?: boolean;
};

function requireShape(name: string, shape: readonly number[], expected: readonly number[]): void {
  if (shape.length !== expected.length) {
    throw new Error(
      `${name}: ${shape.length} dims [${shape.join(", ")}], expected [${expected.join(", ")}]`,
    );
  }
  for (let i = 0; i < expected.length; i++) {
    if (shape[i] !== expected[i]) {
      throw new Error(`${name}: shape [${shape.join(", ")}] != [${expected.join(", ")}]`);
    }
  }
}

/**
 * Load Qwen3 weights. Default dequantizes every tensor to f32. With
 * `keepQ8`, 2D Q8_0 tensors stay packed (`Q8Matrix`) for row-wise GEMV.
 * GGUF dims are innermost-first, which is already row-major `[rows, cols]`
 * for `gemv`. Missing `output.weight` ties the lm_head to `token_embd`.
 */
export function loadQwen3Weights(
  file: GgufFile,
  config: Qwen3Config,
  opts: LoadWeightsOptions = {},
): Qwen3Weights {
  validateQwen3Config(config);
  const nEmbd = config.embeddingLength;
  const nFf = config.feedForwardLength;
  const nQ = qDim(config);
  const nKv = kvDim(config);
  const headDim = config.keyLength;
  const vocab = config.vocabSize;
  const nLayer = config.blockCount;
  const keepQ8 = opts.keepQ8 === true;

  const hasOutput = findTensor(file, "output.weight") !== undefined;
  const total = 2 + (hasOutput ? 1 : 0) + nLayer * 11;
  let done = 0;

  const finish = (name: string): void => {
    done++;
    opts.onProgress?.({ done, total, name });
  };

  const loadF32 = (name: string, shape: readonly number[]): Float32Array => {
    const info = requireTensor(file, name);
    requireShape(name, info.shape, shape);
    const data = dequantTensor(readTensorData(file, name), info.type, elementCount(shape));
    finish(name);
    return data;
  };

  const loadMat = (name: string, shape: readonly [number, number]): GemvMatrix => {
    const info = requireTensor(file, name);
    requireShape(name, info.shape, shape);
    const raw = readTensorData(file, name);
    finish(name);
    const cols = shape[0];
    const rows = shape[1];
    if (keepQ8 && info.type === GgmlType.Q8_0) {
      const packed: Q8Matrix = { kind: "q8_0", rows, cols, data: raw };
      return packed;
    }
    return dequantTensor(raw, info.type, elementCount(shape));
  };

  const tokenEmbd = loadMat("token_embd.weight", [nEmbd, vocab]);
  const outputNorm = loadF32("output_norm.weight", [nEmbd]);
  const output = hasOutput ? loadMat("output.weight", [nEmbd, vocab]) : tokenEmbd;

  const layers: Qwen3LayerWeights[] = [];
  for (let i = 0; i < nLayer; i++) {
    const p = `blk.${i}`;
    layers.push({
      attnNorm: loadF32(`${p}.attn_norm.weight`, [nEmbd]),
      wq: loadMat(`${p}.attn_q.weight`, [nEmbd, nQ]),
      wk: loadMat(`${p}.attn_k.weight`, [nEmbd, nKv]),
      wv: loadMat(`${p}.attn_v.weight`, [nEmbd, nKv]),
      wo: loadMat(`${p}.attn_output.weight`, [nQ, nEmbd]),
      qNorm: loadF32(`${p}.attn_q_norm.weight`, [headDim]),
      kNorm: loadF32(`${p}.attn_k_norm.weight`, [headDim]),
      ffnNorm: loadF32(`${p}.ffn_norm.weight`, [nEmbd]),
      ffnGate: loadMat(`${p}.ffn_gate.weight`, [nEmbd, nFf]),
      ffnUp: loadMat(`${p}.ffn_up.weight`, [nEmbd, nFf]),
      ffnDown: loadMat(`${p}.ffn_down.weight`, [nFf, nEmbd]),
    });
  }

  const weights: Qwen3Weights = { tokenEmbd, outputNorm, output, layers };
  validateQwen3Weights(config, weights);
  return weights;
}
