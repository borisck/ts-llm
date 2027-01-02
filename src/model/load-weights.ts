/**
 * GGUF → Qwen3Weights. Not imported by the tiny-net / visualisation path.
 */

import {
  findTensor,
  readTensorData,
  requireTensor,
  type GgufFile,
} from "../gguf/reader.ts";
import { elementCount, GgmlType } from "../gguf/types.ts";
import { type GemvMatrix, type Q8Matrix } from "../math/backend.ts";
import { dequantTensor } from "../quant/dequant.ts";
import type { Qwen3Config } from "./config.ts";
import {
  kvDim,
  qDim,
  validateQwen3Config,
  validateQwen3Weights,
  type Qwen3LayerWeights,
  type Qwen3Weights,
} from "./weights.ts";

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
