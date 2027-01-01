import type { Qwen3Config } from "./config.ts";
import { kvDim, validateQwen3Config } from "./weights.ts";

/**
 * Packed KV cache, f32.
 *
 * Layout of `k` and `v`: `[n_layer, n_kv_head, n_ctx, head_dim]` with
 * `head_dim` innermost. Decode writes one position per layer; GQA
 * attention reads `0..=pos` of the matching kv head.
 */
export type KvCache = {
  readonly nLayer: number;
  readonly nKvHead: number;
  readonly nCtx: number;
  readonly headDim: number;
  readonly k: Float32Array;
  readonly v: Float32Array;
};

export function createKvCache(config: Qwen3Config, nCtx = config.contextLength): KvCache {
  validateQwen3Config(config);
  if (!Number.isInteger(nCtx) || nCtx <= 0) {
    throw new Error(`n_ctx ${nCtx} must be a positive integer`);
  }
  const nLayer = config.blockCount;
  const nKvHead = config.headCountKv;
  const headDim = config.keyLength;
  const n = nLayer * nKvHead * nCtx * headDim;
  return {
    nLayer,
    nKvHead,
    nCtx,
    headDim,
    k: new Float32Array(n),
    v: new Float32Array(n),
  };
}

export function kvOffset(cache: KvCache, layer: number, kvHead: number, pos: number): number {
  if (layer < 0 || layer >= cache.nLayer) {
    throw new Error(`kv layer ${layer} out of range 0..${cache.nLayer - 1}`);
  }
  if (kvHead < 0 || kvHead >= cache.nKvHead) {
    throw new Error(`kv head ${kvHead} out of range 0..${cache.nKvHead - 1}`);
  }
  if (pos < 0 || pos >= cache.nCtx) {
    throw new Error(`kv pos ${pos} out of range 0..${cache.nCtx - 1}`);
  }
  return ((layer * cache.nKvHead + kvHead) * cache.nCtx + pos) * cache.headDim;
}

/** Write packed `[n_kv_head * head_dim]` K and V at `pos` for one layer. */
export function writeKv(
  cache: KvCache,
  layer: number,
  pos: number,
  k: Float32Array,
  v: Float32Array,
): void {
  const n = cache.nKvHead * cache.headDim;
  if (k.length !== n || v.length !== n) {
    throw new Error(`kv write expected ${n} elements, got k=${k.length} v=${v.length}`);
  }
  for (let h = 0; h < cache.nKvHead; h++) {
    const src = h * cache.headDim;
    const dst = kvOffset(cache, layer, h, pos);
    cache.k.set(k.subarray(src, src + cache.headDim), dst);
    cache.v.set(v.subarray(src, src + cache.headDim), dst);
  }
}

/** Byte size of one extra context token (both K and V, all layers). */
export function kvBytesPerToken(config: Qwen3Config): number {
  return config.blockCount * 2 * kvDim(config) * 4;
}
