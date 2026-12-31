/**
 * GGUF / ggml type tables. TypeScript `enum` is banned (`erasableSyntaxOnly`);
 * these are plain objects so Node can run the files as-is.
 *
 * Block sizes follow llama.cpp `GGML_QUANT_SIZES` (block elements, bytes/block).
 */

export const GGUF_MAGIC = 0x46554747; // "GGUF" as little-endian u32
export const GGUF_DEFAULT_ALIGNMENT = 32;

export const GgmlType = {
  F32: 0,
  F16: 1,
  Q4_0: 2,
  Q4_1: 3,
  Q5_0: 6,
  Q5_1: 7,
  Q8_0: 8,
  Q8_1: 9,
  Q2_K: 10,
  Q3_K: 11,
  Q4_K: 12,
  Q5_K: 13,
  Q6_K: 14,
  Q8_K: 15,
  IQ2_XXS: 16,
  IQ2_XS: 17,
  IQ3_XXS: 18,
  IQ1_S: 19,
  IQ4_NL: 20,
  IQ3_S: 21,
  IQ2_S: 22,
  IQ4_XS: 23,
  I8: 24,
  I16: 25,
  I32: 26,
  I64: 27,
  F64: 28,
  IQ1_M: 29,
  BF16: 30,
  TQ1_0: 34,
  TQ2_0: 35,
  MXFP4: 39,
  NVFP4: 40,
} as const;

export type GgmlType = (typeof GgmlType)[keyof typeof GgmlType];

export const GgufValueType = {
  Uint8: 0,
  Int8: 1,
  Uint16: 2,
  Int16: 3,
  Uint32: 4,
  Int32: 5,
  Float32: 6,
  Bool: 7,
  String: 8,
  Array: 9,
  Uint64: 10,
  Int64: 11,
  Float64: 12,
} as const;

export type GgufValueType = (typeof GgufValueType)[keyof typeof GgufValueType];

export type GgmlTypeInfo = {
  name: string;
  /** Elements per quantization block (1 for unquantized types). */
  blockSize: number;
  /** Bytes per block. */
  typeSize: number;
};

const QK_K = 256;

export const GGML_TYPE_INFO: { readonly [code: number]: GgmlTypeInfo } = {
  [GgmlType.F32]: { name: "F32", blockSize: 1, typeSize: 4 },
  [GgmlType.F16]: { name: "F16", blockSize: 1, typeSize: 2 },
  [GgmlType.Q4_0]: { name: "Q4_0", blockSize: 32, typeSize: 18 },
  [GgmlType.Q4_1]: { name: "Q4_1", blockSize: 32, typeSize: 20 },
  [GgmlType.Q5_0]: { name: "Q5_0", blockSize: 32, typeSize: 22 },
  [GgmlType.Q5_1]: { name: "Q5_1", blockSize: 32, typeSize: 24 },
  [GgmlType.Q8_0]: { name: "Q8_0", blockSize: 32, typeSize: 34 },
  [GgmlType.Q8_1]: { name: "Q8_1", blockSize: 32, typeSize: 40 },
  [GgmlType.Q2_K]: { name: "Q2_K", blockSize: QK_K, typeSize: 2 + 2 + QK_K / 16 + QK_K / 4 },
  [GgmlType.Q3_K]: { name: "Q3_K", blockSize: QK_K, typeSize: 2 + QK_K / 4 + QK_K / 8 + 12 },
  [GgmlType.Q4_K]: { name: "Q4_K", blockSize: QK_K, typeSize: 2 + 2 + QK_K / 2 + 12 },
  [GgmlType.Q5_K]: { name: "Q5_K", blockSize: QK_K, typeSize: 2 + 2 + QK_K / 2 + QK_K / 8 + 12 },
  [GgmlType.Q6_K]: { name: "Q6_K", blockSize: QK_K, typeSize: 2 + QK_K / 2 + QK_K / 4 + QK_K / 16 },
  [GgmlType.Q8_K]: { name: "Q8_K", blockSize: QK_K, typeSize: 4 + QK_K + QK_K / 8 },
  [GgmlType.IQ2_XXS]: { name: "IQ2_XXS", blockSize: QK_K, typeSize: 2 + QK_K / 4 },
  [GgmlType.IQ2_XS]: { name: "IQ2_XS", blockSize: QK_K, typeSize: 2 + QK_K / 4 + QK_K / 32 },
  [GgmlType.IQ3_XXS]: { name: "IQ3_XXS", blockSize: QK_K, typeSize: 2 + QK_K / 4 + QK_K / 8 },
  [GgmlType.IQ1_S]: { name: "IQ1_S", blockSize: QK_K, typeSize: 2 + QK_K / 8 + QK_K / 16 },
  [GgmlType.IQ4_NL]: { name: "IQ4_NL", blockSize: 32, typeSize: 18 },
  [GgmlType.IQ3_S]: { name: "IQ3_S", blockSize: QK_K, typeSize: 2 + QK_K / 4 + QK_K / 8 + QK_K / 32 + 4 },
  [GgmlType.IQ2_S]: { name: "IQ2_S", blockSize: QK_K, typeSize: 2 + QK_K / 4 + QK_K / 16 },
  [GgmlType.IQ4_XS]: { name: "IQ4_XS", blockSize: QK_K, typeSize: 2 + 2 + QK_K / 2 + QK_K / 64 },
  [GgmlType.I8]: { name: "I8", blockSize: 1, typeSize: 1 },
  [GgmlType.I16]: { name: "I16", blockSize: 1, typeSize: 2 },
  [GgmlType.I32]: { name: "I32", blockSize: 1, typeSize: 4 },
  [GgmlType.I64]: { name: "I64", blockSize: 1, typeSize: 8 },
  [GgmlType.F64]: { name: "F64", blockSize: 1, typeSize: 8 },
  [GgmlType.IQ1_M]: { name: "IQ1_M", blockSize: QK_K, typeSize: QK_K / 8 + QK_K / 16 + QK_K / 32 },
  [GgmlType.BF16]: { name: "BF16", blockSize: 1, typeSize: 2 },
  [GgmlType.TQ1_0]: { name: "TQ1_0", blockSize: QK_K, typeSize: 2 + 4 * 13 },
  [GgmlType.TQ2_0]: { name: "TQ2_0", blockSize: QK_K, typeSize: 2 + 64 },
  [GgmlType.MXFP4]: { name: "MXFP4", blockSize: 32, typeSize: 17 },
  [GgmlType.NVFP4]: { name: "NVFP4", blockSize: 64, typeSize: 36 },
};

export function ggmlTypeInfo(type: number): GgmlTypeInfo {
  const info = GGML_TYPE_INFO[type];
  if (info === undefined) {
    throw new Error(`unsupported ggml type ${type}`);
  }
  return info;
}

export function ggmlTypeName(type: number): string {
  return GGML_TYPE_INFO[type]?.name ?? `TYPE_${type}`;
}

export function elementCount(shape: readonly number[]): number {
  if (shape.length === 0) return 1;
  let n = 1;
  for (const dim of shape) {
    n *= dim;
  }
  return n;
}

export function tensorNBytes(type: number, shape: readonly number[]): number {
  const { blockSize, typeSize } = ggmlTypeInfo(type);
  const n = elementCount(shape);
  if (n % blockSize !== 0) {
    throw new Error(
      `tensor element count ${n} is not a multiple of block size ${blockSize} (type ${ggmlTypeName(type)})`,
    );
  }
  return (n / blockSize) * typeSize;
}

export function alignOffset(offset: number, alignment: number): number {
  return offset + ((alignment - (offset % alignment)) % alignment);
}
