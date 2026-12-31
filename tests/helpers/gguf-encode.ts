/**
 * Minimal GGUF writer for tests. Not part of the engine.
 */

import {
  alignOffset,
  GGUF_DEFAULT_ALIGNMENT,
  GGUF_MAGIC,
  GgufValueType,
  tensorNBytes,
} from "../../src/gguf/types.ts";

export type EncodeScalar =
  | string
  | boolean
  | number
  | { f32: number }
  | { f64: number }
  | { u32: number }
  | { u64: number }
  | { i32: number };

export type EncodeValue = EncodeScalar | EncodeScalar[];

export type EncodeTensor = {
  name: string;
  type: number;
  shape: number[];
  data: Uint8Array;
};

export type EncodeGgufOptions = {
  kv: Record<string, EncodeValue>;
  tensors?: EncodeTensor[];
  alignment?: number;
  version?: number;
};

class Writer {
  private readonly chunks: Buffer[] = [];
  pos = 0;

  push(buf: Buffer): void {
    this.chunks.push(buf);
    this.pos += buf.length;
  }

  u8(n: number): void {
    this.push(Buffer.from([n & 0xff]));
  }

  u32(n: number): void {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(n >>> 0);
    this.push(b);
  }

  i32(n: number): void {
    const b = Buffer.alloc(4);
    b.writeInt32LE(n);
    this.push(b);
  }

  u64(n: number): void {
    const b = Buffer.alloc(8);
    b.writeUInt32LE(n >>> 0, 0);
    b.writeUInt32LE(Math.floor(n / 4294967296), 4);
    this.push(b);
  }

  f32(n: number): void {
    const b = Buffer.alloc(4);
    b.writeFloatLE(n);
    this.push(b);
  }

  f64(n: number): void {
    const b = Buffer.alloc(8);
    b.writeDoubleLE(n);
    this.push(b);
  }

  string(s: string): void {
    const bytes = Buffer.from(s, "utf8");
    this.u64(bytes.length);
    this.push(bytes);
  }

  align(alignment: number): void {
    const next = alignOffset(this.pos, alignment);
    if (next > this.pos) this.push(Buffer.alloc(next - this.pos));
  }

  toBuffer(): Buffer {
    return Buffer.concat(this.chunks);
  }
}

function writeScalar(w: Writer, value: EncodeScalar, forcedType: number): void {
  switch (forcedType) {
    case GgufValueType.String:
      if (typeof value !== "string") throw new Error("expected string");
      w.string(value);
      return;
    case GgufValueType.Bool:
      if (typeof value !== "boolean") throw new Error("expected bool");
      w.u8(value ? 1 : 0);
      return;
    case GgufValueType.Uint32:
      if (typeof value !== "number") throw new Error("expected number");
      w.u32(value);
      return;
    case GgufValueType.Uint64:
      if (typeof value !== "number") throw new Error("expected number");
      w.u64(value);
      return;
    case GgufValueType.Int32:
      if (typeof value !== "number") throw new Error("expected number");
      w.i32(value);
      return;
    case GgufValueType.Float32:
      if (typeof value !== "number") throw new Error("expected number");
      w.f32(value);
      return;
    case GgufValueType.Float64:
      if (typeof value !== "number") throw new Error("expected number");
      w.f64(value);
      return;
    default:
      throw new Error(`unsupported forced type ${forcedType}`);
  }
}

type Classified =
  | { type: typeof GgufValueType.String; value: string }
  | { type: typeof GgufValueType.Bool; value: boolean }
  | { type: typeof GgufValueType.Uint32; value: number }
  | { type: typeof GgufValueType.Uint64; value: number }
  | { type: typeof GgufValueType.Int32; value: number }
  | { type: typeof GgufValueType.Float32; value: number }
  | { type: typeof GgufValueType.Float64; value: number }
  | { type: typeof GgufValueType.Array; itemType: number; values: EncodeScalar[] };

function classify(value: EncodeValue): Classified {
  if (Array.isArray(value)) {
    const first = value[0];
    let itemType: number = GgufValueType.Uint32;
    if (typeof first === "string") itemType = GgufValueType.String;
    else if (typeof first === "boolean") itemType = GgufValueType.Bool;
    return { type: GgufValueType.Array, itemType, values: value };
  }
  if (typeof value === "string") return { type: GgufValueType.String, value };
  if (typeof value === "boolean") return { type: GgufValueType.Bool, value };
  if (typeof value === "number") {
    if (Number.isInteger(value) && value >= 0 && value <= 0xffff_ffff) {
      return { type: GgufValueType.Uint32, value };
    }
    return { type: GgufValueType.Float32, value };
  }
  if ("f32" in value) return { type: GgufValueType.Float32, value: value.f32 };
  if ("f64" in value) return { type: GgufValueType.Float64, value: value.f64 };
  if ("u32" in value) return { type: GgufValueType.Uint32, value: value.u32 };
  if ("u64" in value) return { type: GgufValueType.Uint64, value: value.u64 };
  if ("i32" in value) return { type: GgufValueType.Int32, value: value.i32 };
  throw new Error("unhandled encode value");
}

function writeClassified(w: Writer, typed: Classified): void {
  switch (typed.type) {
    case GgufValueType.String:
      w.string(typed.value);
      break;
    case GgufValueType.Bool:
      w.u8(typed.value ? 1 : 0);
      break;
    case GgufValueType.Uint32:
      w.u32(typed.value);
      break;
    case GgufValueType.Uint64:
      w.u64(typed.value);
      break;
    case GgufValueType.Int32:
      w.i32(typed.value);
      break;
    case GgufValueType.Float32:
      w.f32(typed.value);
      break;
    case GgufValueType.Float64:
      w.f64(typed.value);
      break;
    case GgufValueType.Array:
      w.u32(typed.itemType);
      w.u64(typed.values.length);
      for (const item of typed.values) {
        writeScalar(w, item, typed.itemType);
      }
      break;
  }
}

export function encodeGguf(opts: EncodeGgufOptions): Uint8Array {
  const alignment = opts.alignment ?? GGUF_DEFAULT_ALIGNMENT;
  const version = opts.version ?? 3;
  const tensors = opts.tensors ?? [];
  const keys = Object.keys(opts.kv);

  const w = new Writer();
  w.u32(GGUF_MAGIC);
  w.u32(version);
  w.u64(tensors.length);
  w.u64(keys.length);

  for (const key of keys) {
    const value = opts.kv[key];
    if (value === undefined) continue;
    w.string(key);
    const typed = classify(value);
    w.u32(typed.type);
    writeClassified(w, typed);
  }

  const offsets: number[] = [];
  let dataOffset = 0;
  for (const tensor of tensors) {
    const nBytes = tensorNBytes(tensor.type, tensor.shape);
    if (tensor.data.byteLength !== nBytes) {
      throw new Error(
        `tensor ${tensor.name}: data is ${tensor.data.byteLength} bytes, expected ${nBytes}`,
      );
    }
    offsets.push(dataOffset);
    dataOffset = alignOffset(dataOffset + nBytes, alignment);
  }

  for (let i = 0; i < tensors.length; i++) {
    const tensor = tensors[i];
    const offset = offsets[i];
    if (tensor === undefined || offset === undefined) continue;
    w.string(tensor.name);
    w.u32(tensor.shape.length);
    for (const dim of tensor.shape) w.u64(dim);
    w.u32(tensor.type);
    w.u64(offset);
  }

  w.align(alignment);

  for (let i = 0; i < tensors.length; i++) {
    const tensor = tensors[i];
    if (tensor === undefined) continue;
    w.push(Buffer.from(tensor.data.buffer, tensor.data.byteOffset, tensor.data.byteLength));
    if (i !== tensors.length - 1) w.align(alignment);
  }

  return new Uint8Array(w.toBuffer());
}
