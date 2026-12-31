/**
 * GGUF v2/v3 little-endian reader. Parses header, metadata, and the tensor
 * table. Tensor payloads stay on disk until `readTensorData` is called.
 */

import fs from "node:fs";

import {
  alignOffset,
  GGUF_DEFAULT_ALIGNMENT,
  GGUF_MAGIC,
  GgufValueType,
  tensorNBytes,
} from "./types.ts";

export type GgufMetadataValue = number | boolean | string | GgufMetadataValue[];

export type GgufTensorInfo = {
  name: string;
  /** GGUF dimension order: index 0 is innermost (contiguous). */
  shape: number[];
  type: number;
  /** Byte offset relative to the start of `tensor_data`. */
  offset: number;
  /** Absolute byte offset in the file / buffer. */
  fileOffset: number;
  nBytes: number;
};

export type GgufFile = {
  path: string | undefined;
  /** Set when parsed from an in-memory buffer. */
  bytes: Uint8Array | undefined;
  version: number;
  alignment: number;
  tensorCount: number;
  tensorDataOffset: number;
  metadata: Map<string, GgufMetadataValue>;
  tensors: GgufTensorInfo[];
};

type ByteSource = {
  position: number;
  read(n: number): Uint8Array;
};

class MemorySource implements ByteSource {
  position = 0;
  private readonly bytes: Uint8Array;
  constructor(bytes: Uint8Array) {
    this.bytes = bytes;
  }
  read(n: number): Uint8Array {
    if (this.position + n > this.bytes.length) {
      throw new Error(`unexpected EOF at byte ${this.position} (needed ${n} more)`);
    }
    const slice = this.bytes.subarray(this.position, this.position + n);
    this.position += n;
    return slice;
  }
}

class FileSource implements ByteSource {
  position = 0;
  private cacheOff = 0;
  private cache = Buffer.alloc(0);
  private readonly fd: number;

  constructor(fd: number) {
    this.fd = fd;
  }

  read(n: number): Uint8Array {
    const out = Buffer.allocUnsafe(n);
    let copied = 0;
    while (copied < n) {
      if (this.position < this.cacheOff || this.position >= this.cacheOff + this.cache.length) {
        const chunk = Buffer.allocUnsafe(256 * 1024);
        const got = fs.readSync(this.fd, chunk, 0, chunk.length, this.position);
        if (got === 0) {
          throw new Error(`unexpected EOF at byte ${this.position} (needed ${n - copied} more)`);
        }
        this.cache = chunk.subarray(0, got);
        this.cacheOff = this.position;
      }
      const cacheIndex = this.position - this.cacheOff;
      const take = Math.min(n - copied, this.cache.length - cacheIndex);
      this.cache.copy(out, copied, cacheIndex, cacheIndex + take);
      copied += take;
      this.position += take;
    }
    return new Uint8Array(out.buffer, out.byteOffset, out.byteLength);
  }
}

class BinaryReader {
  readonly src: ByteSource;
  constructor(src: ByteSource) {
    this.src = src;
  }

  get position(): number {
    return this.src.position;
  }

  bytes(n: number): Uint8Array {
    return this.src.read(n);
  }

  u8(): number {
    const b = this.src.read(1)[0];
    if (b === undefined) throw new Error(`unexpected EOF at byte ${this.position}`);
    return b;
  }

  i8(): number {
    const v = this.u8();
    return v > 127 ? v - 256 : v;
  }

  private view(n: number): DataView {
    const b = this.src.read(n);
    return new DataView(b.buffer, b.byteOffset, n);
  }

  u16(): number {
    return this.view(2).getUint16(0, true);
  }

  i16(): number {
    return this.view(2).getInt16(0, true);
  }

  u32(): number {
    return this.view(4).getUint32(0, true);
  }

  i32(): number {
    return this.view(4).getInt32(0, true);
  }

  f32(): number {
    return this.view(4).getFloat32(0, true);
  }

  f64(): number {
    return this.view(8).getFloat64(0, true);
  }

  u64(): number {
    const view = this.view(8);
    const lo = view.getUint32(0, true);
    const hi = view.getUint32(4, true);
    const v = lo + hi * 4294967296;
    if (!Number.isSafeInteger(v)) {
      throw new Error(`u64 ${String(v)} exceeds Number.MAX_SAFE_INTEGER`);
    }
    return v;
  }

  i64(): number {
    const view = this.view(8);
    const lo = view.getUint32(0, true);
    const hi = view.getInt32(4, true);
    const v = lo + hi * 4294967296;
    if (!Number.isSafeInteger(v)) {
      throw new Error(`i64 exceeds Number.MAX_SAFE_INTEGER`);
    }
    return v;
  }

  string(): string {
    const len = this.u64();
    if (len > 16 * 1024 * 1024) {
      throw new Error(`string length ${len} is implausibly large`);
    }
    return new TextDecoder("utf-8").decode(this.src.read(len));
  }

  value(type: number): GgufMetadataValue {
    switch (type) {
      case GgufValueType.Uint8:
        return this.u8();
      case GgufValueType.Int8:
        return this.i8();
      case GgufValueType.Uint16:
        return this.u16();
      case GgufValueType.Int16:
        return this.i16();
      case GgufValueType.Uint32:
        return this.u32();
      case GgufValueType.Int32:
        return this.i32();
      case GgufValueType.Float32:
        return this.f32();
      case GgufValueType.Bool: {
        const b = this.u8();
        if (b === 0) return false;
        if (b === 1) return true;
        throw new Error(`invalid bool value ${b} (want 0 or 1)`);
      }
      case GgufValueType.String:
        return this.string();
      case GgufValueType.Array: {
        const itemType = this.u32();
        const len = this.u64();
        if (len > 2_000_000) {
          throw new Error(`array length ${len} is implausibly large`);
        }
        const items: GgufMetadataValue[] = [];
        for (let i = 0; i < len; i++) {
          items.push(this.value(itemType));
        }
        return items;
      }
      case GgufValueType.Uint64:
        return this.u64();
      case GgufValueType.Int64:
        return this.i64();
      case GgufValueType.Float64:
        return this.f64();
      default:
        throw new Error(`unsupported GGUF metadata type ${type}`);
    }
  }
}

function parse(src: ByteSource, origin: { path?: string; bytes?: Uint8Array }): GgufFile {
  const r = new BinaryReader(src);

  const magic = r.u32();
  if (magic !== GGUF_MAGIC) {
    throw new Error(`not a GGUF file (magic 0x${magic.toString(16)})`);
  }

  const version = r.u32();
  if (version !== 2 && version !== 3) {
    throw new Error(`unsupported GGUF version ${version} (want 2 or 3)`);
  }

  const tensorCount = r.u64();
  const kvCount = r.u64();
  if (tensorCount > 1_000_000 || kvCount > 1_000_000) {
    throw new Error(`implausible header counts: tensors=${tensorCount} kv=${kvCount}`);
  }

  const metadata = new Map<string, GgufMetadataValue>();
  for (let i = 0; i < kvCount; i++) {
    const key = r.string();
    const type = r.u32();
    metadata.set(key, r.value(type));
  }

  const alignmentRaw = metadata.get("general.alignment");
  const alignment = typeof alignmentRaw === "number" && alignmentRaw > 0 ? alignmentRaw : GGUF_DEFAULT_ALIGNMENT;
  if (alignment % 8 !== 0) {
    throw new Error(`general.alignment ${alignment} must be a multiple of 8`);
  }

  const tensors: GgufTensorInfo[] = [];
  for (let i = 0; i < tensorCount; i++) {
    const name = r.string();
    const nDims = r.u32();
    if (nDims > 8) {
      throw new Error(`tensor ${name} has ${nDims} dims (max 8)`);
    }
    const shape: number[] = [];
    for (let d = 0; d < nDims; d++) {
      shape.push(r.u64());
    }
    const type = r.u32();
    const offset = r.u64();
    const nBytes = tensorNBytes(type, shape);
    tensors.push({
      name,
      shape,
      type,
      offset,
      fileOffset: 0, // filled after tensorDataOffset is known
      nBytes,
    });
  }

  const tensorDataOffset = alignOffset(r.position, alignment);
  for (const tensor of tensors) {
    tensor.fileOffset = tensorDataOffset + tensor.offset;
  }

  return {
    path: origin.path,
    bytes: origin.bytes,
    version,
    alignment,
    tensorCount,
    tensorDataOffset,
    metadata,
    tensors,
  };
}

export function parseGgufBytes(bytes: Uint8Array): GgufFile {
  return parse(new MemorySource(bytes), { bytes });
}

export function openGguf(path: string): GgufFile {
  const fd = fs.openSync(path, "r");
  try {
    return parse(new FileSource(fd), { path });
  } finally {
    fs.closeSync(fd);
  }
}

export function findTensor(file: GgufFile, name: string): GgufTensorInfo | undefined {
  return file.tensors.find((t) => t.name === name);
}

export function requireTensor(file: GgufFile, name: string): GgufTensorInfo {
  const tensor = findTensor(file, name);
  if (tensor === undefined) {
    throw new Error(`tensor not found: ${name}`);
  }
  return tensor;
}

/** Read `nBytes` starting `relOffset` bytes into the named tensor's payload. */
export function readTensorSlice(file: GgufFile, name: string, relOffset: number, nBytes: number): Uint8Array {
  const tensor = requireTensor(file, name);
  if (relOffset < 0 || nBytes < 0 || relOffset + nBytes > tensor.nBytes) {
    throw new Error(
      `slice [${relOffset}, ${relOffset + nBytes}) is outside tensor ${name} (${tensor.nBytes} bytes)`,
    );
  }
  const abs = tensor.fileOffset + relOffset;
  if (file.bytes !== undefined) {
    return file.bytes.subarray(abs, abs + nBytes);
  }
  if (file.path === undefined) {
    throw new Error(`cannot read tensor ${name}: GGUF has no path or in-memory bytes`);
  }
  const fd = fs.openSync(file.path, "r");
  try {
    const buf = Buffer.alloc(nBytes);
    let off = 0;
    while (off < nBytes) {
      const n = fs.readSync(fd, buf, off, nBytes - off, abs + off);
      if (n === 0) {
        throw new Error(`unexpected EOF reading tensor ${name}`);
      }
      off += n;
    }
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  } finally {
    fs.closeSync(fd);
  }
}

export function readTensorData(file: GgufFile, name: string): Uint8Array {
  const tensor = requireTensor(file, name);
  return readTensorSlice(file, name, 0, tensor.nBytes);
}

export function metadataString(meta: Map<string, GgufMetadataValue>, key: string): string | undefined {
  const v = meta.get(key);
  return typeof v === "string" ? v : undefined;
}

export function metadataNumber(meta: Map<string, GgufMetadataValue>, key: string): number | undefined {
  const v = meta.get(key);
  return typeof v === "number" ? v : undefined;
}

export function metadataArray(meta: Map<string, GgufMetadataValue>, key: string): GgufMetadataValue[] | undefined {
  const v = meta.get(key);
  return Array.isArray(v) ? v : undefined;
}
