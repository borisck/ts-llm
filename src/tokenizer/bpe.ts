/**
 * GPT-2 byte-level BPE loaded from GGUF, with llama.cpp special-token partition
 * and the `qwen2` pre-split. `add_bos` follows the file (false for Qwen3).
 */

import {
  metadataArray,
  metadataNumber,
  metadataString,
  type GgufFile,
} from "../gguf/reader.ts";
import { gpt2ByteEncode, gpt2EncodedToBytes, splitQwen2 } from "./pre.ts";

export const TokenType = {
  Undefined: 0,
  Normal: 1,
  Unknown: 2,
  Control: 3,
  UserDefined: 4,
  Unused: 5,
  Byte: 6,
} as const;

export type TokenType = (typeof TokenType)[keyof typeof TokenType];

export type EncodeOptions = {
  /** llama.cpp `add_special`. Prepend BOS when the file asks. Default true. */
  addSpecial?: boolean;
  /** Split out CONTROL / UNKNOWN specials. USER_DEFINED always split. Default true. */
  parseSpecial?: boolean;
};

export type DecodeOptions = {
  /** Include CONTROL / UNKNOWN token text. Default true. */
  special?: boolean;
};

export type Tokenizer = {
  model: string;
  pre: string;
  tokens: string[];
  tokenTypes: number[];
  bosTokenId: number | undefined;
  eosTokenId: number | undefined;
  eotTokenId: number | undefined;
  addBos: boolean;
  addEos: boolean;
  encode(text: string, opts?: EncodeOptions): number[];
  decode(ids: readonly number[], opts?: DecodeOptions): string;
  /** Raw GPT-2 byte mapping for one id. Used by streaming UTF-8 decode. */
  tokenBytes(id: number, opts?: DecodeOptions): Uint8Array;
};

type Symbol = {
  prev: number;
  next: number;
  piece: string;
};

type Bigram = {
  rank: number;
  left: number;
  right: number;
  size: number;
};

function requireStringArray(file: GgufFile, key: string): string[] {
  const raw = metadataArray(file.metadata, key);
  if (raw === undefined) {
    throw new Error(`missing GGUF metadata key ${key}`);
  }
  const out: string[] = [];
  for (let i = 0; i < raw.length; i++) {
    const v = raw[i];
    if (typeof v !== "string") {
      throw new Error(`${key}[${i}] is not a string`);
    }
    out.push(v === "" ? `[EMPTY_${i}]` : v);
  }
  return out;
}

function better(a: Bigram, b: Bigram): boolean {
  return a.rank < b.rank || (a.rank === b.rank && a.left < b.left);
}

function popBest(queue: Bigram[]): Bigram | undefined {
  if (queue.length === 0) return undefined;
  let best = 0;
  for (let i = 1; i < queue.length; i++) {
    const cand = queue[i];
    const cur = queue[best];
    if (cand === undefined || cur === undefined) continue;
    if (better(cand, cur)) best = i;
  }
  const item = queue[best];
  const last = queue.pop();
  if (item === undefined) return undefined;
  if (best < queue.length && last !== undefined) {
    queue[best] = last;
  }
  return item;
}

function bpeMerge(encoded: string, ranks: Map<string, number>, tokenToId: Map<string, number>): number[] {
  const chars = [...encoded];
  if (chars.length === 0) return [];

  const symbols: Symbol[] = [];
  for (let i = 0; i < chars.length; i++) {
    const piece = chars[i];
    if (piece === undefined) continue;
    symbols.push({
      prev: i - 1,
      next: i + 1 < chars.length ? i + 1 : -1,
      piece,
    });
  }

  const rankOf = (left: string, right: string): number | undefined => ranks.get(`${left}\0${right}`);

  const queue: Bigram[] = [];
  const addBigram = (left: number, right: number): void => {
    if (left < 0 || right < 0) return;
    const l = symbols[left];
    const r = symbols[right];
    if (l === undefined || r === undefined || l.piece.length === 0 || r.piece.length === 0) return;
    const rank = rankOf(l.piece, r.piece);
    if (rank === undefined) return;
    queue.push({ rank, left, right, size: l.piece.length + r.piece.length });
  };

  for (let i = 1; i < symbols.length; i++) addBigram(i - 1, i);

  while (queue.length > 0) {
    const bigram = popBest(queue);
    if (bigram === undefined) break;
    const leftSym = symbols[bigram.left];
    const rightSym = symbols[bigram.right];
    if (leftSym === undefined || rightSym === undefined) continue;
    if (
      leftSym.piece.length === 0 ||
      rightSym.piece.length === 0 ||
      leftSym.piece.length + rightSym.piece.length !== bigram.size
    ) {
      continue;
    }

    leftSym.piece += rightSym.piece;
    rightSym.piece = "";
    leftSym.next = rightSym.next;
    if (rightSym.next >= 0) {
      const next = symbols[rightSym.next];
      if (next !== undefined) next.prev = bigram.left;
    }
    addBigram(leftSym.prev, bigram.left);
    addBigram(bigram.left, leftSym.next);
  }

  const ids: number[] = [];
  const emit = (piece: string): void => {
    const id = tokenToId.get(piece);
    if (id !== undefined) {
      ids.push(id);
      return;
    }
    if (piece.length > 1) {
      for (const ch of piece) emit(ch);
      return;
    }
    throw new Error(`BPE piece not in vocab: ${JSON.stringify(piece)}`);
  };

  for (const sym of symbols) {
    if (sym.piece.length > 0) emit(sym.piece);
  }
  return ids;
}

type Fragment =
  | { kind: "text"; text: string }
  | { kind: "token"; id: number };

function partitionSpecials(
  text: string,
  specials: readonly { id: number; text: string; type: number }[],
  parseSpecial: boolean,
): Fragment[] {
  let frags: Fragment[] = [{ kind: "text", text }];

  for (const special of specials) {
    if (!parseSpecial && (special.type === TokenType.Control || special.type === TokenType.Unknown)) {
      continue;
    }

    const next: Fragment[] = [];
    for (const frag of frags) {
      if (frag.kind !== "text") {
        next.push(frag);
        continue;
      }
      let remaining = frag.text;
      while (remaining.length > 0) {
        const idx = remaining.indexOf(special.text);
        if (idx < 0) {
          next.push({ kind: "text", text: remaining });
          break;
        }
        if (idx > 0) next.push({ kind: "text", text: remaining.slice(0, idx) });
        next.push({ kind: "token", id: special.id });
        remaining = remaining.slice(idx + special.text.length);
      }
    }
    frags = next;
  }
  return frags;
}

function pieceBytes(token: string, type: number, special: boolean): Uint8Array {
  if (type === TokenType.Control || type === TokenType.Unknown) {
    if (!special) return new Uint8Array(0);
    return new TextEncoder().encode(token);
  }
  if (type === TokenType.UserDefined) {
    return new TextEncoder().encode(token);
  }
  if (type === TokenType.Normal || type === TokenType.Byte) {
    return gpt2EncodedToBytes(token);
  }
  return new Uint8Array(0);
}

export function loadTokenizer(file: GgufFile): Tokenizer {
  const model = metadataString(file.metadata, "tokenizer.ggml.model") ?? "";
  if (model !== "gpt2") {
    throw new Error(`unsupported tokenizer.ggml.model ${JSON.stringify(model)} (want "gpt2")`);
  }
  const pre = metadataString(file.metadata, "tokenizer.ggml.pre") ?? "";
  if (pre !== "qwen2") {
    throw new Error(`unsupported tokenizer.ggml.pre ${JSON.stringify(pre)} (want "qwen2")`);
  }

  const tokens = requireStringArray(file, "tokenizer.ggml.tokens");
  const merges = requireStringArray(file, "tokenizer.ggml.merges");

  const rawTypes = metadataArray(file.metadata, "tokenizer.ggml.token_type");
  const tokenTypes: number[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const t = rawTypes?.[i];
    tokenTypes.push(typeof t === "number" ? t : TokenType.Normal);
  }

  const tokenToId = new Map<string, number>();
  for (let i = 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok !== undefined) tokenToId.set(tok, i);
  }

  const ranks = new Map<string, number>();
  for (let i = 0; i < merges.length; i++) {
    const merge = merges[i];
    if (merge === undefined) continue;
    const sep = merge.length > 0 ? merge.indexOf(" ", 1) : -1;
    const left = sep < 0 ? merge : merge.slice(0, sep);
    const right = sep < 0 ? "" : merge.slice(sep + 1);
    ranks.set(`${left}\0${right}`, i);
  }

  const specials: { id: number; text: string; type: number }[] = [];
  for (let i = 0; i < tokens.length; i++) {
    const type = tokenTypes[i] ?? TokenType.Normal;
    const text = tokens[i];
    if (text === undefined) continue;
    if (type === TokenType.Control || type === TokenType.UserDefined || type === TokenType.Unknown) {
      specials.push({ id: i, text, type });
    }
  }
  specials.sort((a, b) => b.text.length - a.text.length || a.id - b.id);

  const addBos = file.metadata.get("tokenizer.ggml.add_bos_token") === true;
  const addEos = file.metadata.get("tokenizer.ggml.add_eos_token") === true;
  const bosTokenId = metadataNumber(file.metadata, "tokenizer.ggml.bos_token_id");
  const eosTokenId = metadataNumber(file.metadata, "tokenizer.ggml.eos_token_id");
  const eotTokenId =
    metadataNumber(file.metadata, "tokenizer.ggml.eot_token_id") ??
    tokenToId.get("<|im_end|>") ??
    tokenToId.get("<|eot_id|>") ??
    eosTokenId;

  const tokenBytes = (id: number, opts: DecodeOptions = {}): Uint8Array => {
    const special = opts.special !== false;
    const token = tokens[id];
    const type = tokenTypes[id];
    if (token === undefined || type === undefined) {
      throw new Error(`token id ${id} is out of range (vocab ${tokens.length})`);
    }
    return pieceBytes(token, type, special);
  };

  const encode = (text: string, opts: EncodeOptions = {}): number[] => {
    const addSpecial = opts.addSpecial !== false;
    const parseSpecial = opts.parseSpecial !== false;
    const out: number[] = [];

    if (addSpecial && addBos) {
      if (bosTokenId === undefined) throw new Error("add_bos is set but bos_token_id is missing");
      out.push(bosTokenId);
    }

    if (text.length > 0) {
      for (const frag of partitionSpecials(text, specials, parseSpecial)) {
        if (frag.kind === "token") {
          out.push(frag.id);
          continue;
        }
        for (const word of splitQwen2(frag.text)) {
          out.push(...bpeMerge(gpt2ByteEncode(word), ranks, tokenToId));
        }
      }
    }

    if (addSpecial && addEos) {
      if (eosTokenId === undefined) throw new Error("add_eos is set but eos_token_id is missing");
      out.push(eosTokenId);
    }
    return out;
  };

  const decode = (ids: readonly number[], opts: DecodeOptions = {}): string => {
    const chunks: Uint8Array[] = [];
    let n = 0;
    for (const id of ids) {
      const bytes = tokenBytes(id, opts);
      chunks.push(bytes);
      n += bytes.length;
    }
    const buf = new Uint8Array(n);
    let off = 0;
    for (const c of chunks) {
      buf.set(c, off);
      off += c.length;
    }
    return new TextDecoder("utf-8").decode(buf);
  };

  return {
    model,
    pre,
    tokens,
    tokenTypes,
    bosTokenId,
    eosTokenId,
    eotTokenId,
    addBos,
    addEos,
    encode,
    decode,
    tokenBytes,
  };
}
