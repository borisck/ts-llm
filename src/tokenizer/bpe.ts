/**
 * GPT-2 byte-level BPE with llama.cpp special-token partition and the `qwen2`
 * pre-split. `add_bos` follows the spec (false for Qwen3).
 *
 * GGUF loading lives in `load.ts` so the viz bundle can encode without the reader.
 */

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

/** One vocab entry. `id` is the GGUF / llama.cpp token id (sparse-friendly). */
export type VocabPiece = {
  id: number;
  text: string;
  type: number;
};

/** One BPE merge. `rank` is the original merges-array index (lower wins). */
export type VocabMerge = {
  rank: number;
  left: string;
  right: string;
};

export type TokenizerSpec = {
  model: string;
  pre: string;
  pieces: VocabPiece[];
  merges: VocabMerge[];
  addBos: boolean;
  addEos: boolean;
  bosTokenId?: number;
  eosTokenId?: number;
  eotTokenId?: number;
};

export type SpecialToken = {
  id: number;
  text: string;
  type: number;
};

export type TextFragment = { kind: "text"; text: string };
export type TokenFragment = { kind: "token"; id: number };
export type Fragment = TextFragment | TokenFragment;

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

export type BpeMergePick = {
  left: number;
  right: number;
  rank: number;
  merged: string;
};

export type BpeMergeFrame = {
  symbols: string[];
  pick?: BpeMergePick;
};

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

function liveSymbols(symbols: readonly Symbol[]): string[] {
  const out: string[] = [];
  for (const sym of symbols) {
    if (sym.piece.length > 0) out.push(sym.piece);
  }
  return out;
}

function liveIndex(symbols: readonly Symbol[], abs: number): number {
  let n = 0;
  for (let i = 0; i < abs; i++) {
    if ((symbols[i]?.piece.length ?? 0) > 0) n++;
  }
  return n;
}

function idsFromSymbols(
  symbols: readonly Symbol[],
  tokenToId: Map<string, number>,
): number[] {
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

function mergeOnce(
  encoded: string,
  ranks: Map<string, number>,
  tokenToId: Map<string, number>,
  frames: BpeMergeFrame[] | undefined,
): number[] {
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

    if (frames) {
      frames.push({
        symbols: liveSymbols(symbols),
        pick: {
          left: liveIndex(symbols, bigram.left),
          right: liveIndex(symbols, bigram.right),
          rank: bigram.rank,
          merged: leftSym.piece + rightSym.piece,
        },
      });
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

  if (frames) frames.push({ symbols: liveSymbols(symbols) });

  return idsFromSymbols(symbols, tokenToId);
}

function bpeMerge(encoded: string, ranks: Map<string, number>, tokenToId: Map<string, number>): number[] {
  return mergeOnce(encoded, ranks, tokenToId, undefined);
}

/**
 * Same BPE as encode, plus one frame per applied merge (and the initial split).
 * `pick.left` is the index in `symbols` of the just-merged piece.
 */
export function bpeMergeFrames(
  encoded: string,
  ranks: Map<string, number>,
  tokenToId: Map<string, number>,
): { ids: number[]; frames: BpeMergeFrame[] } {
  const frames: BpeMergeFrame[] = [];
  const ids = mergeOnce(encoded, ranks, tokenToId, frames);
  return { ids, frames };
}

export function parseMerge(merge: string): { left: string; right: string } {
  const sep = merge.length > 0 ? merge.indexOf(" ", 1) : -1;
  const left = sep < 0 ? merge : merge.slice(0, sep);
  const right = sep < 0 ? "" : merge.slice(sep + 1);
  return { left, right };
}

export function ranksFromMerges(merges: readonly VocabMerge[]): Map<string, number> {
  const ranks = new Map<string, number>();
  for (const m of merges) {
    ranks.set(`${m.left}\0${m.right}`, m.rank);
  }
  return ranks;
}

export function partitionSpecials(
  text: string,
  specials: readonly SpecialToken[],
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

function requireModelPre(model: string, pre: string): void {
  if (model !== "gpt2") {
    throw new Error(`unsupported tokenizer.ggml.model ${JSON.stringify(model)} (want "gpt2")`);
  }
  if (pre !== "qwen2") {
    throw new Error(`unsupported tokenizer.ggml.pre ${JSON.stringify(pre)} (want "qwen2")`);
  }
}

/** Build a tokenizer from a dense or sparse vocab spec. No GGUF. */
export function createTokenizer(spec: TokenizerSpec): Tokenizer {
  requireModelPre(spec.model, spec.pre);

  let maxId = -1;
  const tokenToId = new Map<string, number>();
  for (const p of spec.pieces) {
    if (!Number.isInteger(p.id) || p.id < 0) {
      throw new Error(`token id ${p.id} must be a non-negative integer`);
    }
    if (p.id > maxId) maxId = p.id;
    tokenToId.set(p.text, p.id);
  }

  const tokens: string[] = new Array(maxId + 1);
  const tokenTypes: number[] = new Array(maxId + 1);
  for (const p of spec.pieces) {
    tokens[p.id] = p.text;
    tokenTypes[p.id] = p.type;
  }

  const ranks = ranksFromMerges(spec.merges);

  const specials: SpecialToken[] = [];
  for (const p of spec.pieces) {
    if (p.type === TokenType.Control || p.type === TokenType.UserDefined || p.type === TokenType.Unknown) {
      specials.push({ id: p.id, text: p.text, type: p.type });
    }
  }
  specials.sort((a, b) => b.text.length - a.text.length || a.id - b.id);

  const addBos = spec.addBos;
  const addEos = spec.addEos;
  const bosTokenId = spec.bosTokenId;
  const eosTokenId = spec.eosTokenId;
  const eotTokenId =
    spec.eotTokenId ?? tokenToId.get("<|im_end|>") ?? tokenToId.get("<|eot_id|>") ?? eosTokenId;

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
    model: spec.model,
    pre: spec.pre,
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

/** Specials used by encode, longest-first (same order as createTokenizer). */
export function specialsFromSpec(spec: TokenizerSpec): SpecialToken[] {
  const specials: SpecialToken[] = [];
  for (const p of spec.pieces) {
    if (p.type === TokenType.Control || p.type === TokenType.UserDefined || p.type === TokenType.Unknown) {
      specials.push({ id: p.id, text: p.text, type: p.type });
    }
  }
  specials.sort((a, b) => b.text.length - a.text.length || a.id - b.id);
  return specials;
}

export function tokenToIdFromSpec(spec: TokenizerSpec): Map<string, number> {
  const tokenToId = new Map<string, number>();
  for (const p of spec.pieces) tokenToId.set(p.text, p.id);
  return tokenToId;
}
