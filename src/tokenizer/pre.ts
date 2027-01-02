/**
 * llama.cpp `qwen2` pre-tokenizer plus the GPT-2 byte maps used after the split.
 *
 * Split is a port of `unicode_split_qwen2` (`QWEN2_SPLIT_PATTERN`).
 *
 * Whitespace is llama.cpp `unicode_set_whitespace`, not JS `\s`.
 */

/** llama.cpp `unicode_regex_split` pattern for `qwen2`. Shown on Scene T. */
export const QWEN2_SPLIT_PATTERN =
  "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

const OUT_OF_RANGE = 0xffffffff;

const LETTER_RE = /^\p{L}$/u;
const NUMBER_RE = /^\p{N}$/u;

/** llama.cpp `unicode_set_whitespace`. */
const WHITESPACE = new Set<number>([
  0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x20, 0x85, 0xa0, 0x1680, 0x2000, 0x2001, 0x2002, 0x2003, 0x2004,
  0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000,
]);

export function codepoints(text: string): number[] {
  const out: number[] = [];
  for (const ch of text) {
    const cp = ch.codePointAt(0);
    if (cp !== undefined) out.push(cp);
  }
  return out;
}

function fromCp(cp: number): string {
  return String.fromCodePoint(cp);
}

function isLetter(cp: number): boolean {
  return LETTER_RE.test(fromCp(cp));
}

function isNumber(cp: number): boolean {
  return NUMBER_RE.test(fromCp(cp));
}

function isWhitespace(cp: number): boolean {
  return WHITESPACE.has(cp);
}

/** Case-fold for `(?i:'s|'t|...)`. U+017F (long s) folds to `s`, matching llama.cpp. */
export function foldContraction(cp: number): number {
  if (cp === 0x017f) return 0x73;
  const lower = fromCp(cp).toLowerCase();
  if ([...lower].length !== 1) return cp;
  return lower.codePointAt(0) ?? cp;
}

/**
 * GPT-2 `bytes_to_unicode`: printable latin-1 stays, the rest maps to U+0100+n.
 * Index is a byte 0..255; value is the code point used as a BPE symbol.
 */
export const GPT2_BYTE_TO_CP: number[] = (() => {
  const map: Array<number | undefined> = new Array(256);
  for (let ch = 0x21; ch <= 0x7e; ch++) map[ch] = ch;
  for (let ch = 0xa1; ch <= 0xac; ch++) map[ch] = ch;
  for (let ch = 0xae; ch <= 0xff; ch++) map[ch] = ch;
  let n = 0;
  const out: number[] = new Array(256);
  for (let ch = 0; ch < 256; ch++) {
    const existing = map[ch];
    if (existing === undefined) {
      out[ch] = 256 + n;
      n++;
    } else {
      out[ch] = existing;
    }
  }
  return out;
})();

const GPT2_CP_TO_BYTE = new Map<number, number>();
for (let b = 0; b < 256; b++) {
  const cp = GPT2_BYTE_TO_CP[b];
  if (cp !== undefined) GPT2_CP_TO_BYTE.set(cp, b);
}

const utf8 = new TextEncoder();
const utf8Dec = new TextDecoder("utf-8");

export function gpt2ByteEncode(word: string): string {
  const bytes = utf8.encode(word);
  let out = "";
  for (const b of bytes) {
    const cp = GPT2_BYTE_TO_CP[b];
    if (cp === undefined) {
      throw new Error(`GPT-2 byte map missing entry for ${b}`);
    }
    out += fromCp(cp);
  }
  return out;
}

/** Map GPT-2 symbols back to bytes. Incomplete UTF-8 is left for the caller to concatenate. */
export function gpt2EncodedToBytes(encoded: string): Uint8Array {
  const cps = codepoints(encoded);
  const out = new Uint8Array(cps.length);
  for (let i = 0; i < cps.length; i++) {
    const cp = cps[i];
    if (cp === undefined) continue;
    const b = GPT2_CP_TO_BYTE.get(cp);
    if (b === undefined) {
      throw new Error(`not a GPT-2 byte symbol: U+${cp.toString(16)}`);
    }
    out[i] = b;
  }
  return out;
}

export function gpt2ByteDecode(encoded: string): string {
  return utf8Dec.decode(gpt2EncodedToBytes(encoded));
}

type Flags = {
  letter: boolean;
  number: boolean;
  whitespace: boolean;
  /** In-range code point. llama.cpp `flags.as_uint() != 0` for any in-chunk position. */
  defined: boolean;
};

const EMPTY_FLAGS: Flags = { letter: false, number: false, whitespace: false, defined: false };

function flagsOf(cpts: readonly number[], pos: number, start: number, end: number): Flags {
  if (pos < start || pos >= end) return EMPTY_FLAGS;
  const cp = cpts[pos];
  if (cp === undefined) return EMPTY_FLAGS;
  return {
    letter: isLetter(cp),
    number: isNumber(cp),
    whitespace: isWhitespace(cp),
    defined: true,
  };
}

function getCpt(cpts: readonly number[], pos: number, start: number, end: number): number {
  if (pos < start || pos >= end) return OUT_OF_RANGE;
  return cpts[pos] ?? OUT_OF_RANGE;
}

/**
 * Split `text` into qwen2 pre-tokens (still raw UTF-8 / JS string pieces).
 * Byte encoding happens after this, per piece.
 */
export function splitQwen2(text: string): string[] {
  const cpts = codepoints(text);
  if (cpts.length === 0) return [];
  const lens = splitQwen2Offsets(cpts, 0, cpts.length);
  const parts: string[] = [];
  let i = 0;
  for (const n of lens) {
    let piece = "";
    for (let j = i; j < i + n; j++) {
      const cp = cpts[j];
      if (cp !== undefined) piece += fromCp(cp);
    }
    parts.push(piece);
    i += n;
  }
  return parts;
}

function splitQwen2Offsets(cpts: readonly number[], start: number, end: number): number[] {
  const offsets: number[] = [];
  let prev = start;

  const addToken = (at: number): number => {
    const len = at - prev;
    if (len > 0) offsets.push(len);
    prev = at;
    return len;
  };

  let pos = start;
  while (pos < end) {
    const cpt = getCpt(cpts, pos, start, end);
    const flags = flagsOf(cpts, pos, start, end);

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    if (cpt === 0x27 && pos + 1 < end) {
      const next = foldContraction(getCpt(cpts, pos + 1, start, end));
      if (next === 0x73 || next === 0x74 || next === 0x6d || next === 0x64) {
        pos += addToken(pos + 2);
        continue;
      }
      if (pos + 2 < end) {
        const next2 = foldContraction(getCpt(cpts, pos + 2, start, end));
        if (
          (next === 0x72 && next2 === 0x65) ||
          (next === 0x76 && next2 === 0x65) ||
          (next === 0x6c && next2 === 0x6c)
        ) {
          pos += addToken(pos + 3);
          continue;
        }
      }
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+
    if (!(cpt === 0x0d || cpt === 0x0a || flags.number)) {
      if (flags.letter || flagsOf(cpts, pos + 1, start, end).letter) {
        pos++;
        while (flagsOf(cpts, pos, start, end).letter) pos++;
        addToken(pos);
        continue;
      }
    }

    // \p{N}
    if (flags.number) {
      pos++;
      addToken(pos);
      continue;
    }

    // ?[^\s\p{L}\p{N}]+[\r\n]*
    let flags2 = cpt === 0x20 ? flagsOf(cpts, pos + 1, start, end) : flags;
    if (!(flags2.whitespace || flags2.letter || flags2.number) && flags.defined) {
      pos += cpt === 0x20 ? 1 : 0;
      while (!(flags2.whitespace || flags2.letter || flags2.number) && flags2.defined) {
        pos++;
        flags2 = flagsOf(cpts, pos, start, end);
      }
      let cpt2 = getCpt(cpts, pos, start, end);
      while (cpt2 === 0x0d || cpt2 === 0x0a) {
        pos++;
        cpt2 = getCpt(cpts, pos, start, end);
      }
      addToken(pos);
      continue;
    }

    let numWs = 0;
    let lastEndRn = 0;
    while (flagsOf(cpts, pos + numWs, start, end).whitespace) {
      const c2 = getCpt(cpts, pos + numWs, start, end);
      if (c2 === 0x0d || c2 === 0x0a) lastEndRn = pos + numWs + 1;
      numWs++;
    }

    // \s*[\r\n]+
    if (lastEndRn > 0) {
      pos = lastEndRn;
      addToken(pos);
      continue;
    }

    // \s+(?!\S) — llama.cpp: only when the run is followed by something in-chunk,
    // so a trailing run at EOF falls through to `\s+` instead of leaving one space.
    if (numWs > 1 && getCpt(cpts, pos + numWs, start, end) !== OUT_OF_RANGE) {
      pos += numWs - 1;
      addToken(pos);
      continue;
    }

    // \s+
    if (numWs > 0) {
      pos += numWs;
      addToken(pos);
      continue;
    }

    addToken(pos + 1);
    pos++;
  }

  return offsets;
}
