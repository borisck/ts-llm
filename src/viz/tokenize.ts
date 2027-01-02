/**
 * Scene T: walk a string through qwen2 split, GPT-2 bytes, BPE, and decode.
 * Uses the trimmed fixture vocab — no GGUF.
 */

import { applyChatTemplate, type ChatTemplateOptions } from "../chat.ts";
import { Utf8TokenDecoder } from "../generate.ts";
import {
  bpeMergeFrames,
  createTokenizer,
  partitionSpecials,
  ranksFromMerges,
  specialsFromSpec,
  tokenToIdFromSpec,
  type BpeMergeFrame,
  type TokenizerSpec,
} from "../tokenizer/bpe.ts";
import { codepoints, gpt2ByteEncode, GPT2_BYTE_TO_CP, QWEN2_SPLIT_PATTERN, splitQwen2 } from "../tokenizer/pre.ts";
import { TOKENIZE_FIXTURES, TOKENIZER_VOCAB } from "./tokenizer-vocab.ts";

export { QWEN2_SPLIT_PATTERN, TOKENIZE_FIXTURES };

export type ChatmlWrap = {
  enabled: boolean;
  enableThinking: boolean;
};

export type TokenizeOp = "chatml" | "codepoints" | "specials" | "split" | "bytes" | "merge" | "ids" | "decode";

export type ByteMap = {
  byte: number;
  cp: number;
  ch: string;
};

export type TokenizeEvent = {
  t: number;
  scope: "tokenize";
  op: TokenizeOp;
  pos: number;
  token: number;
  note?: string;
  tensors: Record<string, never>;
  chatml?: { raw: string; wrapped: string; enableThinking: boolean };
  codepoints?: { ch: string; cp: number }[];
  fragments?: { kind: "text" | "token"; text: string; id?: number }[];
  spans?: { text: string; digitSplit?: boolean }[];
  bytes?: { piece: string; encoded: string; mapped: ByteMap[] }[];
  merge?: { piece: string; frames: BpeMergeFrame[] };
  ids?: { id: number; text: string }[];
  decode?: { id: number; bytes: number[]; piece: string }[];
};

export type TokenizeTrace = {
  text: string;
  ids: number[];
  addBos: boolean;
  expectedIds?: number[];
  match: boolean;
  events: TokenizeEvent[];
};

export type RunTokenizeOptions = {
  spec?: TokenizerSpec;
  chatml?: ChatmlWrap;
};

function fixtureIds(text: string): number[] | undefined {
  for (const c of TOKENIZE_FIXTURES) {
    if (c.text === text) return c.ids;
  }
  return undefined;
}

function mappedBytesFromPiece(piece: string): { encoded: string; mapped: ByteMap[] } {
  const raw = new TextEncoder().encode(piece);
  const encoded = gpt2ByteEncode(piece);
  const mapped: ByteMap[] = [];
  for (const b of raw) {
    const cp = GPT2_BYTE_TO_CP[b] ?? 0;
    mapped.push({ byte: b, cp, ch: String.fromCodePoint(cp) });
  }
  return { encoded, mapped };
}

function isDigitSplit(spans: readonly string[]): boolean {
  // "t3" → ["t", "3"]: letter run, then a single number.
  return spans.length === 2 && /^[^\p{N}]+$/u.test(spans[0] ?? "") && /^\p{N}$/u.test(spans[1] ?? "");
}

export function runTokenizeTrace(text: string, opts: RunTokenizeOptions = {}): TokenizeTrace {
  const spec = opts.spec ?? TOKENIZER_VOCAB;
  const tok = createTokenizer(spec);
  const ranks = ranksFromMerges(spec.merges);
  const tokenToId = tokenToIdFromSpec(spec);
  const specials = specialsFromSpec(spec);

  let source = text;
  const events: TokenizeEvent[] = [];
  const push = (e: Omit<TokenizeEvent, "t" | "scope" | "pos" | "token" | "tensors">): void => {
    events.push({
      t: events.length,
      scope: "tokenize",
      pos: 0,
      token: 0,
      tensors: {},
      ...e,
    });
  };

  if (opts.chatml?.enabled === true) {
    const chatOpts: ChatTemplateOptions = { enableThinking: opts.chatml.enableThinking };
    source = applyChatTemplate([{ role: "user", content: text }], chatOpts);
    push({
      op: "chatml",
      note: `applyChatTemplate  add_generation_prompt  thinking ${opts.chatml.enableThinking ? "on" : "off"}`,
      chatml: { raw: text, wrapped: source, enableThinking: opts.chatml.enableThinking },
    });
  }

  const cps = codepoints(source);
  push({
    op: "codepoints",
    note: `${cps.length} code point${cps.length === 1 ? "" : "s"}`,
    codepoints: [...source].map((ch) => ({ ch, cp: ch.codePointAt(0) ?? 0 })),
  });

  const fragments = partitionSpecials(source, specials, true);
  push({
    op: "specials",
    note:
      fragments.some((f) => f.kind === "token")
        ? "CONTROL / USER_DEFINED stay whole"
        : "no specials in this string",
    fragments: fragments.map((f) =>
      f.kind === "token"
        ? { kind: "token" as const, text: spec.pieces.find((p) => p.id === f.id)?.text ?? "", id: f.id }
        : { kind: "text" as const, text: f.text },
    ),
  });

  const allSpans: string[] = [];
  for (const frag of fragments) {
    if (frag.kind === "text") allSpans.push(...splitQwen2(frag.text));
  }
  push({
    op: "split",
    note: `qwen2  ${QWEN2_SPLIT_PATTERN}`,
    spans: allSpans.map((s) => ({ text: s, digitSplit: isDigitSplit(allSpans) })),
  });

  const byteRows = allSpans.map((piece) => {
    const { encoded, mapped } = mappedBytesFromPiece(piece);
    return { piece, encoded, mapped };
  });
  push({
    op: "bytes",
    note: "GPT-2 bytes_to_unicode  space → Ġ (U+0120)",
    bytes: byteRows,
  });

  for (const frag of fragments) {
    if (frag.kind === "token") continue;
    for (const word of splitQwen2(frag.text)) {
      const encoded = gpt2ByteEncode(word);
      const { frames } = bpeMergeFrames(encoded, ranks, tokenToId);
      push({
        op: "merge",
        note: `BPE  ${JSON.stringify(word)}  ${frames.length} frame${frames.length === 1 ? "" : "s"}`,
        merge: { piece: word, frames },
      });
    }
  }

  const ids = tok.encode(source);
  push({
    op: "ids",
    note: `add_bos = ${tok.addBos}  (Qwen3 does not prepend BOS)`,
    ids: ids.map((id) => ({ id, text: tok.tokens[id] ?? "" })),
  });

  const decoder = new Utf8TokenDecoder();
  const decodeRows = ids.map((id) => {
    const raw = tok.tokenBytes(id);
    const piece = decoder.push(raw);
    return { id, bytes: [...raw], piece };
  });
  const tail = decoder.flush();
  if (tail.length > 0 && decodeRows.length > 0) {
    const last = decodeRows[decodeRows.length - 1];
    if (last !== undefined) last.piece += tail;
  }
  push({
    op: "decode",
    note: "tokenBytes → Utf8TokenDecoder  a piece may be empty until a code point completes",
    decode: decodeRows,
  });

  const expectedIds = opts.chatml?.enabled === true ? undefined : fixtureIds(text);
  const match =
    expectedIds !== undefined &&
    expectedIds.length === ids.length &&
    expectedIds.every((id, i) => id === ids[i]);

  return {
    text: source,
    ids,
    addBos: tok.addBos,
    expectedIds,
    match: expectedIds === undefined ? true : match,
    events,
  };
}
