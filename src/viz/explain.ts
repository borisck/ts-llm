/**
 * Beginner copy for the numbers pane. Names match scratch buffers in
 * `src/model/qwen3.ts`. Not used by `forward()`.
 */

import { gemvWeightName, gemvXName, gemvYLabel } from "./cell-tip.ts";
import { SOFTMAX_FRAME_NAMES } from "./step-into.ts";

export type IntoState =
  | { kind: "gemv"; row: number }
  | { kind: "softmax"; frame: number }
  | { kind: "merge"; frame: number }
  | { kind: "dart"; frame: number }
  | { kind: "roundf"; j: number };

export type StepExplainInput = {
  scene: string;
  op: string;
  into?: IntoState | null;
  token?: number;
  pos?: number;
  gemvRows?: number;
  headDim?: number;
};

export type StepExplain = {
  headline: string;
  paragraphs: string[];
  into: string | null;
  intoActive: boolean;
};

type OpCopy = {
  headline: string;
  paragraphs: string[];
  into?: string;
};

const DECODE: Record<string, OpCopy> = {
  embed: {
    headline: "Look up this token’s starting vector",
    paragraphs: [
      "The model does not read the letters “t7”. It copies one row out of the embedding table (`token_embd`) into `scratch.x`. That 32-number vector is the residual — the running story of this position. Every later op will read it, add a little, and write it back.",
      "The heatmap is those 32 hidden dims. Red is positive, blue is negative, white is near zero. There is no matrix multiply yet: this is a table lookup (`copyWeightRow`), so Step into has nothing finer to show. Prefill (pos 0) stops before the classifier; this demo camera is pos 1 so you can see QK-Norm and RoPE.",
    ],
  },
  rms_attn: {
    headline: "Rescale the residual so attention sees direction, not size",
    paragraphs: [
      "If `scratch.x` is huge, every dot product later would be huge too. RMSNorm divides by the root-mean-square of the 32 numbers and multiplies a learned scale, writing `scratch.xn`. Attention then sees a unit-sized vector.",
      "The last dimension is hidden (32), not `head_dim` (8). Mixing those two lengths is a Qwen3 identity bug. Top strip is `scratch.x` before; bottom is `scratch.xn` after, on the same colour scale.",
    ],
  },
  gemv_q: {
    headline: "Turn the residual into queries (one weighted sum per output dim)",
    paragraphs: [
      "`scratch.q = Wq · scratch.xn`. Each of the 16 output numbers is a dot product of the 32-wide residual with one row of `Wq`. Those 16 numbers are 2 query heads × 8 dims (`n_head · head_dim`), not “hidden / n_heads” — that other 16 is a different, wrong length (the fake-`head_dim` trap).",
      "The heatmap is `scratch.q` shaped `[2, 8]`: rows are heads, columns are dims inside a head. Hover a cell for head and dim. Step into walks one output row at a time so you can see `y[r] = Σ_c A[r,c] x[c]` fill in.",
    ],
    into: "Step into: one query dim per keypress. The gold row of Wq is dotted with scratch.xn; the running sum is that dim of scratch.q.",
  },
  gemv_k: {
    headline: "The same residual, fewer keys — GQA shares KV",
    paragraphs: [
      "`scratch.k = Wk · scratch.xn`, but there is only 1 KV head, so 8 numbers, not 16. Grouped-query attention means both query heads will later read this same key. That is why K is `[1, 8]` while Q was `[2, 8]`.",
      "Step into is the same GEMV as Q: one output dim = one row of Wk dotted with `scratch.xn`.",
    ],
    into: "Step into: one key dim per keypress. Both query heads will share this KV head 0.",
  },
  gemv_v: {
    headline: "Values for that one KV head",
    paragraphs: [
      "`scratch.v = Wv · scratch.xn`. After softmax, attention mixes these values with the probabilities. Still 1 KV head × 8 dims. V is what you actually blend; Q and K only decide the blend weights.",
      "Step into is again one output row of the GEMV.",
    ],
    into: "Step into: one value dim per keypress. Softmax (next) will weight these.",
  },
  qk_norm: {
    headline: "Per-head RMSNorm on Q and K, before RoPE — a Qwen3 special",
    paragraphs: [
      "Each head is RMSNorm’d on its own 8 dims, with a weight whose length is `head_dim`, not hidden. This happens before RoPE. Skip it (Scene X) and the golden logits move: the “smear” is real.",
      "Top heatmap is `scratch.q` `[2, 8]` after the per-head RMS; bottom is `scratch.k` `[1, 8]`. Same op on both, different head counts.",
    ],
  },
  rope: {
    headline: "Rotate Q and K so position is baked into the angles",
    paragraphs: [
      "RoPE does not add a position embedding. It rotates each pair of dims by an angle that depends on `pos`. This engine uses NeoX pairing: dim `i` with dim `i + d/2` (here 0 with 4, 1 with 5, …), not adjacent `(2i, 2i+1)`.",
      "At `pos = 0` the angle is 0, so RoPE is a no-op for both pairings. That is why the demo camera is the second token (pos 1) and why the golden fixture is step 2. Dots are those pairs in the Q plane; grey overlay (traps) is the other pairing.",
    ],
  },
  kv_write: {
    headline: "Remember this position’s K and V for later tokens",
    paragraphs: [
      "Decode is causal: token 7 may look at token 3, but not the other way around. We write `scratch.k` / `scratch.v` into a packed cache at this `pos`. Later GQA reads every filled slot.",
      "The strip is `n_ctx = 8` slots. Gold = writing now, grey = already filled, dark = empty. Offset is `((layer · nKv + h) · nCtx + pos) · head_dim` — a flat buffer, not a pretty 4-D tensor.",
    ],
  },
  gqa: {
    headline: "Score every past position, turn scores into a blend of V",
    paragraphs: [
      "For each query head: `score = (q · k) / √8` against every cached position (here pos 0 and 1), then softmax those scores into probabilities, then `attn = Σ p · v`. Two query heads share KV head 0 (`floor(h / 2)` on this net).",
      "Top heatmap is raw scores `[2, seq]`; middle is probabilities (each query-head row sums to 1); bottom is `scratch.attn` `[2, 8]` — the mixed values. Future positions are masked (causal 0..pos).",
    ],
    into: "Step into: four softmax frames on the scores — raw, subtract max, exp, divide by sum. Last frame must match the GQA probs heatmap at L∞ = 0.",
  },
  residual_attn: {
    headline: "Add attention back onto the residual — most of x survives",
    paragraphs: [
      "`scratch.dx = attn @ Wo` brings the 16-wide attention back to 32 hidden dims, then `scratch.x ← scratch.x + dx`. That add is the skip connection: the original embedding is still in there; attention only nudges it.",
      "All three strips share one colour scale so `dx` looks small on purpose. If each heatmap auto-scaled, the skip would look like a new random vector.",
    ],
  },
  rms_ffn: {
    headline: "Rescale again, now before the feed-forward",
    paragraphs: [
      "Same RMSNorm as before attention, new weights (`ffn_norm`). Writes `scratch.xn` from the residual that already includes attention. Top is `scratch.x`; bottom is `scratch.xn`.",
    ],
  },
  swiglu: {
    headline: "The MLP: gated SiLU, then another residual add",
    paragraphs: [
      "Two projections of `scratch.xn`: gate and up (64-wide on this net). SiLU squashes the gate, the two are multiplied, `Wdown` maps back to 32, and that `dx` is added to `scratch.x`. Formula: `x ← x + Wdown(SiLU(Wgate n) ⊙ Wup n)`.",
      "The three strips are x before the add, `scratch.dx` (the MLP delta), and x after — same shared scale as the attention skip. Most of the residual still survives.",
    ],
  },
  rms_out: {
    headline: "Final RMSNorm before vocabulary scores",
    paragraphs: [
      "One last rescale of `scratch.x` into `scratch.xn`, with `output_norm`. The tied lm_head will dot this vector with every token embedding. Top is the residual; bottom is what the classifier sees.",
    ],
  },
  lm_head: {
    headline: "Score every vocab id — tied, so this is the embedding table backwards",
    paragraphs: [
      "`scratch.logits[i] = scratch.xn · token_embd[i]`. There is no extra output matrix: `output` is the same memory as `token_embd` (tied head). Each bar is one toy-vocab id `t0…t15`. The tallest bar is the greedy next token (green).",
      "Hover a bar for the logit and whether it is the argmax. Step into is a GEMV again: one vocab row per keypress, dotted with `scratch.xn` after `rms_out`.",
    ],
    into: "Step into: one vocab logit per keypress. Row 7 is t7’s score, and so on.",
  },
  sample: {
    headline: "Pick a token from the logits",
    paragraphs: [
      "On this decode scene the sampler is greedy: `argmax(scratch.logits)`, and a tie keeps the smallest index. Temperature and top-k live on the Sample tab, which re-runs the same 16 logits through `sample()`.",
      "The bars are the same vector as `lm_head`. Green is the winner — on `[3, 7]` that is t7, matching GOLDEN_LOGITS.",
    ],
  },
};

const TOKENIZE: Record<string, OpCopy> = {
  chatml: {
    headline: "Wrap the string in Qwen3 ChatML before anyone tokenizes",
    paragraphs: [
      "`applyChatTemplate` adds `<|im_start|>` / `<|im_end|>` (and an empty think block unless you turn thinking off). The tokenizer never sees the raw box text in chat mode — it sees this wrapped string. Uncheck ChatML to walk a plain string instead.",
    ],
  },
  codepoints: {
    headline: "UTF-8 as Unicode code points, not yet tokens",
    paragraphs: [
      "First we list the characters. A token is not a character: later steps may glue several together or split a digit off a letter. This frame is “what the user typed,” in order.",
    ],
  },
  specials: {
    headline: "Control tokens stay whole — they never go through BPE",
    paragraphs: [
      "`<|im_start|>` is one id, not a pile of byte merges. `partitionSpecials` splits the string into ordinary text vs CONTROL / USER_DEFINED pieces. Only the ordinary pieces enter the merge loop.",
    ],
  },
  split: {
    headline: "Qwen2 regex: why “t3” is t + 3",
    paragraphs: [
      "`splitQwen2` is the pre-tokenizer. Letters and digits are different classes, so `t3` becomes `t` and `3` before BPE. That is a real llama.cpp / Qwen3 behaviour, not a toy quirk — and why the tiny-net generate tests skip `encode` for the string \"t3\".",
    ],
  },
  bytes: {
    headline: "Every byte becomes a BPE character (space included)",
    paragraphs: [
      "GPT-2 `bytes_to_unicode` maps each of the 256 bytes to a visible character so BPE can merge on a clean alphabet. Space becomes `Ġ` (U+0120). This is not “adding a G”; it is how the vocab spells a leading space.",
    ],
  },
  merge: {
    headline: "BPE: repeatedly glue the cheapest pair",
    paragraphs: [
      "Start from bytes. Look up the adjacent pair with the best (lowest) merge rank, replace it with one symbol, repeat. Rank comes from the vocab file, not from meaning. When no pair is in the table, you have tokens.",
    ],
    into: "Step into: one merge frame at a time — which pair, its rank, and the symbol list after the glue.",
  },
  ids: {
    headline: "Map the final symbols to integer ids",
    paragraphs: [
      "Each leftover symbol is a vocab piece. Qwen3 `add_bos` is false, so we do not prepend a BOS id. The id list is what `forward()` will embed, one position at a time.",
    ],
  },
  decode: {
    headline: "Ids back to UTF-8 — a piece may be empty until a character completes",
    paragraphs: [
      "`tokenBytes` plus `Utf8TokenDecoder`: one token is not always a whole character. If a code point is split across tokens, the decoder holds bytes and yields an empty `piece` until it can finish. That is real `generate()` behaviour.",
    ],
  },
};

const SAMPLE: Record<string, OpCopy> = {
  logits: {
    headline: "The 16 scores from the tiny lm_head",
    paragraphs: [
      "Same `scratch.logits` the decode scene just produced. Sampling never mutates this vector; later frames copy and scale it. Greedy (temp 0) will pick the max — on `[3, 7]` that is t7.",
    ],
  },
  topk: {
    headline: "Keep only the k largest logits; grey bars are dropped",
    paragraphs: [
      "Top-k zeros out everyone except the k highest scores. Top-k = 1 is greedy even at temp > 0. Top-k = 0 means “use the full vocab.” Grey bars cannot be sampled.",
    ],
  },
  scale: {
    headline: "Divide by temperature — hotter flattens the peaks",
    paragraphs: [
      "`scaled = logits / temp`. Temp 0 is a special case: we never divide, we never call the RNG, we `argmax`. Temp 1 leaves the logits as-is; large temp makes every remaining id closer to equally likely.",
    ],
  },
  softmax: {
    headline: "Turn kept scores into probabilities that sum to 1",
    paragraphs: [
      "Softmax on the kept set only. Dropped top-k ids stay at probability 0. These bars are the masses the dart will land on.",
    ],
  },
  dart: {
    headline: "Draw u in [0, 1) and walk the CDF until it lands",
    paragraphs: [
      "`u = mulberry32(seed)()` — a deterministic float. Accumulate probabilities from the left until the running sum is ≥ u. That id is the sample. Inverse-CDF, not “pick the max.” Seed 0’s first draw is 0.2664292087.",
    ],
    into: "Step into: one CDF slot at a time until the dart lands. Gold line is u.",
  },
  pick: {
    headline: "The sampled id vs what greedy would have chosen",
    paragraphs: [
      "Temp 0 (or top-k 1) matches greedy. Otherwise the dart can pick a lower bar. The decode checksum still uses greedy GOLDEN_LOGITS; this scene is teaching `sample()`, not changing identity.",
    ],
  },
};

const Q8: Record<string, OpCopy> = {
  packed: {
    headline: "One Q8_0 block is 34 bytes: a float16 scale plus 32 int8s",
    paragraphs: [
      "GGUF does not store a float per weight. A `block_q8_0` is 2 bytes of scale `d` (IEEE half) and 32 signed bytes `qs`. Identity for this engine is tokens, not bit-identical logits after quant.",
    ],
  },
  dequant: {
    headline: "y[j] = qs[j] × d  — the ggml formula",
    paragraphs: [
      "Each int8 is multiplied by the block scale. The fixture uses `d = 1` and `qs[i] = i − 16`, so dequant is exactly those integers as floats. L∞ vs that vector must be 0.",
    ],
  },
  floats: {
    headline: "A synthetic 32-wide row we will quantize",
    paragraphs: [
      "Now the other direction: start from floats (a sine row), run the real `quantize_row_q8_0` kernels, and watch scale and int8s appear.",
    ],
  },
  amax: {
    headline: "The scale is abs-max / 127",
    paragraphs: [
      "int8 goes to ±127. `d = amax / 127` so the biggest float in the block uses the full integer range. Everything else rounds into that scale.",
    ],
  },
  scale: {
    headline: "Store d as float16, then read it back",
    paragraphs: [
      "The scale is rounded to a half-float (round-to-nearest-even) and packed as 16 bits. Dequant uses `f16ToF32` of those bits, not the original f32 `d`. Tiny error starts here.",
    ],
  },
  roundf: {
    headline: "qs[j] = roundf(x[j] / d) — halfway away from zero",
    paragraphs: [
      "C `roundf`, not JavaScript `Math.round` (which is half-to-even). Halfway cases go away from zero. Step into highlights one of the 32 int8s at a time.",
    ],
    into: "Step into: one qs[j]. The caption shows x[j] / d → qs[j].",
  },
  reconstruct: {
    headline: "Dequant the bytes we just packed",
    paragraphs: [
      "Same kernel as `dequantRowQ8_0`: `y[j] = qs[j] * d`. This is what GEMV would see if weights were Q8_0.",
    ],
  },
  error: {
    headline: "x − y: Q8_0 is lossy on purpose",
    paragraphs: [
      "The residual heatmap is the rounding error. Greedy tokens can still match llama.cpp even when these floats do not bit-match f32 weights. That is why identity tests compare tokens (and GOLDEN_LOGITS on the f32 tiny net), not every dequant cell.",
    ],
  },
};

const SCENE_COPY: Record<string, Record<string, OpCopy>> = {
  decode: DECODE,
  traps: DECODE,
  tokenize: TOKENIZE,
  sample: SAMPLE,
  q8: Q8,
};

const SOFTMAX_INTO: Record<(typeof SOFTMAX_FRAME_NAMES)[number], string> = {
  raw: "Frame 1/4 — raw scores (q·k)/√d. Larger means this query head likes that past position more. Causal: only 0..pos exist.",
  shift: "Frame 2/4 — subtract the per-head max. Softmax(x) = softmax(x − max): this stops exp from overflowing and does not change the probabilities.",
  exp: "Frame 3/4 — exp(shifted). Scores become positive weights. A score far below the max is nearly 0 after exp.",
  probs: "Frame 4/4 — divide each row by its sum. These are the GQA probabilities; they must match the probs heatmap at L∞ = 0.",
};

function gemvIntoParagraph(op: string, row: number, rows: number, headDim: number): string {
  const last = Math.max(0, rows - 1);
  const w = gemvWeightName(op);
  const x = gemvXName(op);
  const y = gemvYLabel(op, row, headDim);
  if (op === "lm_head") {
    return `GEMV row ${row} / ${last}: this row of ${w} is dotted with ${x}. The sum is ${y} — the score for vocab id t${row}. Later rows are still empty until you step again. Tied: this row is token_embd[t${row}], not a second matrix.`;
  }
  return `GEMV row ${row} / ${last}: gold highlights row ${row} of ${w}. Each column c is A[${row}, c] × x[c]; hover a weight for that product. The running sum is ${y}. ${x} is the vector on the middle strip.`;
}

export function stepExplain(input: StepExplainInput): StepExplain {
  const scene = input.scene === "traps" ? "traps" : input.scene;
  const table = SCENE_COPY[scene] ?? DECODE;
  const copy = table[input.op] ?? {
    headline: input.op,
    paragraphs: ["This frame is one op on the tiny-net graph. Hover a cell for the buffer name, index, and value."],
  };
  const paragraphs = [...copy.paragraphs];
  const into = input.into ?? null;
  let intoText = copy.into ?? null;
  let intoActive = false;

  if (into?.kind === "gemv") {
    const headDim = input.headDim && input.headDim > 0 ? input.headDim : 8;
    const rows = input.gemvRows && input.gemvRows > 0 ? input.gemvRows : into.row + 1;
    intoText = gemvIntoParagraph(input.op, into.row, rows, headDim);
    intoActive = true;
  } else if (into?.kind === "softmax") {
    const name = SOFTMAX_FRAME_NAMES[into.frame] ?? "raw";
    intoText = SOFTMAX_INTO[name];
    intoActive = true;
  } else if (into?.kind === "merge") {
    intoText = `Merge frame ${into.frame + 1}: one BPE pair is glued. Rank is from the vocab table; lower rank wins.`;
    intoActive = true;
  } else if (into?.kind === "dart") {
    intoText = `Dart frame ${into.frame + 1}: add this id’s probability onto the CDF. When the running sum reaches u, we land.`;
    intoActive = true;
  } else if (into?.kind === "roundf") {
    intoText = `qs[${into.j}]: roundf(x[${into.j}] / d) with halfway-away-from-zero. The highlighted bar is this int8.`;
    intoActive = true;
  }

  if (scene === "traps" && !intoActive) {
    paragraphs.push(
      "Traps tab: the picture is the mutated graph. Toggle skip QK-Norm or interleaved RoPE to move GOLDEN_LOGITS; fake head_dim only lies about the shape (hatched cells are out of range).",
    );
  }

  return { headline: copy.headline, paragraphs, into: intoText, intoActive };
}

export function explainOps(scene: string): string[] {
  return Object.keys(SCENE_COPY[scene] ?? {});
}
