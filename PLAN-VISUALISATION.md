# ts-llm: educational visualisation

A browser walkthrough of **this** engine, not a generic transformer cartoon. One residual vector is the protagonist. Every scene maps onto a function that already exists in `src/`. The goal is that a reader can follow a token from UTF-8 bytes to a sampled id the same way PLAN.md §7 writes the decode step — and see the numbers move.

This is a plan, not a spec frozen in amber. It does not change greedy identity. It does not replace PLAN.md.

---

## 1. Goal

Open a static page, type a short prompt (or pick a canned one), press **Step**, and watch the same data `forward()` already computes: embedding row, RMSNorm, QKV, QK-Norm, NeoX RoPE, KV write, GQA scores, residual add, SwiGLU, tied lm_head, argmax.

Secondary goals:

- Teach the Qwen3-specific traps (head_dim ≠ hidden/n_heads, QK-Norm before RoPE, NeoX pairing, GQA 2:1, tied head, qwen2 pre-split) by letting the viewer **toggle the bug** and see logits / attention collapse.
- Make the expensive ops (GEMV, softmax, Q8_0 dequant, BPE merge) inspectable at **sub-op granularity**, not just “a layer happened.”
- Keep the engine’s identity path untouched. Visualisation consumes a **trace**. `forward()` stays the oracle.

Non-goals for the first cut:

- Running Qwen3-0.6B inside the tab (610 MB GGUF, ~1 tok/s even in Node, 151936-wide logits).
- A production dashboard, WebGPU, Three.js, React, or a second inference engine.
- Training, backprop, or “what the model is thinking” narratives. Show tensors, not stories.
- Bit-identical replay of llama.cpp internals. We visualise **ts-llm**.

---

## 2. Why the tiny net is the teaching surface

Qwen3-0.6B is the identity target. It is a terrible first visualisation:

| | 0.6B | Phase 5 tiny net (`tests/qwen3.test.ts`) |
|---|---|---|
| residual | 1024 | **32** |
| layers | 28 | **1** |
| heads / KV heads | 16 / 8 | **2 / 1** |
| head_dim | 128 | **8** |
| FFN | 3072 | **64** |
| vocab | 151936 | **16** (`t0`…`t15`) |
| n_ctx | 512+ | **8** |
| one GEMV | millions of MACs | a few hundred, countable |
| one forward | ~1 s | microseconds |

At seq_len = 1, softmax of one score is 1 and attention out is V, so QK-Norm and RoPE are **invisible**. The tiny-net golden fixture is already the **second** decode step of tokens `[3, 7]`. The visualiser must default to at least two positions for the same reason.

The tiny net is still a real Qwen3 graph: GQA, per-head QK-Norm, NeoX RoPE, SwiGLU, tied head, ggml `mul_mat` layout. `head_dim = 8` while `hidden / n_heads = 16`, so the “not 64” lesson still holds at toy scale.

**Rule:** every pixel on the main page is a number the tiny `forward()` just wrote. 0.6B is an optional later *summary* feed, not the place you learn the graph.

---

## 3. The residual is the protagonist

Do not draw a box-and-arrow “Transformer block” from a blog post. Draw PLAN.md §7 as a **pipeline the residual walks**, with the current vector always on screen.

One decode step at position `pos`, token id `t`:

```
x = embed[t]                          # copyWeightRow
for layer:
    n  = RMSNorm(x, attn_norm)        # scratch.xn
    q  = n @ Wq                       # 32 → 16  (tiny) / 1024 → 2048 (0.6B)
    k  = n @ Wk
    v  = n @ Wv
    q  = RMSNorm(q, q_norm) per head  # last dim = head_dim, not hidden
    k  = RMSNorm(k, k_norm)
    q,k = RoPE_NeoX(q, k, pos)        # pair i with i + d/2
    cache.append(k, v)                # packed [layer, kv_head, pos, dim]
    attn = GQA(q, cache.k, cache.v)   # scale 1/√d, causal 0..pos, softmax
    x  = x + attn @ Wo                # residual #1
    n  = RMSNorm(x, ffn_norm)
    x  = x + Wdown @ (SiLU(n @ Wgate) * (n @ Wup))   # residual #2
x = RMSNorm(x, output_norm)
logits = x @ Wembed.T                 # tied
token  = sample(logits)               # argmax if temp = 0
```

Around that loop sit two other walks that deserve their own scenes:

```
UTF-8  →  qwen2 split  →  BPE merges  →  token ids
ids    →  tokenBytes   →  streaming UTF-8 piece
```

The UI’s “current thing” is always one named buffer from `scratch` in `src/model/qwen3.ts`:

`x`, `xn`, `q`, `k`, `v`, `attn`, `dx`, `scores`, `gate`, `up`, `logits`.

If a viewer cannot point at which of those is on screen, the visualisation has failed.

---

## 4. Trace, not a second engine

Visualisation must not reimplement the graph in the browser. The engine already has a single decode step (`forward`) and a generate loop. Wrap it with a **trace sink**.

### 4.1 Event shape

Each event is one named op with enough payload to draw, not a core dump:

```ts
type TraceEvent = {
  t: number;                 // monotonic
  scope: "tokenize" | "prefill" | "decode" | "sample" | "quant";
  op: string;                // "embed" | "rms_attn" | "gemv_q" | "qk_norm" | ...
  layer?: number;
  pos: number;
  token: number;
  tensors: Record<string, TensorView>;
  note?: string;             // one-line “why this exists”
};

type TensorView = {
  name: string;              // "scratch.x"
  shape: number[];           // [32] or [2, 8] or [1, 8] scores
  // tiny net: full f32. 0.6B: never full logits.
  data?: Float32Array;
  // always present, cheap:
  min: number;
  max: number;
  mean: number;
  rms: number;
  argmax?: number;
  hash?: string;             // logitsDigest FNV-1a, for 0.6B bisection
  preview?: number[];        // first 8 / downsampled heatmap
};
```

Ops match `src/model/qwen3.ts` in order, not a cleaned-up textbook order. If the code does QK-Norm then RoPE, the trace does too.

### 4.2 How to emit without breaking identity

Do **not** sprinkle `console.log` in the hot GEMV. Two acceptable hooks:

1. **TraceBackend** — a `MathBackend` decorator that calls the real kernel then snapshots `y` / the in-place buffer. Covers `gemv`, `rmsNorm`, `siluInPlace`, `softmaxInPlace`, `ropeNeoX`. Residual add, GQA, `copyWeightRow`, `writeKv` still need explicit calls in a `forwardTraced()` sibling.
2. **`forwardTraced(model, token, pos, cache, sink)`** — a copy of `forward` in `src/model/qwen3-trace.ts` (or a flag on `ForwardOptions`) that is **byte-for-byte the same math**, plus `sink.emit(...)` after each op. Tests: traced logits equal `forward()` logits on the tiny golden vector (`GOLDEN_LOGITS` in `tests/qwen3.test.ts`).

Prefer (2) for the first cut. A decorator misses GQA / residual / embed, which are the interesting pictures. Keep `forward()` as the identity path; the traced sibling is allowed to be slower.

For 0.6B, the sink **drops** `data` and keeps summaries + a 16×16 downsample of attention and a 64-bin residual histogram. Full `logits` (152 k floats) is never shipped to the page.

### 4.3 Transport

| Mode | Who runs the math | How the page gets events |
|---|---|---|
| **A. In-tab tiny net** (default) | bundled `forwardTraced` + `tinyFill` weights | function calls, no network |
| **B. Recorded JSON** | Node `node src/cli.ts --trace …` | static `trace.json` next to the HTML |
| **C. Live 0.6B** (later) | existing `generate()` on `--serve` | SSE `text/event-stream` of summaries |

A is the product. B is how we snapshot a lesson (“Hello” first token, ChatML `<think>`). C is a demo that the same graph is what the CLI runs, not a teaching tool.

---

## 5. Page layout

One screen, four regions, no tabs-for-every-op. Debugger, not slide deck.

```
┌─────────────────────────────────────────────────────────────┐
│ Prompt  [ 3 ] [ 7 ] ▸  ?     pos 1/2   layer 0/0            │
│ [⏮] [◀ step] [▶ play] [step into GEMV]   speed ──●──        │
├──────────────┬──────────────────────────────┬───────────────┤
│ PIPELINE     │ STAGE                        │ NUMBERS       │
│              │                              │               │
│ embed        │  heatmap / bars / pairs      │ shape [32]    │
│ rms attn  ●  │                              │ rms  0.41     │
│ Q,K,V        │                              │ min/max       │
│ qk-norm      │                              │ formula       │
│ rope         │                              │ src file:line │
│ kv write     │                              │               │
│ gqa scores   │                              │               │
│ o_proj +res  │                              │               │
│ swiglu +res  │                              │               │
│ lm_head      │                              │               │
│ sample       │                              │               │
├──────────────┴──────────────────────────────┴───────────────┤
│ TOKENS   t3  t7  ░░░                     KV  pos0█ pos1▒    │
│ residual sparkline across the step ────────────────────     │
└─────────────────────────────────────────────────────────────┘
```

**Pipeline (left).** The §7 list. Current op is highlighted. Clicking an op is “step over to here,” not a separate page.

**Stage (center).** One drawing that matches the op (see §7). Same color scale within a step so residual add is visible as a small delta, not a new random heatmap.

**Numbers (right).** Shape, min/max/rms, the actual formula (`out = x * w / sqrt(mean(x²)+ε)`), and a pointer into this repo (`src/math/naive.ts` `rmsNorm`). No blog prose in the first cut — one sentence max per op.

**Timeline (bottom).** Prompt tokens vs generated tokens; KV slots filling left-to-right; a sparkline of `rms(scratch.x)` after each residual add so skip-connections are not abstract.

Controls work like a debugger:

| Key | Action |
|---|---|
| Step over | next `TraceEvent` |
| Step into | enter GEMV row / softmax term / RoPE pair / BPE merge |
| Step out | finish the current big op |
| Play | auto-advance at a chosen Hz |
| Break on | layer start, lm_head, sample, residual add |

---

## 6. Scenes

Each scene is a filter on the same trace, not a second renderer.

### Scene T — Tokenizer

Input: a short UTF-8 string (include a space, a digit, CJK, `<|im_start|>`).

Walk:

1. Code points.
2. `splitQwen2` spans (`src/tokenizer/pre.ts`), with the regex written on screen. Highlight why `"t3"` splits as `t` + `3` (the tiny-net generate tests skip `encode` for this reason).
3. GPT-2 byte map (each byte → a “character” in the BPE alphabet).
4. Merge loop: current symbol list, next bigram, rank, apply. Animate one merge per step-into.
5. Special-token partition (CONTROL / USER_DEFINED stay whole).
6. Ids. BOS: Qwen3 `add_bos` is false — show the flag from GGUF, do not sneak a BOS in.

Decode side: `tokenBytes` → `Utf8TokenDecoder` so a split code point can yield an empty `piece`. That is a real generate() behaviour, not a footnote.

ChatML is a **thin overlay** on this scene, not a tokenizer feature: `applyChatTemplate` produces a string, then Scene T tokenizes it. Show `<|im_start|>assistant\n` and the empty `<think>` block when thinking is off.

### Scene D — One decode step (default)

The residual walk in §3. Default tokens `[3, 7]`, start at `pos = 1` so attention is non-trivial. Golden logits from `tests/qwen3.test.ts` sit as a checksum in the numbers pane: if they drift, the visualiser is lying.

### Scene A — Attention / GQA

Center stage is a matrix `heads × (pos+1)` of scores, then the same matrix after softmax.

Must show, not tell:

- Causal: future positions do not exist (decode attends `0..pos` only; there is no huge N×N mask tensor in this engine).
- Scale `1/√head_dim` (`attentionScale` in `src/math/backend.ts`).
- **GQA:** query head `h` reads KV head `floor(h / nRep)`. Tiny net: both query heads share KV head 0. Draw the two Q rows pointing at the same K/V strip. 0.6B: 16 Q → 8 KV, pairs of Q heads share.
- Softmax max-subtract (step-into): raw scores → subtract max → exp → divide. One bar chart, three frames.

### Scene K — KV cache over time

The packed layout `[n_layer, n_kv_head, n_ctx, head_dim]` as a strip of slots. Each decode **writes** one position per layer (`writeKv`); attention **reads** `0..pos`. Prefill is the same write, `n` times, with `logits: false` until the last token.

Show why we cache: without it, step `t` would recompute K/V for `0..t`. With it, we only write the new column. Byte cost on screen: `kvBytesPerToken` (tiny: small; 0.6B: **224 KiB / token**).

### Scene S — Sampling

`src/sample.ts`, not “the model picks a word.”

- `temp = 0`: argmax, ties keep the **smallest index**. Highlight the winner on the 16-logit bar. RNG is not called.
- `temp > 0`: logits / temp, optional top-k (drop the rest, show them greyed), softmax, inverse-CDF. Step-into the dart: `u = mulberry32(seed)`, accumulate, land. Seed 0’s first draw is `0.2664292087` — put it on screen so “seeded” is a number.
- Top-k = 1 equals greedy. Tiny-net generate tests already assert this.

### Scene Q — One Q8_0 block

Not a 0.6B weight dump. One block: 32 int8s + 1 f16 scale = 34 bytes. `y[j] = qs[j] * d`.

Step-into:

1. 32 floats (a synthetic row or one dequantized embedding row).
2. `amax`, `d = amax / 127`, store as f16 (round-to-nearest-even).
3. `roundf` (halfway **away from zero**, not `Math.round`).
4. Reconstruct. Residual error bars. Mention that this is why ts-llm’s first matmul is “dequant then GEMV,” and why llama.cpp CPU instead quantizes activations and integer-dots — token identity is still the bar, bit-identical logits are not.

Optional toggle: row-wise GEMV (`--backend q8`) dequants **one weight row**, dots, discards. Animate a single row flying through scratch. This is the RAM story (~2.4 GB f32 vs ~0.75 GB packed), not a speedup.

### Scene X — Identity traps (mutations)

Reuse the mutation tests. Same tiny net, same `[3, 7]`, three toggles:

| Toggle | What changes | What the viewer should notice |
|---|---|---|
| skip QK-Norm | no per-head RMS on Q/K | golden logits fail; attention scores smear |
| interleaved RoPE | pair `(2i, 2i+1)` instead of `(i, i+d/2)` | at `pos = 0` nothing (RoPE is identity); at `pos = 1` logits move |
| fake head_dim = hidden/heads | reshape Q as 2×16 instead of 2×8 | every QKV view is wrong; picture breaks immediately |

Caption: these are the bugs that look like “the model is dumb” for days. `pos = 0` RoPE identity is why the golden fixture is step 2.

---

## 7. How to draw each op

Keep to Canvas 2D or SVG. No 3D. Color scale: diverging, zero-centered, shared within a step.

| Op | Drawing | Step-into |
|---|---|---|
| embed | 32-cell heatmap; token id on the row of `token_embd` | highlight the row index = token id |
| RMSNorm | before/after bars + the scalar `scale = 1/sqrt(mean sq + ε)` | show sum-of-squares accumulating |
| GEMV | matrix × vector → vector. Tiny `Wq` is 16×32: drawable as a grid | **one output row at a time**: the row of A lights up, the running dot product grows. This is the “big operation” the user asked for |
| QK-Norm | Q split into 2 strips of 8; each strip RMSNormed with the **same** `q_norm` of length 8 | contrast with a wrong “norm the 16-vector” |
| RoPE NeoX | 4 pairs per head as 2D points / clock hands. Pair `i` with `i+4` | rotate by `pos * θ^(-2i/d)`; overlay interleaved pairing in grey when Scene X is on |
| KV write | strip of `n_ctx` slots; current `pos` fills | packed offset formula: `((layer * nKv + h) * nCtx + pos) * d` |
| GQA scores | 2×seq bars; softmax as stacked probability | one head’s dots against shared K |
| attn @ Wo + residual | `x` and `dx` as two heatmaps, then `x + dx` | fade in the skip: most of `x` survives |
| SiLU / SwiGLU | `gate`, `up`, `SiLU(gate)`, product | curve of `x/(1+e^{-x})` with the actual values as dots |
| lm_head | 16 logit bars (tiny) or top-8 + hash (0.6B) | tied: same memory as `token_embd`, GEMV is `x @ W.T` |
| sample | see Scene S | dart on the CDF |
| BPE merge | symbol list, next pair boxed | one merge |

GEMV step-into is the centrepiece of “execute big operations step by step.” On the tiny net a 16×32 matmul is 16 frames of 32 fused multiply-adds. On 0.6B, step-into a **single illustrative row** (first row of `attn_q`, or a 32-wide Q8_0 block) and refuse to animate 151936 lm_head rows.

---

## 8. 0.6B in the browser (later, optional)

Only after Scene D works on the tiny net.

Constraints that do not go away:

- Weights stay on the Node process (`--serve`). The tab never loads the GGUF.
- Prefill is still one forward per prompt token (~1 s). A 20-token prompt is 20 seconds before the first generated token. The page must show **prefill progress** (token `i / n`, layer `k / 28`) or it will look hung.
- Payload per decode: layer rms of `x`, 16×seq attention downsample (or 8 KV heads × seq), top-8 logits, `logitsDigest` hash, sampled id/piece. Not scratch buffers.
- Reuse `--stop-after-layer` and `--dump-logits`. The visualiser is a structured dump, not a new runtime.
- Single-flight queue already in `src/server.ts`: one traced generate at a time.

This mode answers “is this the real model?” It is not how anyone learns GQA.

---

## 9. Implementation phases

Same discipline as PLAN.md: exit criterion before the next phase. Engine identity tests stay green throughout.

- [x] V0 — trace sibling
- [x] V1 — recorded tiny-net page
- [x] V2 — live in-tab tiny net
- [x] V3 — tokenizer + sample + Q8 scenes
- [x] V4 — identity-trap toggles
- [ ] V5 — optional live 0.6B summaries

### V0 — trace sibling

- [x] `src/model/qwen3-trace.ts`: `forwardTraced` + `TraceSink`.
- [x] Emit one event per op in §3, with full `Float32Array` copies of tiny scratch buffers (they are tiny).
- [x] Test: `forwardTraced` logits match `GOLDEN_LOGITS` and match `forward()` on the same weights (L∞ = 0).
- [x] Test: event `op` sequence is a frozen list (regression if someone reorders the graph).

Exit: `npm test` includes a trace test; no HTML yet.

### V1 — recorded tiny-net page

- [x] `src/viz/record.ts` (Node): run tokens `[3, 7]`, write `viz/trace-tiny.json`.
- [x] `viz/index.html` + `viz/app.js` (vanilla, **zero npm deps**): load the JSON, pipeline + heatmap + step/play.
- [x] Serve with anything static (`python -m http.server` or a 20-line Node handler). Do not add a bundler until V2 needs one.

Exit: open the HTML, step from embed to sample on `pos = 1`, see 16 logit bars, checksum matches `GOLDEN_LOGITS`.

### V2 — live in-tab tiny net

- [x] Bundle **only** the tiny path: `allocQwen3Weights`, `tinyFill`, `createQwen3Model`, `forwardTraced`, `sample`. No `fs`, no GGUF reader required on this path.
- [x] Prompt UI: pick token ids `0..15` or a two-token canned sequence. Run prefill+decode in the tab.
- [x] Step-into GEMV (one output row) and softmax.

If a bundler is required, keep it a **devDependency** (esbuild is enough). The engine remains zero-runtime-dep. The viz page is a frontend, like `cli.ts` and `server.ts`.

Exit: change token 7 → 8 in the UI, step, logits change, no network.

### V3 — tokenizer, sample, Q8

- [x] Scene T with a **fixture** string list (the Phase 4 tokenizer fixtures), still matching `llama-tokenize` ids. In-tab encode needs either a stub vocab or a trimmed GGUF metadata JSON (tokens + merges + types). Do not ship the 0.6B weight blob to teach BPE.
- [x] Scene S with temp / top-k / seed sliders; greedy checksum unchanged at temp 0.
- [x] Scene Q on a hand-built `block_q8_0` (the existing unit test in `tests/quant.test.ts` is the fixture).

Exit: three extra scenes reachable from the same page; tokenizer ids on `"Hello"` match the Phase 4 fixture.

### V4 — identity traps

- [x] Toggles in §6 Scene X. Side-by-side or overlay: healthy vs mutated logits / attention.
- [x] Caption the `pos = 0` RoPE-identity trap.

Exit: turning on interleaved RoPE at `pos = 1` moves logits; at `pos = 0` it does not.

### V5 — live 0.6B summaries (optional)

- [ ] `POST /v1/trace` or SSE on `--serve --trace`: summary events only.
- [ ] Prefill progress bar. Top-8 tokens with decoded pieces. Layer rms sparkline.
- [ ] Refuse full residuals / full logits.

Exit: `curl` a short prompt, page shows 28 layer ticks then a greedy token that matches the CLI on the same prompt (`temperature: 0`).

---

## 10. Layout in the repo

```
src/
  model/qwen3-trace.ts     # V0: forwardTraced + TraceSink
  model/load-weights.ts    # GGUF load; not imported by the tiny path
  viz/
    record.ts              # V1: Node → viz/trace-tiny.json
    tiny.ts                # tinyConfig / tinyFill / GOLDEN_LOGITS
    run.ts                 # V2: runTinyTrace (no fs)
    step-into.ts           # GEMV row + softmax frames
    tokenize.ts            # V3 Scene T
    sample-trace.ts        # V3 Scene S
    q8-block.ts            # V3 Scene Q
    tokenizer-vocab.ts     # trimmed Qwen3 vocab for fixtures
    traps.ts               # V4 Scene X identity-trap toggles
    browser.ts             # in-tab entry; bundled
viz/
  index.html
  app.js                   # vanilla UI; imports tiny-engine.js
  tiny-engine.js           # generated by npm run viz:build
  style.css
  trace-tiny.json          # recorded lesson; small, committable
tests/
  trace.test.ts            # logits identity vs forward()
  viz-v4.test.ts           # Scene X: interleaved pos=0 identity / pos=1 move
```

`src/viz/` is a frontend, same rule as PLAN.md §4.7: the transformer does not see the DOM. Tests never need a browser. Playwright is out of scope until someone wants it; V0–V4 are asserted with `node:test` on traces plus a short manual click-through.

Do not import `src/cli.ts` or `src/server.ts` from the page.

---

## 11. Design principles (on top of PLAN.md §4)

1. **Same graph, same names.** If the buffer is `scratch.xn`, the label is `scratch.xn`. Do not rename RMSNorm to “LayerNorm” to be friendly.
2. **Full numbers on the tiny net, summaries on 0.6B.** Never pretend a 1024-d heatmap is more honest than 32 labelled cells.
3. **Step-into is for ops with a loop the reader should understand** (GEMV row, softmax, RoPE pair, BPE merge, Q8_0 block, CDF sample). Do not step into `Float32Array` index arithmetic.
4. **Mutations are first-class.** A visualisation that cannot show the wrong RoPE pairing is a poster, not a teacher.
5. **Zero runtime deps for the engine.** The page may add a *dev* bundler. No React, no ndarray, no chart library. Canvas + a few DOM nodes.
6. **Identity is a checksum, not a vibe.** `GOLDEN_LOGITS` and tokenizer fixtures are on-screen hashes. If they drift, stop and fix.

---

## 12. Risks

1. **Pretty but false.** A heatmap without a checksum will drift from `forward()` the first time someone “simplifies” a reshape. Mitigate: V0 test, on-screen golden hash.
2. **Animating 0.6B.** Irresistible, unusable. Mitigate: V5 is summaries only; GEMV step-into is one row.
3. **seq_len = 1 attention.** Looks like the model “copies V.” Mitigate: default `[3, 7]`, start the camera at `pos = 1`.
4. **Bundling Node-only modules.** `fs`, `node:http`, `src/cli.ts` pulled into the tab. Mitigate: `src/viz/tiny.ts` as a leaf; trace sibling must not import the reader.
5. **Tokenizer in the tab.** Full Qwen3 vocab is ~152k strings. Mitigate: Scene T uses a fixture subset or GGUF metadata JSON, not the weight file.
6. **Play mode too fast / too slow.** Default step, not play. Play is a convenience for residual sparklines.

---

## 13. Suggested first session

1. V0: `forwardTraced` + identity test against `GOLDEN_LOGITS` (~one sitting).
2. V1: dump JSON, one HTML heatmap, step from embed to sample on `pos = 1`.
3. Then pick V2 (interactive tiny net) or V3 Scene T (tokenizer) depending on whether the next lesson is “the residual” or “why `"t3"` is two tokens.”

The first line of visualisation code that should exist is `src/model/qwen3-trace.ts`, not a React app.

---

## 14. Relation to PLAN.md

PLAN.md §1 listed browser as a v1 non-goal. That still holds for **inference as a product**. This document is an optional teaching frontend on the tiny net (and later a summary view of the Node server). It is not Phase 12. Do not block Q4_K, prompt GEMM, or WASM work on it.

When a V-phase completes, tick it here the same way PLAN.md ticks Phases 0–11.
