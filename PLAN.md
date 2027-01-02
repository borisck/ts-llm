# ts-llm: a pure TypeScript LLM inference engine

A learning project: run small decoder-only models in TypeScript with almost no libraries, using [llama.cpp](https://github.com/ggml-org/llama.cpp) as the correctness oracle. The first (and primary) target is **Qwen3-0.6B**. Speed does not matter. Clarity, numerical honesty, and a clean place to later swap in faster matmul do.

This is a plan, not a spec frozen in amber. The phases are ordered so each one is testable before the next begins.

---

## 1. Goal

Load a GGUF file of Qwen3-0.6B and produce the **same greedy tokens** as llama.cpp on the same file, same prompt, CPU, temperature 0.

Secondary goals:

- Keep the runtime dependency list at **zero** (Node.js built-ins only). TypeScript itself is a dev dependency.
- Write every hot kernel behind a small interface so matmul (then RMSNorm, softmax, dequant) can be replaced without touching the transformer.
- Stay small enough that a reader can follow a token from UTF-8 bytes to logits in one sitting.

Non-goals for v1:

- Speed, SIMD, GPU, threads, mmap tricks.
- Training, LoRA, speculative decoding, grammar sampling.
- MoE, multimodal, sliding-window Qwen3 variants, YaRN.
- Bit-identical float32 logits with ggml (see §3). Token identity is the bar.
- Browser, as a first runtime. Node.js is enough; the math has no Node-specific APIs, so a browser port is later, not now.

---

## 2. Why this model, this format, this reference

**Qwen3-0.6B** is the smallest dense Qwen3. It is a Llama-family decoder with a few extra knobs that make it a better teacher than “Llama 7B shrunk in your head”:

| Hyperparameter | Value | Why it matters |
|---|---|---|
| `hidden_size` | 1024 | Residual stream width. |
| `num_hidden_layers` | 28 | Full stack, not a toy. |
| `num_attention_heads` / `num_key_value_heads` | 16 / 8 | GQA; each KV head is shared by 2 query heads. |
| `head_dim` | **128** | **Not** `hidden_size / n_heads` (that would be 64). `q_proj` is 1024→2048, `o_proj` is 2048→1024. |
| `intermediate_size` | 3072 | SwiGLU FFN. |
| `vocab_size` | 151936 | Tied input/output embeddings. |
| `rms_norm_eps` | 1e-6 | llama.cpp `qwen3.attention.layer_norm_rms_eps`. |
| `rope_theta` | 1e6 | NeoX-style RoPE, full `head_dim`. |
| `max_position_embeddings` | 40960 | We will cap context far below this. |
| QKV bias | none | Unlike Qwen2. |
| QK-Norm | per-head RMSNorm on Q and K **before** RoPE | The Qwen3-specific gotcha. |
| Sliding window | off on 0.6B | Plain causal attention. |

**GGUF** is the native llama.cpp container: architecture hyperparameters, tokenizer, chat template, and quantized weights in one file. Matching llama.cpp means reading the same file, not re-deriving a Hugging Face layout.

**llama.cpp CPU** (`-ngl 0`) is the oracle. GPU backends, Flash Attention, and quantized `vec_dot` all change arithmetic. The comparison command is always the same GGUF, greedy, no GPU offload.

Recommended first weights: official `Qwen/Qwen3-0.6B-GGUF` **Q8_0** (~0.6 GB). F16 is cleaner numerically but ~1.2 GB; Q4_K comes after Q8_0 works.

---

## 3. What “identical to llama.cpp” actually means

Three nested claims, from useful to painful:

1. **Tokenizer identity.** `encode(s)` and `decode(ids)` match `llama-tokenize` on a fixture list (ASCII, CJK, emoji, leading spaces, special tokens).
2. **Greedy token identity.** For a handful of prompts, the next N token ids match `llama-cli -ngl 0 --temp 0`.
3. **Logit closeness.** First-step logits within a small L∞ / RMSE of a llama.cpp dump. Nice to have; not required to call the engine done.

We do **not** promise bit-identical float32 logits, and we should not pretend to:

- JavaScript arithmetic is IEEE-754 **float64**. ggml is **float32**. Storing `Float32Array` still promotes every `a * b + c` to f64 unless we `Math.fround` after every op (slow, still not a ggml graph).
- llama.cpp CPU **does not** dequantize Q8_0 weights to f32 and GEMM. It quantizes activations to Q8_0 and runs integer `vec_dot`. Dequant-then-matmul in TypeScript is a different algorithm. It is the right first algorithm. It will not match ggml’s Q8_0 kernels bit-for-bit.
- Summation order in naive matmul vs ggml’s blocked kernels shifts ULP and can flip a near-tied argmax.

Practical rule: implement the **Qwen3 graph** the way llama.cpp’s `src/models/qwen3.cpp` does (same norms, same RoPE type, same scale, same tied head). Compare greedy tokens on Q8_0. If a prompt disagrees, dump first-token logits from both sides and find the first op that diverges. If we later want ggml-identical Q8_0, implement `quantize_row_q8_0` + `ggml_vec_dot_q8_0_q8_0` as an optional matmul backend — that is an optimization/correctness experiment, not phase 1.

---

## 4. Design principles

1. **One architecture first.** Hard-code Qwen3. Do not build a model registry, a graph compiler, or a GGML interpreter. A second arch (plain Llama) is a later copy-and-delete of QK-Norm, not a framework.
2. **Decode-shaped, not train-shaped.** Batch = 1. Prefill can be a loop over prompt tokens at first (correct, slow). A real prefill GEMM is an optimization.
3. **Kernels are data + loops.** `Float32Array`, integer index math, no ndarray library. A `Tensor` is `{ data, shape, strides }` plus helpers. No broadcasting framework.
4. **Weights stay where they are.** First load: dequantize each weight tensor to f32 once. Later: keep Q8_0 bytes and dequantize inside GEMV. The `MathBackend` interface is what makes that swap local.
5. **GGUF is source of truth.** Hyperparameters, vocab, merges, special token ids, and (later) chat template all come from the file, not from a handwritten `config.json`.
6. **Tests before the 0.6B forward pass.** A wrong RMSNorm or NeoX vs interleaved RoPE will look like “the model is dumb” for days.
7. **Frontends are thin.** `cli.ts` and a future HTTP server both call `generate()`. The transformer never sees argv, HTTP, or OpenAI JSON.

---

## 5. Runtime and libraries

| Layer | Choice | Rationale |
|---|---|---|
| Language | TypeScript, strict | Learning project; types document tensor shapes. |
| Runtime | Node.js 22+ | `fs`, `DataView`, `Float32Array`. |
| Package type | ESM | |
| Runtime npm deps | **none** | |
| Dev deps | `typescript` only | Tests via `node:test` + `node --experimental-strip-types` (or `tsc` then `node`). Add a test runner only if strip-types is miserable. |
| CLI | `src/cli.ts` | `--model`, `--prompt`, `--n`, `--temp`, `--info`. |
| HTTP (later) | Node `http` | OpenAI-compatible routes; still no Express/Fastify. |

No `onnxruntime`, no `transformers`, no native llama.cpp bindings, no `tiktoken` WASM. Tokenizer is ours, from GGUF.

---

## 6. Layout

```
src/
  cli.ts                 # thin argv → generate
  index.ts               # public: load(), generate(), startServer()
  gguf/
    reader.ts            # header, KV, tensor infos, slice reads
    types.ts             # ggml type enum, metadata value types
  quant/
    f16.ts               # IEEE half ↔ float32
    q8_0.ts              # block_q8_0 dequant, quantize_row, vec_dot
  tensor.ts              # Float32Array tensor, views, copy
  math/
    backend.ts           # MathBackend interface (Float32Array | Q8Matrix)
    naive.ts             # reference GEMV/GEMM, RMSNorm, softmax, SiLU, RoPE
    q8.ts                # row-wise Q8_0 GEMV and optional q8dot
  backend/
    wasm.ts              # stub MathBackend (throws)
  model/
    config.ts            # Qwen3Config parsed from GGUF KV
    weights.ts           # named tensors + dequant-on-load
    qwen3.ts             # one forward step
    kv-cache.ts
  tokenizer/
    bpe.ts               # GPT-2 style merges from GGUF
    pre.ts               # llama.cpp `qwen2` pre-tokenizer
  sample.ts              # greedy first; temperature / top-k later
  generate.ts            # prefill + decode loop; async iterable of tokens
  chat.ts                # hardcoded Qwen3 ChatML
  server.ts              # Node http, OpenAI-compatible routes
  openapi.ts             # OpenAPI 3.1 document (GET /openapi.json)
openapi.yaml             # OpenAPI 3.1 description of those routes
tests/
  gguf.test.ts
  quant.test.ts
  math.test.ts
  tokenize.test.ts
  greedy.golden.test.ts  # optional, needs a local GGUF + llama-cli
  server.test.ts         # OpenAI HTTP mapping; live check needs GGUF
models/                  # gitignored
scripts/
  compare-llama.sh
```

`MathBackend` (the extension point the rest of the project is built around):

```ts
interface MathBackend {
  /** y = A x, A is [rows, cols] row-major f32, x/y f32 */
  gemv(A: Float32Array, rows: number, cols: number, x: Float32Array, y: Float32Array): void;
  rmsNorm(x: Float32Array, weight: Float32Array, eps: number, out: Float32Array): void;
  siluInPlace(x: Float32Array): void;
  softmaxInPlace(x: Float32Array): void;
  ropeNeoX(qOrK: Float32Array, nHeads: number, headDim: number, pos: number, theta: number): void;
}
```

A later `Q8GemvBackend` implements `gemv` from quantized blocks without changing `qwen3.ts`. A still later WASM/WebGPU backend does the same.

---

## 7. The forward pass (what we are implementing)

One decode step, token `t` at position `pos`, residual `x ∈ R^{1024}`:

```
x = embed[t]                          # token_embd, or dequantized row
for layer in 0..27:
    n = RMSNorm(x, attn_norm)         # eps 1e-6
    q = n @ Wq                        # 1024 → 2048, reshape (16, 128)
    k = n @ Wk                        # 1024 → 1024, reshape (8, 128)
    v = n @ Wv                        # 1024 → 1024, reshape (8, 128)
    q = RMSNorm(q, q_norm)            # per head, last dim 128
    k = RMSNorm(k, k_norm)
    q, k = RoPE_NeoX(q, k, pos)       # pair (i, i + head_dim/2), θ = 1e6
    cache.append(k, v)
    attn = GQA(q, cache.k, cache.v)   # scale 1/√128, causal, softmax
    x = x + attn @ Wo                 # 2048 → 1024
    n = RMSNorm(x, ffn_norm)
    x = x + Wdown @ (SiLU(n @ Wgate) * (n @ Wup))   # 1024 → 3072 → 1024
x = RMSNorm(x, output_norm)
logits = x @ Wembed.T                 # tied; 1024 → 151936
token = argmax(logits)                # greedy
```

Pin these; they are where ports silently go wrong:

- **GGML weight layout.** GGUF dims are innermost-first. A tensor listed `{n_embd, n_out}` is contiguous in `n_embd`. `gemv` must match ggml `mul_mat`, not PyTorch `Linear` (`[out, in]`). Verify with one known row of `token_embd` against llama.cpp / a Python GGUF dump before wiring layers.
- **RoPE is NeoX, not Llama-interleaved.** Pair dimension `i` with `i + d/2`, not `(2i, 2i+1)`. Qwen3 uses this (`LLAMA_ROPE_TYPE_NEOX`).
- **QK-Norm before RoPE**, on `head_dim`, not on `hidden_size`. V is not normed, not rotated.
- **Tied head.** 0.6B GGUFs often omit `output.weight`. Use `token_embd`.
- **Causal mask + GQA index.** `kv_head = q_head >> 1` (or `/ 2`). Prefill must mask future tokens; decode with a cache does not need a mask if we only score against `0..pos`.
- **SiLU** is `x / (1 + exp(-x))`, not GELU.

KV cache size (f32):

```
n_layer * 2 * n_kv_head * head_dim * n_ctx * 4
= 28 * 2 * 8 * 128 * n_ctx * 4
≈ 224 KiB per token of context
```

At `n_ctx = 2048` that is ~450 MB, on top of dequantized weights. For Q8_0 dequantized to f32, weights are ~2.4 GB — start Node with `--max-old-space-size=8192`. A later quantized GEMV drops weight RAM to ~0.6 GB.

Cap `n_ctx` at 512 or 1024 until the cache is a packed `[n_layer, 2, n_kv, n_ctx, head_dim]` buffer, not a JS array of arrays.

---

## 8. Tokenizer and chat

Qwen3 GGUFs ship a **GPT-2-style BPE** (`tokenizer.ggml.model = "gpt2"`) plus llama.cpp pre-tokenizer type **`qwen2`**.

Implementation order:

1. Read `tokenizer.ggml.tokens`, `tokenizer.ggml.merges`, special ids (`bos`, `eos`, `eot`, add-bos flags) from GGUF.
2. Implement byte-level BPE (the standard merge-priority loop).
3. Implement the `qwen2` pre-split so that raw UTF-8 is cut the same way llama.cpp cuts it. **This is the usual identity bug**, not the merge table.
4. Decode via the vocab byte mapping, not `String.fromCharCode` on token ids.

Do not use a chat template until greedy completion on a raw `-p` prompt matches. Then, optionally, apply the GGUF `tokenizer.chat_template` for Qwen3 instruct (ChatML + optional `<think>`). Jinja in TypeScript is out of scope; a hardcoded Qwen3 template is enough.

Special tokens we will trip over: `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`. They must come out of BPE as single ids, same as llama.cpp.

---

## 9. GGUF reader

Implement GGUF v3 little-endian only (v2 is the same layout with the same 64-bit counts; reject v1).

```
magic "GGUF"          u32
version               u32
tensor_count          u64
metadata_kv_count     u64
metadata_kv[]         (string key, u32 type, value)
tensor_info[]         (name, n_dims, dims[n], ggml_type, offset)
padding to ALIGNMENT  (default 32)
tensor_data
```

Value types: u8/i8/u16/i16/u32/i32/f32/u64/i64/f64/bool/string/array. Arrays are homogeneous. Strings are `u64 length + bytes`, no NUL.

Tensor `offset` is relative to the start of `tensor_data`. Do not load every blob on parse: keep `{ name, shape, type, fileOffset, nBytes }`, then `readTensor(name)` when the model asks.

Types we need on day one:

| ggml type | Use |
|---|---|
| F32 (0) | norms, sometimes small tensors |
| F16 (1) | optional full-precision weights |
| Q8_0 (8) | first quantized target: 32 weights + fp16 scale per block |

Q4_K / Q6_K are a later `quant/` file. K-quants are superblocks of 256 with packed sub-block scales; do not start there.

`general.architecture` must be `qwen3`. Read `qwen3.context_length`, `qwen3.embedding_length`, `qwen3.block_count`, `qwen3.attention.head_count`, `qwen3.attention.head_count_kv`, `qwen3.attention.key_length` / `value_length` (head_dim), `qwen3.rope.freq_base`, `qwen3.attention.layer_norm_rms_eps`, `qwen3.feed_forward_length`.

---

## 10. Phases

Each phase has an **exit criterion**. Do not start the next phase until it holds.

- [x] Phase 0 — skeleton
- [x] Phase 1 — GGUF inspector
- [x] Phase 2 — f16 / Q8_0 dequant
- [x] Phase 3 — math kernels
- [x] Phase 4 — tokenizer
- [x] Phase 5 — one-layer synthetic Qwen3
- [x] Phase 6 — full Qwen3 load + single-token logits
- [x] Phase 7 — KV cache and generation
- [x] Phase 8 — sampling (thin)
- [x] Phase 9 — chat template and UX
- [x] Phase 10 — the matmul fork in the road
- [x] Phase 11 — OpenAI-compatible HTTP API

### Phase 0 — skeleton

- [x] `package.json`, `tsconfig.json` (`strict`, `noUncheckedIndexedAccess`), `src/cli.ts --help`, `node:test` smoke test.

Exit: `npx tsc --noEmit` and `node --test` both pass on an empty test.

### Phase 1 — GGUF inspector

- [x] Reader + `cli --info`: magic, version, architecture, hparams, tensor table (name, type, shape, nbytes). No dequant.

Exit: `--info` on Qwen3-0.6B-Q8_0 prints 28 layers, `head_dim` 128, vocab 151936, and tensor names `token_embd.weight`, `blk.0.attn_q_norm.weight`, `blk.0.ffn_gate.weight`, `output_norm.weight`. Cross-check against `llama-gguf` / `llama-cli --verbose` if installed.

### Phase 2 — f16 / Q8_0 dequant

- [x] `f16ToF32`, `dequantRowQ8_0`. Unit tests from ggml’s reference: a hand-built `block_q8_0` (scale + 32 int8s) must round-trip to the documented `q * d` formula. Include a packed-file test: dequantize `output_norm` (F32) and one Q8_0 row of `token_embd`, snapshot a few values.

Exit: Q8_0 block test + one real embedding row matches a dump from Python `gguf` or llama.cpp. This is also where GGML dim order is confirmed.

### Phase 3 — math kernels

- [x] Naive loops, `Float32Array`, tests against closed form:
  - GEMV: `A` 4×3, known `x`, known `y`.
  - RMSNorm: one vector, `eps = 1e-6`.
  - SiLU at 0, ±1, large |x|.
  - Softmax: uniform, one-hot-ish, with the max-subtract.
  - RoPE NeoX: `head_dim = 4` or 8, `pos = 0` (identity-like) and `pos = 1` against a tiny Python snippet or hardcoded numbers.
  - Attention scale `1/sqrt(128)`.

Exit: all kernel tests green. No model yet.

### Phase 4 — tokenizer

- [x] BPE + `qwen2` pre-tokenizer. Fixtures: empty string, `"Hello"`, `" Hello"`, a Chinese sentence, emoji, `<|im_start|>user`, a multiline prompt.

Exit: token id lists match `llama-tokenize -m <same.gguf> --ids` for every fixture.

### Phase 5 — one-layer synthetic Qwen3

- [x] Construct a **tiny** Qwen3-shaped network in tests (e.g. `hidden=32`, `heads=2`, `kv=1`, `head_dim=8`, `ff=64`, `n_layer=1`, `vocab=16`) with deterministic weights (not a real GGUF). Forward one token. Check residual add, GQA repeat, QK-Norm shapes, tied head.

Exit: shape-correct forward; a mutation (skip q_norm, wrong RoPE pairing) fails a numeric fixture. This is the regression net for later kernel swaps.

### Phase 6 — full Qwen3 load + single-token logits

- [x] Load real Q8_0, dequant weights to f32, run **one** prompt token (or a short prompt, last-position logits only). CLI: print top-5 ids and values.

Exit: greedy **first generated token** matches llama.cpp on at least three prompts (`"Hello"`, `"The capital of France is"`, a short ChatML user turn). If it fails: binary-search layers — compare `attn_norm` output, then Q, then scores — by dumping intermediates from a debug build of llama.cpp or by instrumenting both. Do not “tune eps” to hide a layout bug.

### Phase 7 — KV cache and generation

- [x] Prefill (even token-by-token) then decode `n` tokens. Stop on EOS / `|im_end|` / `--n`. `generate()` is an async iterator of decoded pieces; the CLI prints them, and a later HTTP server can SSE-wrap the same iterator.

Exit: `scripts/compare-llama.sh` — same GGUF, `-p`, `-n 16`, `--temp 0`, `-ngl 0` — token ids equal. Document any remaining mismatch (prompt with BOS, add-bos flag: GGUF `tokenizer.ggml.add_bos_token` is often false for Qwen).

### Phase 8 — sampling (thin)

- [x] Temperature and top-k, seeded RNG (`mulberry32` or similar, **not** `Math.random`). Greedy remains the identity path. No nucleus required for v1.

### Phase 9 — chat template and UX

- [x] Hardcoded Qwen3 ChatML. `--system`, `--interactive` optional. Still zero deps.

### Phase 10 — the matmul fork in the road

Keep dequant-at-load as `NaiveF32Backend`. Add:

- [x] **Row-wise Q8_0 GEMV** — dequant one weight row into a scratch buffer, dot with `x`. Same math as now, less RAM.
- [x] (Optional identity experiment) **ggml-style Q8_0×Q8_0 vec_dot** — quantize `x` per block, integer dot, match llama.cpp CPU Q8_0 more closely.
- [x] Stub a `backend/wasm.ts` or `backend/workers.ts` with the same `gemv` signature, empty body, so the extension path is visible.

Exit: generating with (1) matches (0) token-for-token on the golden prompts. RAM of the process drops toward the GGUF size. `--backend q8` on Qwen3-0.6B Q8_0: RSS ~0.75 GB (GGUF is ~0.6 GB); greedy n=16 matches the Phase 7 fixture.

Q4_K, F16-on-the-fly, and multi-thread are after this, not in v1.

### Phase 11 — OpenAI-compatible HTTP API (after v1)

- [x] Not part of the identity milestone. Do this only after Phases 7–9: a working generate loop, sampling, and a Qwen3 chat template.
- [x] Node `http` server in `src/server.ts`: `GET /v1/models`, `POST /v1/completions`, `POST /v1/chat/completions`, `GET /openapi.json`. Single-flight queue. CLI `--serve`.
- [x] Unit tests with a fake `generate()` (no GGUF). Live greedy check skips unless `TS_LLM_MODEL` is set.

Exit: `curl` against `/v1/chat/completions` (non-stream and `stream: true`) returns OpenAI-shaped JSON / SSE, and a fixture of messages yields the same decoded text as the CLI on the templated prompt. Serve `openapi.yaml` at `/openapi.json`.

Details in §11.

---

## 11. Later: OpenAI-compatible HTTP API

Two related artifacts, one engine:

| Name | What it is |
|---|---|
| **OpenAI-compatible API** | The wire format clients already speak (`POST /v1/chat/completions`, …). Same idea as llama.cpp’s `llama-server`. |
| **OpenAPI 3.1** | A YAML/JSON description of those routes (`openapi.yaml`), served at `/openapi.json` so Swagger UI, codegen, and humans can read them. |

The transformer does not change. `server.ts` is another frontend next to `cli.ts`.

```
HTTP request  →  parse OpenAI JSON  →  chat template  →  generate()  →  OpenAI JSON / SSE
CLI argv      →  raw prompt or ChatML ───────────────→  generate()  →  stdout
```

`generate()` must already be an **async iterator of decoded pieces** (Phase 7). Streaming is `text/event-stream` around that iterator (`data: {choices:[{delta:{content}}]}` then `data: [DONE]`). Non-stream buffers the same iterator.

**Zero extra libraries.** Node’s `http` / `https` is enough. No Express, no Hono, no OpenAPI generator. Hand-write `openapi.yaml` to match the handlers; if they drift, the YAML is wrong.

### Routes for the first cut

| Method | Path | Role |
|---|---|---|
| `GET` | `/v1/models` | One dummy model object; `id` from the GGUF filename or `general.name`. |
| `POST` | `/v1/completions` | Raw prompt completion. Maps onto `--prompt`. |
| `POST` | `/v1/chat/completions` | `messages[]` → Qwen3 ChatML (Phase 9) → generate. |
| `GET` | `/openapi.json` | The OpenAPI document. |

Accepted request fields, first cut: `model`, `prompt` or `messages`, `max_tokens`, `temperature`, `top_k`, `stop`, `stream`, `seed`. Response shape follows OpenAI enough that `openai` Python/JS clients and Open WebUI can call us: `id`, `object`, `created`, `model`, `choices[].message|text`, `choices[].finish_reason`, `usage.{prompt_tokens,completion_tokens}`.

Out of the first server cut (add only if a real client needs them): `tools` / function calling, `response_format.json_schema`, `logprobs`, `n > 1`, embeddings, audio, vision, `/v1/responses`.

### Concurrency

v1 inference is **batch 1, one KV cache**. Two overlapping generations would corrupt state. The server runs a **single-flight queue**: one request in `generate()` at a time; others wait. Do not pretend to be a multi-tenant runtime until each request owns a cache (or we clone/reset between jobs). A loaded model process still only holds one set of weights.

### Prerequisites (already in earlier phases)

- Phase 7: decode loop yields tokens; stop on EOS / stop strings / `max_tokens`.
- Phase 8: `temperature`, `top_k`, seeded RNG — the JSON body must not call `Math.random()`.
- Phase 9: messages → prompt string. The server must not reimplement ChatML differently from the CLI.

### Verification

- Unit-test JSON mapping with a fake `generate()` (no GGUF): known `messages` → known prompt string; known token stream → known OpenAI payload and SSE frames.
- One live test (skip without model): same messages via CLI and via `POST /v1/chat/completions` produce the same text at `temperature: 0`.
- llama.cpp **server** is a UX reference, not a token oracle. Greedy identity stays on `llama-cli` / our CLI (§12).

---

## 12. Verification

Golden path, frozen once Phase 7 works:

```bash
# oracle (CPU, greedy)
llama-cli -m models/Qwen3-0.6B-Q8_0.gguf -p "Hello, my name is" -n 16 --temp 0 -ngl 0 --seed 0 --no-display-prompt

# us
node --max-old-space-size=8192 dist/cli.js --model models/Qwen3-0.6B-Q8_0.gguf --prompt "Hello, my name is" --n 16 --temp 0
```

`scripts/compare-llama.sh` should tokenize both outputs back to ids (or parse llama.cpp’s `--verbose` token log) and `diff`.

Unit tests never require llama.cpp. Golden tests skip if the GGUF or `llama-cli` is missing (`process.env.TS_LLM_MODEL`).

Numeric debug kit to keep around:

- `--dump-logits` on our CLI (print last-position vector hash + argmax + top-8).
- Optional layer index `--stop-after-layer k` for bisection.

---

## 13. Memory and expected slowness

Very rough, Qwen3-0.6B, `n_ctx = 512`, decode:

| | Size |
|---|---|
| GGUF Q8_0 on disk | ~0.6 GB |
| All weights dequantized f32 | ~2.4 GB |
| KV cache f32 | ~110 MB |
| Activations (single token) | a few MB |
| `lm_head` GEMV | 1024 × 151936 — the slowest decode step |

Naive f64 loops in V8 will be **tokens per minute**, not per second. That is acceptable. Prefill of a 100-token prompt without a real GEMM is 100 decode-shaped steps and will feel broken; still implement it that way first, then add a prompt GEMM in Phase 10 if touching the file is painful.

---

## 14. Risks (in the order they usually appear)

1. **Weight transpose.** PyTorch muscle memory vs GGML `mul_mat`. Symptom: fluent garbage, or logits that prefer `!` forever.
2. **`head_dim = 128`.** Using `hidden / n_heads` silently builds 64-wide heads and every QKV view is wrong.
3. **RoPE pairing.** NeoX vs interleaved. Symptom: coherent at position 0, collapse after a few tokens.
4. **QK-Norm omitted.** Qwen2 ports “almost work.” Qwen3 will not.
5. **Tokenizer pre-split.** Merges match, ids do not, especially around punctuation and CJK.
6. **BOS / chat wrapping.** llama.cpp may add BOS or apply a template depending on flags; our CLI must default to *raw prompt bytes* for golden tests.
7. **Heap.** Dequant-all-f32 without `--max-old-space-size` looks like a mysterious crash.
8. **HTTP vs CLI templates.** If the server wraps ChatML and the CLI does not (or they disagree on `<think>`), “API identity” tests fail while greedy `-p` tests still pass. One `applyChatTemplate()` used by both.

---

## 15. Suggested first week of work

If we start implementing in this repo:

1. Phase 0 + 1 (inspector) — one session.
2. Phase 2 + 3 (dequant + kernels) — one session.
3. Phase 4 (tokenizer vs `llama-tokenize`) — one session; do not skip fixtures.
4. Phase 5 (tiny net) then 6–7 (real model) — this is the bulk, and the moment identity is earned.

The first line of code that should exist after the skeleton is `src/gguf/reader.ts`, not `qwen3.ts`.
