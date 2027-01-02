import {
  gemvWeightName,
  gemvXName,
  gemvYLabel,
  gqaIndex,
  qkvIndex,
  QWEN2_SPLIT_PATTERN,
  runQ8Trace,
  runSampleTrace,
  runTinyTrace,
  runTokenizeTrace,
  runTrapTrace,
  softmaxFrames,
  stepExplain,
  TOKENIZE_FIXTURES,
} from "./tiny-engine.js";

const PIPELINE = [
  "embed",
  "rms_attn",
  "gemv_q",
  "gemv_k",
  "gemv_v",
  "qk_norm",
  "rope",
  "kv_write",
  "gqa",
  "residual_attn",
  "rms_ffn",
  "swiglu",
  "rms_out",
  "lm_head",
  "sample",
];

const TOKENIZE_PIPELINE = ["chatml", "codepoints", "specials", "split", "bytes", "merge", "ids", "decode"];
const SAMPLE_PIPELINE = ["logits", "topk", "scale", "softmax", "dart", "pick"];
const Q8_PIPELINE = ["packed", "dequant", "floats", "amax", "scale", "roundf", "reconstruct", "error"];

const OP_INFO = {
  embed: {
    formula: "x = token_embd[token]",
    src: "src/model/weights.ts copyWeightRow",
    primary: "scratch.x",
  },
  rms_attn: {
    formula: "xn = x · w / √(mean(x²) + ε)",
    src: "src/math/naive.ts rmsNorm",
    primary: "scratch.xn",
  },
  gemv_q: {
    formula: "q = Wq xn   rows = n_head · head_dim",
    src: "src/math/naive.ts gemv",
    primary: "scratch.q",
  },
  gemv_k: {
    formula: "k = Wk xn   GQA rows = n_kv · head_dim",
    src: "src/math/naive.ts gemv",
    primary: "scratch.k",
  },
  gemv_v: {
    formula: "v = Wv xn",
    src: "src/math/naive.ts gemv",
    primary: "scratch.v",
  },
  qk_norm: {
    formula: "per-head RMSNorm; weight length = head_dim",
    src: "src/model/qwen3.ts rmsNormHeads",
    primary: "scratch.q",
  },
  rope: {
    formula: "NeoX: pair i with i + d/2   identity at pos = 0",
    src: "src/math/naive.ts ropeNeoX",
    primary: "scratch.q",
  },
  kv_write: {
    formula: "offset = ((layer · nKv + h) · nCtx + pos) · d",
    src: "src/model/kv-cache.ts writeKv",
    primary: "scratch.k",
  },
  gqa: {
    formula: "scores = (q·k)/√d; softmax; out = Σ p v",
    src: "src/model/qwen3.ts gqa",
    primary: "probs",
  },
  residual_attn: {
    formula: "x ← x + attn @ Wo",
    src: "src/model/qwen3.ts addInPlace",
    primary: "scratch.x",
  },
  rms_ffn: {
    formula: "xn = x · w / √(mean(x²) + ε)",
    src: "src/math/naive.ts rmsNorm",
    primary: "scratch.xn",
  },
  swiglu: {
    formula: "x ← x + Wdown (SiLU(Wgate n) ⊙ Wup n)",
    src: "src/math/naive.ts siluInPlace",
    primary: "scratch.x",
  },
  rms_out: {
    formula: "xn = x · w / √(mean(x²) + ε)",
    src: "src/math/naive.ts rmsNorm",
    primary: "scratch.xn",
  },
  lm_head: {
    formula: "logits = xn @ Wemb.T   (tied)",
    src: "src/model/qwen3.ts forward",
    primary: "scratch.logits",
  },
  sample: {
    formula: "token = argmax(logits)   temp = 0, ties → smallest index",
    src: "src/sample.ts argmax",
    primary: "scratch.logits",
  },
};

const $ = (id) => document.getElementById(id);

/** @type {{ x: number, y: number, w: number, h: number, tip: { title: string, index: string, value: string, note?: string } }[]} */
let hits = [];
/** @type {{ mx: number, my: number, clientX: number, clientY: number } | null} */
let lastMouse = null;

let scene = "decode";
let trace = null;
let tokTrace = null;
let sampleTrace = null;
let q8Trace = null;
let trapTrace = null;
let index = 0;
let playing = false;
let timer = 0;
/** @type {{ kind: "gemv", row: number } | { kind: "softmax", frame: number } | { kind: "merge", frame: number } | { kind: "dart", frame: number } | { kind: "roundf", j: number } | null} */
let into = null;

function fmt(v, digits = 4) {
  if (!Number.isFinite(v)) return String(v);
  const a = Math.abs(v);
  if (a !== 0 && (a >= 1000 || a < 0.001)) return v.toExponential(2);
  return v.toFixed(digits);
}

function maxAbs(a, b) {
  const n = Math.min(a.length, b.length);
  let m = 0;
  for (let i = 0; i < n; i++) m = Math.max(m, Math.abs((a[i] ?? 0) - (b[i] ?? 0)));
  return m;
}

function absMax(data, floor = 1e-6) {
  let m = floor;
  if (!data) return m;
  for (const v of data) m = Math.max(m, Math.abs(v));
  return m;
}

function isDecodeLike() {
  return scene === "decode" || scene === "traps";
}

function currentDecodeTrace() {
  return scene === "traps" ? trapTrace?.mutated : trace;
}

function healthyEvent() {
  if (scene !== "traps" || !trapTrace) return null;
  return trapTrace.healthy.events[index] ?? null;
}

function trapFlags() {
  return {
    skipQKNorm: $("trap-qk").checked,
    interleavedRope: $("trap-rope").checked,
    fakeHeadDim: $("trap-headdim").checked,
  };
}

function mathTrapOn() {
  return Boolean(trapTrace?.flags.skipQKNorm || trapTrace?.flags.interleavedRope);
}

function residualScale(pos) {
  let m = 1e-6;
  const tr = currentDecodeTrace();
  if (!tr) return m;
  for (const e of tr.events) {
    if (e.pos !== pos) continue;
    for (const name of ["scratch.x", "scratch.dx", "scratch.xn"]) {
      const t = e.tensors[name];
      if (t?.data) m = Math.max(m, absMax(t.data, 0));
    }
  }
  return m;
}

function escapeHtml(s) {
  return String(s).replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function addHit(x, y, w, h, tip) {
  hits.push({ x, y, w: Math.max(w, 3), h: Math.max(h, 3), tip });
}

function tipAt(mx, my) {
  for (let i = hits.length - 1; i >= 0; i--) {
    const h = hits[i];
    if (mx >= h.x && mx <= h.x + h.w && my >= h.y && my <= h.y + h.h) return h.tip;
  }
  return null;
}

function placeTip(clientX, clientY, tip) {
  const el = $("tip");
  if (!tip) {
    el.hidden = true;
    return;
  }
  el.hidden = false;
  const notes = (tip.note ?? "")
    .split("\n")
    .filter(Boolean)
    .map((line) => `<div class="tip-note">${escapeHtml(line)}</div>`)
    .join("");
  el.innerHTML = `
    <div class="tip-title">${escapeHtml(tip.title)}</div>
    <div class="tip-index">${escapeHtml(tip.index)}</div>
    <div class="tip-value">${escapeHtml(tip.value)}</div>
    ${notes}
  `;
  const pad = 12;
  const tw = el.offsetWidth;
  const th = el.offsetHeight;
  let left = clientX + 16;
  let top = clientY + 16;
  if (left + tw > window.innerWidth - pad) left = clientX - tw - 12;
  if (top + th > window.innerHeight - pad) top = clientY - th - 12;
  el.style.left = `${Math.max(pad, left)}px`;
  el.style.top = `${Math.max(pad, top)}px`;
}

function onCanvasMove(e) {
  const canvas = $("canvas");
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  lastMouse = { mx, my, clientX: e.clientX, clientY: e.clientY };
  const tip = tipAt(mx, my);
  canvas.style.cursor = tip ? "crosshair" : "default";
  placeTip(e.clientX, e.clientY, tip);
}

function hideTip() {
  lastMouse = null;
  const el = $("tip");
  if (el) el.hidden = true;
  const canvas = $("canvas");
  if (canvas) canvas.style.cursor = "default";
}

function refreshTip() {
  if (!lastMouse) return;
  const tip = tipAt(lastMouse.mx, lastMouse.my);
  $("canvas").style.cursor = tip ? "crosshair" : "default";
  placeTip(lastMouse.clientX, lastMouse.clientY, tip);
}

function cfgNow() {
  return (
    currentDecodeTrace()?.config ?? {
      headCount: 2,
      headCountKv: 1,
      keyLength: 8,
      embeddingLength: 32,
      vocabSize: 16,
    }
  );
}

function defaultHeatTip(title, shape, r, c, v, idx, missing) {
  const matrix = shape.length === 2;
  return {
    title,
    index: matrix ? `[${r}, ${c}]  cell ${idx}` : `[${c}]`,
    value: missing ? "no data (shape longer than buffer)" : fmt(v, 6),
    note: "red > 0 · blue < 0 · zero-centered",
  };
}

function tipVec(name, note) {
  return (_r, c, v, _idx, missing) => ({
    title: name,
    index: `${name}[${c}]`,
    value: missing ? "no data" : fmt(v, 6),
    note: note ?? "red > 0 · blue < 0 · zero-centered",
  });
}

function tipQkv(name) {
  const cfg = cfgNow();
  const nHead = name.includes(".k") || name.includes(".v") ? cfg.headCountKv : cfg.headCount;
  const d = cfg.keyLength;
  return (r, c, v, _idx, missing) => ({
    title: name,
    index: qkvIndex(name, r, c, nHead, d),
    value: missing ? "out of range — fake head_dim" : fmt(v, 6),
    note: `${name} is [n_head, head_dim], not hidden/n_heads (${cfg.embeddingLength}/${cfg.headCount} = ${cfg.embeddingLength / cfg.headCount})`,
  });
}

function tipGqa(kind, shape) {
  const cfg = cfgNow();
  const nHead = shape[0];
  const cols = shape[1];
  const nRep = cfg.headCount / cfg.headCountKv;
  if (kind === "attn") {
    return (r, c, v, _idx, missing) => ({
      title: "scratch.attn",
      index: qkvIndex("scratch.attn", r, c, nHead, cols),
      value: missing ? "no data" : fmt(v, 6),
      note: "attention output  then × Wo into residual",
    });
  }
  return (r, c, v, _idx, missing) => {
    const kv = Math.floor(r / nRep);
    return {
      title: kind === "probs" ? "GQA softmax probs" : "GQA scores  (q·k)/√d",
      index: gqaIndex(r, c, cols, kv),
      value: missing ? "no data" : fmt(v, 6),
      note:
        kind === "probs"
          ? `causal 0..${cols - 1}  query heads share KV head ${kv}`
          : `scale 1/√${cfg.keyLength}  causal 0..${cols - 1}  query head ${r} reads KV ${kv}`,
    };
  };
}

function tipLogit(winner) {
  return (i, v) => ({
    title: "scratch.logits",
    index: `t${i}`,
    value: fmt(v, 6),
    note: i === winner ? "argmax winner  temp = 0 greedy" : "tied lm_head: same memory as token_embd",
  });
}

function color(v, scale) {
  const t = Math.max(-1, Math.min(1, v / scale));
  if (t < 0) {
    const u = -t;
    return `rgb(${Math.round(255 - 155 * u)}, ${Math.round(255 - 80 * u)}, 255)`;
  }
  return `rgb(255, ${Math.round(255 - 185 * t)}, ${Math.round(255 - 185 * t)})`;
}

function activeEvents() {
  if (scene === "tokenize") return tokTrace?.events ?? [];
  if (scene === "sample") return sampleTrace?.events ?? [];
  if (scene === "q8") return q8Trace?.events ?? [];
  if (scene === "traps") return trapTrace?.mutated.events ?? [];
  return trace?.events ?? [];
}

function eventAt() {
  return activeEvents()[index];
}

function pipelineOps() {
  if (scene === "tokenize") return TOKENIZE_PIPELINE;
  if (scene === "sample") return SAMPLE_PIPELINE;
  if (scene === "q8") return Q8_PIPELINE;
  return PIPELINE;
}

function startIndex() {
  if (!isDecodeLike()) return 0;
  const tr = currentDecodeTrace();
  if (!tr) return 0;
  const pos = Math.max(0, tr.tokens.length - 1);
  const i = tr.events.findIndex((e) => e.pos === pos);
  return i < 0 ? 0 : i;
}

function isGoldenTokens() {
  const tr = currentDecodeTrace() ?? trace;
  return tr && tr.tokens.length === 2 && tr.tokens[0] === 3 && tr.tokens[1] === 7;
}

function canStepInto(ev) {
  if (!ev) return false;
  if (isDecodeLike()) return Boolean(ev.gemv) || ev.op === "gqa";
  if (scene === "tokenize") return ev.op === "merge" && (ev.merge?.frames?.length ?? 0) > 1;
  if (scene === "sample") return ev.op === "dart" && (ev.dart?.length ?? 0) > 1;
  if (scene === "q8") return ev.op === "roundf" && (ev.qs?.length ?? 0) > 1;
  return false;
}

function lmHeadLogits() {
  for (let i = trace.events.length - 1; i >= 0; i--) {
    const e = trace.events[i];
    if (e.op === "lm_head" && e.tensors["scratch.logits"]?.data) {
      return e.tensors["scratch.logits"].data;
    }
  }
  return null;
}

function sampleOpts() {
  const temp = Number($("temp").value) / 10;
  const topK = Number($("topk").value);
  const seed = Number($("seed").value);
  return { temp, topK, seed: Number.isInteger(seed) ? seed : 0 };
}

function fitCanvas(canvas) {
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.floor(rect.width));
  const h = Math.max(1, Math.floor(rect.height || canvas.height));
  canvas.width = Math.floor(w * dpr);
  canvas.height = Math.floor(h * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function drawHeatmap(ctx, x, y, w, h, data, shape, scale, title, opts) {
  ctx.fillStyle = "#8b939e";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, x, y - 6);
  const rows = shape.length === 2 ? shape[0] : 1;
  const cols = shape.length === 2 ? shape[1] : shape[0];
  const cw = w / cols;
  const rh = h / rows;
  const n = data?.length ?? 0;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const idx = r * cols + c;
      const bx = x + c * cw;
      const by = y + r * rh;
      const bw = Math.max(cw - 1, 1);
      const bh = Math.max(rh - 1, 1);
      const missing = idx >= n;
      const v = missing ? 0 : (data[idx] ?? 0);
      if (missing) {
        ctx.fillStyle = "#1a1f28";
        ctx.fillRect(bx, by, bw, bh);
        ctx.strokeStyle = "#e07070";
        ctx.beginPath();
        ctx.moveTo(bx, by);
        ctx.lineTo(bx + bw, by + bh);
        ctx.stroke();
      } else {
        ctx.fillStyle = color(v, scale);
        ctx.fillRect(bx, by, bw, bh);
      }
      const tip = opts?.tip?.(r, c, v, idx, missing) ?? defaultHeatTip(title, shape, r, c, v, idx, missing);
      addHit(bx, by, Math.max(cw, 3), Math.max(rh, 3), tip);
    }
  }
}

function drawBars(ctx, x, y, w, h, data, scale, winner, title, grey, opts) {
  ctx.fillStyle = "#8b939e";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, x, y - 6);
  const n = data.length;
  const gap = 2;
  const bw = (w - gap * (n - 1)) / n;
  const mid = y + h / 2;
  const labels = opts?.labels;
  ctx.strokeStyle = "#2a313c";
  ctx.beginPath();
  ctx.moveTo(x, mid);
  ctx.lineTo(x + w, mid);
  ctx.stroke();
  for (let i = 0; i < n; i++) {
    const v = data[i] ?? 0;
    const bh = (v / scale) * (h / 2);
    const dropped = grey?.[i];
    ctx.fillStyle = dropped ? "#3a424e" : i === winner ? "#3dcc8a" : v >= 0 ? "#e07070" : "#6b9fff";
    const bx = x + i * (bw + gap);
    if (bh >= 0) ctx.fillRect(bx, mid - bh, bw, bh);
    else ctx.fillRect(bx, mid, bw, -bh);
    if (i === winner) {
      ctx.strokeStyle = "#e0b040";
      ctx.strokeRect(bx - 0.5, y, bw + 1, h);
    }
    const label = labels?.[i];
    if (label) {
      ctx.fillStyle = i === winner ? "#3dcc8a" : "#8b939e";
      ctx.font = "10px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.textAlign = "center";
      ctx.fillText(label, bx + bw / 2, y + h + 11);
      ctx.textAlign = "left";
      ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    }
    const tip = opts?.tip?.(i, v) ?? {
      title,
      index: label ?? `[${i}]`,
      value: fmt(v, 6),
      note: dropped ? "dropped by top-k" : i === winner ? "highlighted winner" : "red > 0 · blue < 0",
    };
    addHit(bx, y, bw + gap, h + (label ? 12 : 0), tip);
  }
}

function pairAt(q, hd, dim, i, pairing) {
  if (pairing === "interleaved") {
    return [q[hd * dim + 2 * i] ?? 0, q[hd * dim + 2 * i + 1] ?? 0];
  }
  const half = dim / 2;
  return [q[hd * dim + i] ?? 0, q[hd * dim + i + half] ?? 0];
}

function drawPairing(ctx, cx, cy, R, m, q, heads, dim, pairing, stroke, fill, radius) {
  const nPairs = dim / 2;
  for (let hd = 0; hd < heads; hd++) {
    ctx.strokeStyle = Array.isArray(stroke) ? stroke[hd % stroke.length] : stroke;
    ctx.fillStyle = Array.isArray(fill) ? fill[hd % fill.length] : fill;
    for (let i = 0; i < nPairs; i++) {
      const [a, b] = pairAt(q, hd, dim, i, pairing);
      const px = cx + (a / m) * R;
      const py = cy - (b / m) * R;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(px, py);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(px, py, radius, 0, Math.PI * 2);
      ctx.fill();
      addHit(px - 8, py - 8, 16, 16, {
        title: `RoPE ${pairing}`,
        index: `head ${hd}  pair ${i}`,
        value: `(${fmt(a, 4)}, ${fmt(b, 4)})`,
        note:
          pairing === "interleaved"
            ? `pair dims (${2 * i}, ${2 * i + 1})`
            : `NeoX pair dims (${i}, ${i + dim / 2})`,
      });
    }
  }
}

function drawPairs(ctx, x, y, w, h, q, heads, dim, title, opts = {}) {
  ctx.fillStyle = "#8b939e";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(title, x, y - 6);
  const pal = ["#e0b040", "#6b9fff"];
  let m = 1e-6;
  for (const v of q) m = Math.max(m, Math.abs(v));
  const cx = x + w / 2;
  const cy = y + h / 2;
  const R = Math.min(w, h) * 0.42;
  ctx.strokeStyle = "#2a313c";
  ctx.beginPath();
  ctx.arc(cx, cy, R, 0, Math.PI * 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(cx - R, cy);
  ctx.lineTo(cx + R, cy);
  ctx.moveTo(cx, cy - R);
  ctx.lineTo(cx, cy + R);
  ctx.stroke();
  const pairing = opts.pairing ?? "neox";
  if (opts.overlay) {
    drawPairing(ctx, cx, cy, R, m, q, heads, dim, opts.overlay, "#5a6573", "#5a6573", 2);
  }
  drawPairing(ctx, cx, cy, R, m, q, heads, dim, pairing, pal, pal, 3);
}

function argmaxArr(data) {
  let m = -Infinity;
  let idx = 0;
  for (let i = 0; i < data.length; i++) {
    const v = data[i] ?? 0;
    if (v > m) {
      m = v;
      idx = i;
    }
  }
  return idx;
}

function drawSideBySideBars(ctx, pad, innerW, innerH, a, b, titleA, titleB, optsA, optsB) {
  const scale = Math.max(absMax(a), absMax(b), 1e-6);
  const gap = 18;
  const h = (innerH - gap) / 2;
  drawBars(ctx, pad, pad + 8, innerW, h - 8, a, scale, argmaxArr(a), titleA, undefined, optsA);
  drawBars(ctx, pad, pad + 8 + h + gap, innerW, h - 8, b, scale, argmaxArr(b), titleB, undefined, optsB);
}

function drawSideBySideHeat(ctx, pad, innerW, innerH, a, b, titleA, titleB, scale, optsA, optsB) {
  const sc = scale ?? Math.max(absMax(a.data), absMax(b.data), 1e-6);
  const gap = 16;
  const w = (innerW - gap) / 2;
  drawHeatmap(ctx, pad, pad + 8, w, innerH - 8, a.data, a.shape, sc, titleA, optsA);
  drawHeatmap(ctx, pad + w + gap, pad + 8, w, innerH - 8, b.data, b.shape, sc, titleB, optsB);
}

function drawGemvInto(ctx, pad, innerW, innerH, gemv, row, op) {
  const { rows, cols, A, x, y } = gemv;
  const headDim = cfgNow().keyLength;
  const titleH = 18;
  const yH = 36;
  const xH = 36;
  const gap = 18;
  const gridH = innerH - titleH - yH - xH - gap * 2;
  const aScale = absMax(A);
  const xScale = absMax(x);
  const yScale = absMax(y);
  drawHeatmap(
    ctx,
    pad,
    pad + titleH,
    innerW,
    gridH,
    A,
    [rows, cols],
    aScale,
    `${gemvWeightName(op)}  [${rows}, ${cols}]  row ${row}   y[r] = Σ_c A[r,c] x[c]`,
    {
      tip: (r, c, v) => {
        const xv = x[c] ?? 0;
        return {
          title: gemvWeightName(op),
          index: `A[${r}, ${c}]`,
          value: fmt(v, 6),
          note: `× x[${c}] ${fmt(xv, 6)}  contrib ${fmt(v * xv, 6)}\n→ ${gemvYLabel(op, r, headDim)}${r === row ? "  (current row)" : ""}`,
        };
      },
    },
  );
  const rh = gridH / rows;
  ctx.strokeStyle = "#e0b040";
  ctx.lineWidth = 2;
  ctx.strokeRect(pad, pad + titleH + row * rh, innerW, Math.max(rh, 2));
  ctx.lineWidth = 1;
  drawHeatmap(ctx, pad, pad + titleH + gridH + gap, innerW, xH, x, [cols], xScale, gemvXName(op), {
    tip: (_r, c, v) => ({
      title: gemvXName(op),
      index: `[${c}]`,
      value: fmt(v, 6),
      note: `hidden dim ${c}/${cols - 1}  dotted with A row ${row}`,
    }),
  });
  const partial = new Float32Array(rows);
  for (let r = 0; r <= row; r++) {
    let sum = 0;
    const off = r * cols;
    for (let c = 0; c < cols; c++) sum += (A[off + c] ?? 0) * (x[c] ?? 0);
    partial[r] = Math.fround(sum);
  }
  drawHeatmap(
    ctx,
    pad,
    pad + titleH + gridH + gap + xH + gap,
    innerW,
    yH,
    partial,
    [rows],
    yScale,
    `y  rows 0..${row} of ${rows - 1}   y[${row}] = ${fmt(partial[row] ?? 0, 6)}`,
    {
      tip: (_r, c, v) => ({
        title: "y  GEMV output",
        index: gemvYLabel(op, c, headDim),
        value: c > row ? "not yet (later rows)" : fmt(v, 6),
        note: c === row ? "current output row" : c < row ? "already computed" : "step into to fill this row",
      }),
    },
  );
}

function drawSoftmaxInto(ctx, pad, innerW, innerH, ev, frame) {
  const scores = ev.tensors["scores"];
  const [nHead, seq] = scores.shape;
  const frames = softmaxFrames(scores.data, nHead, seq);
  const cur = frames[frame];
  const labels = {
    raw: "raw scores (q·k)/√d",
    shift: "subtract per-head max",
    exp: "exp(shifted)",
    probs: "divide by sum → softmax",
  };
  const scale = cur.name === "probs" ? 1 : Math.max(absMax(cur.data), 1e-6);
  drawHeatmap(
    ctx,
    pad,
    pad + 8,
    innerW,
    innerH * 0.45,
    cur.data,
    scores.shape,
    scale,
    `${labels[cur.name]}  frame ${frame + 1}/4  ${JSON.stringify(scores.shape)}`,
    { tip: tipGqa(cur.name === "probs" ? "probs" : "scores", scores.shape) },
  );
  drawBars(
    ctx,
    pad,
    pad + innerH * 0.58,
    innerW,
    innerH * 0.38,
    cur.data,
    scale,
    -1,
    "flattened heads × pos",
    undefined,
    {
      tip: (i, v) => {
        const seq = scores.shape[1];
        const head = Math.floor(i / seq);
        const pos = i % seq;
        return {
          title: labels[cur.name],
          index: gqaIndex(head, pos, seq, Math.floor(head / (cfgNow().headCount / cfgNow().headCountKv))),
          value: fmt(v, 6),
        };
      },
    },
  );
}

function drawChips(ctx, x, y, w, items, pick) {
  ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace";
  let cx = x;
  let cy = y;
  const h = 22;
  for (let i = 0; i < items.length; i++) {
    const label = items[i];
    const tw = ctx.measureText(label).width + 12;
    if (cx + tw > x + w) {
      cx = x;
      cy += h + 6;
    }
    ctx.fillStyle = i === pick?.left || i === pick?.right ? "#3a2e10" : "#212833";
    ctx.strokeStyle = i === pick?.left || i === pick?.right ? "#e0b040" : "#2a313c";
    ctx.fillRect(cx, cy, tw, h);
    ctx.strokeRect(cx, cy, tw, h);
    ctx.fillStyle = "#d7dbe3";
    ctx.textBaseline = "middle";
    ctx.fillText(label, cx + 6, cy + h / 2);
    ctx.textBaseline = "alphabetic";
    cx += tw + 6;
  }
  return cy + h - y;
}

function hexBytes(bytes) {
  return [...bytes].map((b) => b.toString(16).padStart(2, "0")).join(" ");
}

function drawTokenize(ctx, pad, innerW, innerH, ev) {
  ctx.fillStyle = "#8b939e";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";

  if (ev.op === "chatml" && ev.chatml) {
    ctx.fillText("applyChatTemplate →", pad, pad);
    wrapText(ctx, ev.chatml.wrapped, pad, pad + 22, innerW, innerH - 22);
    return;
  }
  if (ev.op === "codepoints" && ev.codepoints) {
    const labels = ev.codepoints.map((c) => `${c.ch === " " ? "·" : c.ch} U+${c.cp.toString(16).toUpperCase()}`);
    ctx.fillText("code points", pad, pad);
    drawChips(ctx, pad, pad + 16, innerW, labels, null);
    return;
  }
  if (ev.op === "specials" && ev.fragments) {
    ctx.fillText("special-token partition  CONTROL / USER_DEFINED stay whole", pad, pad);
    const labels = ev.fragments.map((f) => (f.kind === "token" ? `${f.text}  #${f.id}` : JSON.stringify(f.text)));
    drawChips(ctx, pad, pad + 16, innerW, labels, null);
    return;
  }
  if (ev.op === "split" && ev.spans) {
    ctx.fillText(`qwen2 split  ${QWEN2_SPLIT_PATTERN}`, pad, pad);
    const labels = ev.spans.map((s) => JSON.stringify(s.text));
    drawChips(ctx, pad, pad + 28, innerW, labels, null);
    if (ev.spans.some((s) => s.digitSplit)) {
      ctx.fillStyle = "#e0b040";
      ctx.fillText(`"t3" is two tokens: letter run, then \\p{N}`, pad, pad + innerH - 8);
    }
    return;
  }
  if (ev.op === "bytes" && ev.bytes) {
    ctx.fillText("GPT-2 byte map  each UTF-8 byte → BPE alphabet char", pad, pad);
    let y = pad + 20;
    ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (const row of ev.bytes) {
      const bits = row.mapped.map((m) => `${m.byte.toString(16).padStart(2, "0")}→${m.ch === "Ġ" ? "Ġ" : m.ch}`).join("  ");
      ctx.fillStyle = "#d7dbe3";
      ctx.fillText(`${JSON.stringify(row.piece)}  ${bits}`, pad, y);
      y += 18;
      if (y > pad + innerH) break;
    }
    return;
  }
  if (ev.op === "merge" && ev.merge) {
    const frames = ev.merge.frames;
    const fi = into?.kind === "merge" ? into.frame : frames.length - 1;
    const frame = frames[Math.max(0, Math.min(fi, frames.length - 1))];
    ctx.fillText(
      `BPE ${JSON.stringify(ev.merge.piece)}  frame ${fi + 1}/${frames.length}` +
        (frame?.pick ? `  rank ${frame.pick.rank} → ${JSON.stringify(frame.pick.merged)}` : "  done"),
      pad,
      pad,
    );
    drawChips(ctx, pad, pad + 20, innerW, frame?.symbols ?? [], frame?.pick);
    return;
  }
  if (ev.op === "ids" && ev.ids) {
    ctx.fillText(`ids  add_bos = false`, pad, pad);
    drawChips(
      ctx,
      pad,
      pad + 20,
      innerW,
      ev.ids.map((t) => `${t.id}:${t.text}`),
      null,
    );
    return;
  }
  if (ev.op === "decode" && ev.decode) {
    ctx.fillText("tokenBytes → Utf8TokenDecoder", pad, pad);
    let y = pad + 22;
    ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (const row of ev.decode) {
      const piece = row.piece.length === 0 ? "∅ empty piece" : JSON.stringify(row.piece);
      ctx.fillStyle = row.piece.length === 0 ? "#e07070" : "#d7dbe3";
      ctx.fillText(`#${row.id}  [${row.bytes.map((b) => b.toString(16).padStart(2, "0")).join(" ")}]  ${piece}`, pad, y);
      y += 18;
      if (y > pad + innerH) break;
    }
  }
}

function wrapText(ctx, text, x, y, maxW, maxH) {
  ctx.fillStyle = "#d7dbe3";
  ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace";
  const shown = text.replaceAll("\n", "\\n");
  const words = shown.split(" ");
  let line = "";
  let cy = y;
  for (const word of words) {
    const next = line ? `${line} ${word}` : word;
    if (ctx.measureText(next).width > maxW && line) {
      ctx.fillText(line, x, cy);
      cy += 18;
      line = word;
      if (cy > y + maxH) return;
    } else line = next;
  }
  if (line) ctx.fillText(line, x, cy);
}

function drawSample(ctx, pad, innerW, innerH, ev) {
  const data = ev.logits ?? ev.scaled ?? ev.probs ?? [];
  const scale = Math.max(absMax(data), 1e-6);
  const winner = ev.winner ?? -1;
  const labels = data.map((_, i) => `t${i}`);
  if (ev.op === "dart") {
    const cdf = ev.cdf ?? [];
    const cdfLabels = cdf.map((_, i) => `t${i}`);
    drawBars(ctx, pad, pad + 8, innerW, innerH * 0.45, cdf, Math.max(absMax(cdf), 1), winner, `CDF  u = ${(ev.u ?? 0).toFixed(10)}`, undefined, {
      labels: cdfLabels,
      tip: (i, v) => ({
        title: "inverse-CDF dart",
        index: `t${i}`,
        value: fmt(v, 6),
        note: `accumulate until ≥ u = ${(ev.u ?? 0).toFixed(10)}`,
      }),
    });
    const uY = pad + 8 + innerH * 0.45 * (1 - (ev.u ?? 0));
    ctx.strokeStyle = "#e0b040";
    ctx.beginPath();
    ctx.moveTo(pad, pad + 8 + innerH * 0.45 / 2);
    ctx.stroke();
    const fi = into?.kind === "dart" ? into.frame : (ev.dart?.length ?? 1) - 1;
    const d = ev.dart?.[fi];
    ctx.fillStyle = "#8b939e";
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(
      d ? `accumulate to id ${d.i}  acc = ${fmt(d.acc, 6)}${d.landed ? "  land" : ""}` : "",
      pad,
      pad + innerH * 0.52,
    );
    drawBars(ctx, pad, pad + innerH * 0.58, innerW, innerH * 0.38, ev.probs ?? [], 1, d?.landed ? d.i : winner, "probs", ev.grey, {
      labels,
      tip: tipLogit(d?.landed ? d.i : winner),
    });
    void uY;
    return;
  }
  const title =
    ev.op === "logits"
      ? "scratch.logits  [16]"
      : ev.op === "scale"
        ? "logits / temp"
        : ev.op === "softmax"
          ? "softmax"
          : ev.op === "topk"
            ? "top-k  grey = dropped"
            : "sampled";
  drawBars(ctx, pad, pad + 8, innerW, innerH - 8, data, scale, winner, title, ev.grey, { labels, tip: tipLogit(winner) });
}

function drawQ8(ctx, pad, innerW, innerH, ev) {
  if (ev.op === "packed" && ev.packed) {
    ctx.fillStyle = "#8b939e";
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(`34 bytes  scale f16 0x${(ev.dBits ?? 0).toString(16)}  then 32 × int8`, pad, pad);
    ctx.fillStyle = "#d7dbe3";
    ctx.font = "13px ui-monospace, SFMono-Regular, Menlo, monospace";
    wrapText(ctx, hexBytes(ev.packed), pad, pad + 24, innerW, innerH - 24);
    return;
  }
  if (ev.op === "roundf" && ev.qs) {
    const j = into?.kind === "roundf" ? into.j : ev.qs.length - 1;
    const x = ev.x ?? [];
    drawBars(ctx, pad, pad + 8, innerW, innerH * 0.42, ev.qs, Math.max(absMax(ev.qs), 1), j, `qs  roundf  highlighting j=${j}`);
    ctx.fillStyle = "#8b939e";
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(
      `x[${j}] = ${fmt(x[j] ?? 0, 6)}  / d=${fmt(ev.d ?? 0, 6)}  → qs=${ev.qs[j]}`,
      pad,
      pad + innerH * 0.55,
    );
    if (x.length) drawBars(ctx, pad, pad + innerH * 0.62, innerW, innerH * 0.32, x, absMax(x), j, "x (floats)");
    return;
  }
  const data = ev.err ?? ev.y ?? ev.x ?? ev.qs ?? [];
  const winner = ev.op === "error" ? -1 : -1;
  const title =
    ev.op === "dequant"
      ? `y = qs * d   d = ${fmt(ev.d ?? 0, 6)}`
      : ev.op === "error"
        ? "x − y  residual"
        : ev.op === "amax"
          ? `x  amax = ${fmt(ev.amax ?? 0, 6)}`
          : ev.op === "scale"
            ? `d = amax/127 stored f16  0x${(ev.dBits ?? 0).toString(16)}`
            : ev.op === "reconstruct"
              ? "reconstructed y"
              : "x";
  drawBars(ctx, pad, pad + 8, innerW, innerH - 8, data, Math.max(absMax(data), 1e-6), winner, title);
}

function drawStage(ev) {
  const canvas = $("canvas");
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  hits = [];
  const pad = 28;
  const innerW = w - pad * 2;
  const innerH = h - pad * 2;

  if (scene === "tokenize") {
    drawTokenize(ctx, pad, innerW, innerH, ev);
    return;
  }
  if (scene === "sample") {
    drawSample(ctx, pad, innerW, innerH, ev);
    return;
  }
  if (scene === "q8") {
    drawQ8(ctx, pad, innerW, innerH, ev);
    return;
  }

  const scaleX = residualScale(ev.pos);

  if (into?.kind === "gemv" && ev.gemv) {
    drawGemvInto(ctx, pad, innerW, innerH, ev.gemv, into.row, ev.op);
    return;
  }
  if (into?.kind === "softmax" && ev.op === "gqa") {
    drawSoftmaxInto(ctx, pad, innerW, innerH, ev, into.frame);
    return;
  }

  if (scene === "traps" && trapTrace && drawTrapStage(ctx, pad, innerW, innerH, ev)) return;

  const tensor = (name) => ev.tensors[name];

  if (ev.op === "embed") {
    const t = tensor("scratch.x");
    drawHeatmap(ctx, pad, pad + 8, innerW, innerH - 8, t.data, t.shape, absMax(t.data), `${t.name} ${JSON.stringify(t.shape)}`, {
      tip: tipVec("scratch.x", `copyWeightRow token_embd[t${ev.token}]  residual starts here`),
    });
    return;
  }

  if (ev.op === "gemv_q" || ev.op === "gemv_k" || ev.op === "gemv_v") {
    const t = tensor(OP_INFO[ev.op].primary);
    drawHeatmap(ctx, pad, pad + 8, innerW, innerH - 8, t.data, t.shape, absMax(t.data), `${t.name} ${JSON.stringify(t.shape)}`, {
      tip: tipQkv(t.name),
    });
    return;
  }

  if (ev.op === "rms_attn" || ev.op === "rms_ffn" || ev.op === "rms_out") {
    const a = tensor("scratch.x");
    const b = tensor("scratch.xn");
    const sc = Math.max(absMax(a.data), absMax(b.data));
    drawHeatmap(ctx, pad, pad + 8, innerW, (innerH - 24) / 2, a.data, a.shape, sc, "scratch.x before", {
      tip: tipVec("scratch.x", "residual before RMSNorm"),
    });
    drawHeatmap(
      ctx,
      pad,
      pad + 24 + (innerH - 24) / 2,
      innerW,
      (innerH - 24) / 2,
      b.data,
      b.shape,
      sc,
      "scratch.xn after RMSNorm",
      { tip: tipVec("scratch.xn", "RMSNorm output  last dim is hidden, not head_dim") },
    );
    return;
  }

  if (ev.op === "qk_norm") {
    const q = tensor("scratch.q");
    const k = tensor("scratch.k");
    drawHeatmap(ctx, pad, pad + 8, innerW, innerH * 0.55, q.data, q.shape, absMax(q.data), "scratch.q  [2, 8] after per-head RMS", {
      tip: tipQkv("scratch.q"),
    });
    drawHeatmap(ctx, pad, pad + innerH * 0.7, innerW, innerH * 0.22, k.data, k.shape, absMax(k.data), "scratch.k  [1, 8]", {
      tip: tipQkv("scratch.k"),
    });
    return;
  }

  if (ev.op === "rope") {
    const q = tensor("scratch.q");
    drawPairs(ctx, pad, pad + 8, innerW, innerH - 8, q.data, q.shape[0], q.shape[1], "NeoX pairs (i, i+d/2) per head");
    return;
  }

  if (ev.op === "kv_write") {
    const k = tensor("scratch.k");
    const v = tensor("scratch.v");
    const nCtx = currentDecodeTrace().config.contextLength;
    const slotW = Math.min(28, innerW / nCtx - 4);
    ctx.fillStyle = "#8b939e";
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(`KV slots 0..${nCtx - 1}  write pos ${ev.pos}`, pad, pad);
    for (let i = 0; i < nCtx; i++) {
      const sx = pad + i * (slotW + 4);
      ctx.fillStyle = i === ev.pos ? "#e0b040" : i < ev.pos ? "#5a6573" : "#2a313c";
      ctx.fillRect(sx, pad + 12, slotW, 16);
      addHit(sx, pad + 12, slotW, 16, {
        title: "KV cache slot",
        index: `pos ${i}/${nCtx - 1}`,
        value: i === ev.pos ? "writing now" : i < ev.pos ? "filled" : "empty",
        note: "offset = ((layer · nKv + h) · nCtx + pos) · d",
      });
    }
    drawHeatmap(ctx, pad, pad + 56, innerW, (innerH - 70) / 2, k.data, k.shape, absMax(k.data), "scratch.k written", {
      tip: tipQkv("scratch.k"),
    });
    drawHeatmap(
      ctx,
      pad,
      pad + 72 + (innerH - 70) / 2,
      innerW,
      (innerH - 70) / 2,
      v.data,
      v.shape,
      absMax(v.data),
      "scratch.v written",
      { tip: tipQkv("scratch.v") },
    );
    return;
  }

  if (ev.op === "gqa") {
    const scores = tensor("scores");
    const probs = tensor("probs");
    const sc = Math.max(absMax(scores.data), 1e-6);
    drawHeatmap(
      ctx,
      pad,
      pad + 8,
      innerW,
      innerH * 0.28,
      scores.data,
      scores.shape,
      sc,
      `scores ${JSON.stringify(scores.shape)}  (causal 0..${ev.pos})`,
      { tip: tipGqa("scores", scores.shape) },
    );
    drawHeatmap(ctx, pad, pad + innerH * 0.4, innerW, innerH * 0.28, probs.data, probs.shape, 1, "probs after softmax", {
      tip: tipGqa("probs", probs.shape),
    });
    const attn = tensor("scratch.attn");
    drawHeatmap(ctx, pad, pad + innerH * 0.76, innerW, innerH * 0.18, attn.data, attn.shape, absMax(attn.data), "scratch.attn", {
      tip: tipGqa("attn", attn.shape),
    });
    return;
  }

  if (ev.op === "residual_attn" || ev.op === "swiglu") {
    const x = tensor("scratch.x");
    const dx = tensor("scratch.dx");
    const pre = x.data.map((v, i) => v - (dx.data[i] ?? 0));
    const row = (innerH - 36) / 3;
    drawHeatmap(ctx, pad, pad + 8, innerW, row, pre, x.shape, scaleX, "x before add", {
      tip: tipVec("scratch.x", "residual before skip add"),
    });
    drawHeatmap(ctx, pad, pad + 20 + row, innerW, row, dx.data, dx.shape, scaleX, "scratch.dx  (same scale)", {
      tip: tipVec("scratch.dx", "delta from attn@Wo or SwiGLU — most of x survives"),
    });
    drawHeatmap(ctx, pad, pad + 32 + row * 2, innerW, row, x.data, x.shape, scaleX, "scratch.x after residual", {
      tip: tipVec("scratch.x", "after skip: x ← x + dx"),
    });
    return;
  }

  if (ev.op === "lm_head" || ev.op === "sample") {
    const t = tensor("scratch.logits");
    const winner = t.argmax ?? 0;
    const labels = t.data.map((_, i) => `t${i}`);
    drawBars(ctx, pad, pad + 8, innerW, innerH - 22, t.data, absMax(t.data), winner, "scratch.logits  [16]", undefined, {
      labels,
      tip: tipLogit(winner),
    });
    return;
  }

  const first = Object.values(ev.tensors)[0];
  if (first?.data) {
    drawHeatmap(ctx, pad, pad + 8, innerW, innerH - 8, first.data, first.shape, absMax(first.data), first.name);
  }
}

function drawTrapStage(ctx, pad, innerW, innerH, ev) {
  const healthy = healthyEvent();
  const pairing = trapTrace.flags.interleavedRope ? "interleaved" : "neox";
  const overlay = pairing === "neox" ? "interleaved" : "neox";

  if (ev.op === "rope") {
    const q = ev.tensors["scratch.q"];
    drawPairs(
      ctx,
      pad,
      pad + 8,
      innerW,
      innerH - 28,
      q.data,
      q.shape[0],
      q.shape[1],
      `${pairing} pairs  grey = ${overlay}  pos ${ev.pos}`,
      { pairing, overlay },
    );
    ctx.fillStyle = "#8b939e";
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(
      ev.pos === 0
        ? "pos = 0: RoPE is identity for both pairings — this is why the golden fixture is step 2"
        : `pos = 1: interleaved L∞ ${trapTrace.pos1RopeDiff.toExponential(2)} vs NeoX  (pos = 0 was ${trapTrace.pos0RopeDiff === 0 ? "0" : trapTrace.pos0RopeDiff.toExponential(2)})`,
      pad,
      pad + innerH - 4,
    );
    return true;
  }

  if (ev.op === "qk_norm" && healthy && (trapTrace.flags.skipQKNorm || trapTrace.flags.fakeHeadDim)) {
    drawSideBySideHeat(
      ctx,
      pad,
      innerW,
      innerH,
      healthy.tensors["scratch.q"],
      ev.tensors["scratch.q"],
      `healthy scratch.q ${JSON.stringify(healthy.tensors["scratch.q"].shape)}`,
      `${trapTrace.flags.skipQKNorm ? "skipped RMS" : "fake shape"} ${JSON.stringify(ev.tensors["scratch.q"].shape)}`,
      undefined,
      { tip: tipQkv("scratch.q") },
      { tip: tipQkv("scratch.q") },
    );
    return true;
  }

  if ((ev.op === "gemv_q" || ev.op === "gemv_k" || ev.op === "gemv_v") && trapTrace.flags.fakeHeadDim && healthy) {
    const name = `scratch.${ev.op.slice(-1)}`;
    drawSideBySideHeat(
      ctx,
      pad,
      innerW,
      innerH,
      healthy.tensors[name],
      ev.tensors[name],
      `healthy ${name} ${JSON.stringify(healthy.tensors[name].shape)}`,
      `fake head_dim ${JSON.stringify(ev.tensors[name].shape)}  ${ev.tensors[name].data.length} cells`,
      undefined,
      { tip: tipQkv(name) },
      { tip: tipQkv(name) },
    );
    return true;
  }

  if (ev.op === "gqa" && healthy && mathTrapOn()) {
    const hs = healthy.tensors["scores"];
    const ms = ev.tensors["scores"];
    const hp = healthy.tensors["probs"];
    const mp = ev.tensors["probs"];
    const sc = Math.max(absMax(hs.data), absMax(ms.data), 1e-6);
    const gap = 14;
    const colW = (innerW - gap) / 2;
    const rowH = (innerH - 24) / 2;
    drawHeatmap(ctx, pad, pad + 8, colW, rowH - 8, hs.data, hs.shape, sc, `healthy scores ${JSON.stringify(hs.shape)}`, {
      tip: tipGqa("scores", hs.shape),
    });
    drawHeatmap(ctx, pad + colW + gap, pad + 8, colW, rowH - 8, ms.data, ms.shape, sc, `mutated scores ${JSON.stringify(ms.shape)}`, {
      tip: tipGqa("scores", ms.shape),
    });
    drawHeatmap(ctx, pad, pad + 16 + rowH, colW, rowH - 8, hp.data, hp.shape, 1, "healthy probs", { tip: tipGqa("probs", hp.shape) });
    drawHeatmap(ctx, pad + colW + gap, pad + 16 + rowH, colW, rowH - 8, mp.data, mp.shape, 1, "mutated probs", {
      tip: tipGqa("probs", mp.shape),
    });
    return true;
  }

  if ((ev.op === "lm_head" || ev.op === "sample") && healthy && mathTrapOn()) {
    const a = healthy.tensors["scratch.logits"].data;
    const b = ev.tensors["scratch.logits"].data;
    const labels = a.map((_, i) => `t${i}`);
    drawSideBySideBars(
      ctx,
      pad,
      innerW,
      innerH,
      a,
      b,
      `healthy logits  argmax t${argmaxArr(a)}`,
      `mutated logits  argmax t${argmaxArr(b)}  L∞ ${trapTrace.logitsDiff.toExponential(2)}`,
      { labels, tip: tipLogit(argmaxArr(a)) },
      { labels: b.map((_, i) => `t${i}`), tip: tipLogit(argmaxArr(b)) },
    );
    return true;
  }

  return false;
}

function drawSpark() {
  const canvas = $("spark");
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const tr = currentDecodeTrace();
  if (!isDecodeLike() || !tr) return;
  const pts = [];
  for (const e of tr.events) {
    const x = e.tensors["scratch.x"];
    if (x) pts.push({ t: e.t, rms: x.rms });
  }
  if (pts.length === 0) return;
  const max = Math.max(...pts.map((p) => p.rms), 1e-6);
  const denom = Math.max(pts.length - 1, 1);
  ctx.strokeStyle = "#e0b040";
  ctx.beginPath();
  pts.forEach((p, i) => {
    const x = (i / denom) * (w - 8) + 4;
    const y = h - 6 - (p.rms / max) * (h - 12);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();
  let cur = pts[0];
  for (const p of pts) {
    if (p.t <= index) cur = p;
  }
  const i = pts.indexOf(cur);
  const x = (i / denom) * (w - 8) + 4;
  const y = h - 6 - (cur.rms / max) * (h - 12);
  ctx.fillStyle = "#e0b040";
  ctx.beginPath();
  ctx.arc(x, y, 3, 0, Math.PI * 2);
  ctx.fill();
}

function explainHtml(ev) {
  const ex = stepExplain({
    scene,
    op: ev.op,
    into,
    token: ev.token,
    pos: ev.pos,
    gemvRows: ev.gemv?.rows,
    headDim: cfgNow().keyLength,
  });
  const paras = ex.paragraphs.map((p) => `<p>${escapeHtml(p)}</p>`).join("");
  const intoCls = ex.intoActive ? "into active" : "into";
  const intoBlock = ex.into ? `<p class="${intoCls}">${escapeHtml(ex.into)}</p>` : "";
  const info = isDecodeLike() ? OP_INFO[ev.op] : null;
  const formula = info?.formula ? `<p class="formula">${escapeHtml(info.formula)}</p>` : "";
  const src = info?.src ? `<p class="src">${escapeHtml(info.src)}</p>` : "";
  return `<p class="headline">${escapeHtml(ex.headline)}</p><div class="explain">${paras}${intoBlock}</div>${formula}${src}`;
}

function renderNumbers(ev) {
  if (!isDecodeLike()) {
    const rows = [["formula", ev.note ?? ""], ["src", srcFor(ev)]];
    if (scene === "tokenize" && ev.op === "ids") {
      rows.push(["ids", (ev.ids ?? []).map((t) => t.id).join(", ")]);
      rows.push(["add_bos", String(tokTrace.addBos)]);
    }
    if (scene === "sample") {
      rows.push(["temp", String(sampleTrace.temp)]);
      rows.push(["top-k", String(sampleTrace.topK)]);
      rows.push(["seed", String(sampleTrace.seed)]);
      if (sampleTrace.u !== undefined) rows.push(["u", sampleTrace.u.toFixed(10)]);
      rows.push(["greedy", `t${sampleTrace.greedyId}`]);
      rows.push(["sampled", `t${sampleTrace.sampledId}`]);
    }
    if (scene === "q8" && ev.d !== undefined) rows.push(["d", fmt(ev.d, 6)]);
    if (into?.kind === "merge") rows.push(["into", `merge frame ${into.frame + 1}`]);
    if (into?.kind === "dart") rows.push(["into", `dart ${into.frame + 1}`]);
    if (into?.kind === "roundf") rows.push(["into", `qs[${into.j}]`]);
    $("numbers").innerHTML = `
      <h2>${ev.op}</h2>
      ${explainHtml(ev)}
      <dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(v)}</dd>`).join("")}</dl>
      <p class="note">hover a cell — name, index, value</p>
    `;
    return;
  }

  const info = OP_INFO[ev.op] ?? { formula: "", src: "", primary: Object.keys(ev.tensors)[0] };
  const primary = ev.tensors[info.primary] ?? Object.values(ev.tensors)[0];
  const rows = [
    ["shape", primary ? JSON.stringify(primary.shape) : ""],
    ["min / max", primary ? `${fmt(primary.min)} / ${fmt(primary.max)}` : ""],
    ["mean", primary ? fmt(primary.mean) : ""],
    ["rms", primary ? fmt(primary.rms) : ""],
    ["argmax", primary?.argmax ?? ""],
  ];
  if (primary?.hash) rows.splice(5, 0, ["hash", primary.hash]);
  if (into?.kind === "gemv" && ev.gemv) {
    const g = ev.gemv;
    let sum = 0;
    const off = into.row * g.cols;
    for (let c = 0; c < g.cols; c++) sum += (g.A[off + c] ?? 0) * (g.x[c] ?? 0);
    sum = Math.fround(sum);
    rows.push(["into", `GEMV row ${into.row} / ${g.rows - 1}`]);
    rows.push(["y[row]", fmt(sum, 6)]);
  }
  if (into?.kind === "softmax") {
    rows.push(["into", `softmax ${["raw", "shift", "exp", "probs"][into.frame]}  ${into.frame + 1}/4`]);
  }
  if (scene === "traps" && trapTrace) {
    rows.push(["pos=0 RoPE", `interleaved L∞ ${trapTrace.pos0RopeDiff === 0 ? "0" : fmt(trapTrace.pos0RopeDiff, 6)}`]);
    rows.push(["pos=1 RoPE", `interleaved L∞ ${fmt(trapTrace.pos1RopeDiff, 6)}`]);
    rows.push(["mutated L∞", trapTrace.logitsDiff === 0 ? "0" : fmt(trapTrace.logitsDiff, 6)]);
    if (trapTrace.flags.fakeHeadDim) {
      rows.push(["head_dim", `${trapTrace.trueHeadDim} → fake ${trapTrace.fakeHeadDim}`]);
      rows.push(["Q shape", `${JSON.stringify(trapTrace.qHealthyShape)} → ${JSON.stringify(trapTrace.qMutatedShape)}`]);
    }
  }

  let extra = "";
  if (ev.op === "lm_head" || ev.op === "sample") {
    const data = ev.tensors["scratch.logits"]?.data ?? [];
    const win = ev.tensors["scratch.logits"]?.argmax ?? 0;
    extra = `<table id="logit-table"><thead><tr><th>id</th><th>logit</th></tr></thead><tbody>${data
      .map(
        (v, i) =>
          `<tr class="${i === win ? "winner" : ""}"><td>t${i}</td><td>${fmt(v, 6)}</td></tr>`,
      )
      .join("")}</tbody></table>`;
  }

  $("numbers").innerHTML = `
    <h2>${ev.op}</h2>
    ${explainHtml(ev)}
    ${ev.note ? `<p class="note trace-note">${escapeHtml(ev.note)}</p>` : ""}
    <dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${escapeHtml(String(v))}</dd>`).join("")}</dl>
    <div>${Object.keys(ev.tensors)
      .map((n) => n)
      .join(", ")}</div>
    <p class="note">hover a cell — buffer, [head, dim], value</p>
    ${extra}
  `;
}

function srcFor(ev) {
  if (scene === "tokenize") {
    if (ev.op === "split") return "src/tokenizer/pre.ts splitQwen2";
    if (ev.op === "bytes") return "src/tokenizer/pre.ts gpt2ByteEncode";
    if (ev.op === "merge") return "src/tokenizer/bpe.ts bpeMergeFrames";
    if (ev.op === "specials") return "src/tokenizer/bpe.ts partitionSpecials";
    if (ev.op === "decode") return "src/generate.ts Utf8TokenDecoder";
    if (ev.op === "chatml") return "src/chat.ts applyChatTemplate";
    return "src/tokenizer/bpe.ts encode";
  }
  if (scene === "sample") return "src/sample.ts sample";
  if (scene === "q8") return "src/quant/q8_0.ts";
  return "";
}

function renderPipeline(ev) {
  const ops = pipelineOps();
  const events = activeEvents();
  const here = new Set(events.map((e) => e.op));
  const reached = new Set();
  for (const e of events) {
    if (e.t <= ev.t) reached.add(e.op);
  }
  $("pipeline").innerHTML = ops
    .map((op) => {
      const cls = !here.has(op) ? "absent" : op === ev.op ? "current" : reached.has(op) ? "done" : "";
      return `<button type="button" data-op="${op}" class="${cls}">${op}</button>`;
    })
    .join("");
}

function renderHeader(ev) {
  const el = $("checksum");
  if (scene === "tokenize") {
    $("prompt").innerHTML = `text ${JSON.stringify(tokTrace.text)} ▸ [${tokTrace.ids.join(", ")}]`;
    $("meta").textContent = `${ev.op} · ${index + 1}/${tokTrace.events.length}`;
    if (tokTrace.expectedIds) {
      if (tokTrace.match) {
        el.className = "checksum ok";
        el.textContent = `fixture ids match  ${JSON.stringify(tokTrace.ids)}`;
      } else {
        el.className = "checksum bad";
        el.textContent = `fixture ids drift  got ${JSON.stringify(tokTrace.ids)} want ${JSON.stringify(tokTrace.expectedIds)}`;
      }
    } else {
      el.className = "checksum custom";
      el.textContent = $("tok-chatml").checked ? "ChatML overlay" : "custom string  (trimmed vocab)";
    }
    return;
  }
  if (scene === "sample") {
    $("prompt").innerHTML = `sample temp ${sampleTrace.temp}  top-k ${sampleTrace.topK}  seed ${sampleTrace.seed} ▸ t${sampleTrace.sampledId}`;
    $("meta").textContent = `${ev.op} · ${index + 1}/${sampleTrace.events.length}`;
    const logits = lmHeadLogits();
    const diff = logits ? maxAbs(logits, trace.goldenLogits) : Infinity;
    if (sampleTrace.temp === 0 && isGoldenTokens()) {
      el.className = diff <= 1e-5 ? "checksum ok" : "checksum bad";
      el.textContent =
        diff <= 1e-5
          ? `GOLDEN_LOGITS match  greedy t${sampleTrace.greedyId}  L∞ ${diff === 0 ? "0" : diff.toExponential(2)}`
          : `GOLDEN_LOGITS drift  L∞ ${diff.toExponential(2)}`;
    } else if (sampleTrace.temp === 0) {
      el.className = "checksum custom";
      el.textContent = `temp 0 greedy t${sampleTrace.greedyId}`;
    } else {
      el.className = "checksum custom";
      el.textContent = `u = ${(sampleTrace.u ?? 0).toFixed(10)}  sampled t${sampleTrace.sampledId}  greedy t${sampleTrace.greedyId}`;
    }
    return;
  }
  if (scene === "q8") {
    $("prompt").innerHTML = `Q8_0  32 int8 + f16 scale = 34 bytes`;
    $("meta").textContent = `${ev.op} · ${index + 1}/${q8Trace.events.length}`;
    const drift = maxAbs(
      q8Trace.fixtureY,
      Array.from({ length: 32 }, (_, i) => i - 16),
    );
    el.className = drift === 0 ? "checksum ok" : "checksum bad";
    el.textContent = drift === 0 ? "fixture dequant L∞ 0  qs[i]·1" : `fixture dequant drift L∞ ${drift}`;
    return;
  }

  const tr = currentDecodeTrace();
  const toks = tr.tokens.map((id, i) => {
    const cls = i === ev.pos ? "tok current" : "tok";
    return `<span class="${cls}">t${id}</span>`;
  });
  const next =
    ev.op === "sample" || ev.op === "lm_head"
      ? `<span class="tok next">t${tr.sampledId}</span>`
      : `<span class="tok">?</span>`;
  $("prompt").innerHTML = `Prompt ${toks.join("")} ▸ ${next}`;
  const layer = ev.layer === undefined ? "—" : `${ev.layer}/${tr.config.blockCount - 1}`;
  $("meta").textContent = `pos ${ev.pos} · ${ev.scope} · token ${ev.token} · layer ${layer} · ${index + 1}/${tr.events.length}`;

  if (scene === "traps" && trapTrace) {
    const ropeCap = `pos=0 RoPE identity  interleaved L∞ ${trapTrace.pos0RopeDiff === 0 ? "0" : trapTrace.pos0RopeDiff.toExponential(2)} · pos=1 interleaved L∞ ${trapTrace.pos1RopeDiff.toExponential(2)}  (golden is step 2)`;
    if (mathTrapOn() && isGoldenTokens()) {
      el.className = "checksum bad";
      el.textContent = `GOLDEN_LOGITS fail  L∞ ${trapTrace.goldenDiff.toExponential(2)}  ·  ${ropeCap}`;
    } else if (isGoldenTokens() && trapTrace.goldenDiff <= 1e-5) {
      el.className = trapTrace.flags.fakeHeadDim ? "checksum custom" : "checksum ok";
      el.textContent = trapTrace.flags.fakeHeadDim
        ? `GOLDEN_LOGITS match  views lie  Q ${JSON.stringify(trapTrace.qMutatedShape)} vs ${JSON.stringify(trapTrace.qHealthyShape)}  ·  ${ropeCap}`
        : `GOLDEN_LOGITS match  L∞ 0  ·  ${ropeCap}`;
    } else {
      el.className = "checksum custom";
      el.textContent = `custom tokens  mutated L∞ ${trapTrace.logitsDiff.toExponential(2)}  ·  ${ropeCap}`;
    }
    return;
  }

  const logits = lmHeadLogits();
  const diff = logits ? maxAbs(logits, tr.goldenLogits) : Infinity;
  if (!isGoldenTokens()) {
    el.className = "checksum custom";
    el.textContent = `custom tokens  L∞ vs golden ${Number.isFinite(diff) ? diff.toExponential(2) : "—"}`;
  } else if (diff <= 1e-5) {
    el.className = "checksum ok";
    el.textContent = `GOLDEN_LOGITS match  L∞ ${diff === 0 ? "0" : diff.toExponential(2)}`;
  } else {
    el.className = "checksum bad";
    el.textContent = `GOLDEN_LOGITS drift  L∞ ${diff.toExponential(2)}`;
  }
}

function renderFooter(ev) {
  if (!isDecodeLike()) {
    $("tokens").innerHTML = scene === "tokenize" ? `UTF-8  ${tokTrace.ids.length} ids` : scene === "sample" ? `sample  t${sampleTrace.sampledId}` : "Q8_0 block";
    $("kv").innerHTML = "";
    drawSpark();
    return;
  }
  const tr = currentDecodeTrace();
  $("tokens").innerHTML = `TOKENS ${tr.tokens.map((id, i) => (i === ev.pos ? `<strong>t${id}</strong>` : `t${id}`)).join("  ")}`;
  const nCtx = tr.config.contextLength;
  let slots = "";
  for (let i = 0; i < nCtx; i++) {
    const cls = i === ev.pos ? "slot here" : i <= ev.pos ? "slot filled" : "slot";
    slots += `<span class="${cls}" title="pos ${i}"></span>`;
  }
  $("kv").innerHTML = `KV ${slots}`;
  drawSpark();
}

function render() {
  const ev = eventAt();
  if (!ev) return;
  renderHeader(ev);
  renderPipeline(ev);
  renderNumbers(ev);
  drawStage(ev);
  refreshTip();
  renderFooter(ev);
  const events = activeEvents();
  $("back").disabled = index <= 0 && !into;
  $("step").disabled = index >= events.length - 1;
  $("into").disabled = !canStepInto(ev) || intoDone(ev);
  $("out").disabled = !into;
  $("play").textContent = playing ? "Pause" : "Play";
}

function intoDone(ev) {
  if (into?.kind === "gemv" && ev.gemv) return into.row >= ev.gemv.rows - 1;
  if (into?.kind === "softmax") return into.frame >= 3;
  if (into?.kind === "merge") return into.frame >= (ev.merge?.frames?.length ?? 1) - 1;
  if (into?.kind === "dart") return into.frame >= (ev.dart?.length ?? 1) - 1;
  if (into?.kind === "roundf") return into.j >= (ev.qs?.length ?? 1) - 1;
  return false;
}

function go(i) {
  into = null;
  const events = activeEvents();
  index = Math.max(0, Math.min(events.length - 1, i));
  if (index === events.length - 1 && playing) stopPlay();
  render();
}

function stepInto() {
  const ev = eventAt();
  if (scene === "tokenize" && ev?.op === "merge" && ev.merge) {
    const n = ev.merge.frames.length;
    if (!into || into.kind !== "merge") into = { kind: "merge", frame: 0 };
    else if (into.frame < n - 1) into = { kind: "merge", frame: into.frame + 1 };
    render();
    return;
  }
  if (scene === "sample" && ev?.op === "dart" && ev.dart) {
    if (!into || into.kind !== "dart") into = { kind: "dart", frame: 0 };
    else if (into.frame < ev.dart.length - 1) into = { kind: "dart", frame: into.frame + 1 };
    render();
    return;
  }
  if (scene === "q8" && ev?.op === "roundf" && ev.qs) {
    if (!into || into.kind !== "roundf") into = { kind: "roundf", j: 0 };
    else if (into.j < ev.qs.length - 1) into = { kind: "roundf", j: into.j + 1 };
    render();
    return;
  }
  if (ev?.gemv) {
    if (!into || into.kind !== "gemv") into = { kind: "gemv", row: 0 };
    else if (into.row < ev.gemv.rows - 1) into = { kind: "gemv", row: into.row + 1 };
    render();
    return;
  }
  if (ev?.op === "gqa") {
    if (!into || into.kind !== "softmax") into = { kind: "softmax", frame: 0 };
    else if (into.frame < 3) into = { kind: "softmax", frame: into.frame + 1 };
    render();
  }
}

function stepOut() {
  into = null;
  render();
}

function stepBack() {
  if (into?.kind === "gemv" && into.row > 0) {
    into = { kind: "gemv", row: into.row - 1 };
    render();
    return;
  }
  if (into?.kind === "softmax" && into.frame > 0) {
    into = { kind: "softmax", frame: into.frame - 1 };
    render();
    return;
  }
  if (into?.kind === "merge" && into.frame > 0) {
    into = { kind: "merge", frame: into.frame - 1 };
    render();
    return;
  }
  if (into?.kind === "dart" && into.frame > 0) {
    into = { kind: "dart", frame: into.frame - 1 };
    render();
    return;
  }
  if (into?.kind === "roundf" && into.j > 0) {
    into = { kind: "roundf", j: into.j - 1 };
    render();
    return;
  }
  if (into) {
    into = null;
    render();
    return;
  }
  go(index - 1);
}

function stopPlay() {
  playing = false;
  if (timer) clearInterval(timer);
  timer = 0;
  $("play").textContent = "Play";
}

function startPlay() {
  const events = activeEvents();
  if (index >= events.length - 1) go(startIndex());
  playing = true;
  $("play").textContent = "Pause";
  const hz = Number($("hz").value) || 4;
  timer = setInterval(() => {
    if (index >= activeEvents().length - 1) {
      stopPlay();
      render();
      return;
    }
    go(index + 1);
  }, 1000 / hz);
}

function jumpToOp(op) {
  const ev = eventAt();
  const events = activeEvents();
  if (isDecodeLike()) {
    const same = events.findIndex((e) => e.pos === ev.pos && e.op === op);
    if (same >= 0) {
      go(same);
      return;
    }
  }
  const later = events.findIndex((e, i) => i > index && e.op === op);
  if (later >= 0) {
    go(later);
    return;
  }
  for (let i = index; i >= 0; i--) {
    if (events[i].op === op) {
      go(i);
      return;
    }
  }
}

function fillTokenSelects(t0, t1) {
  for (const [id, value] of [
    ["tok0", t0],
    ["tok1", t1],
  ]) {
    const el = $(id);
    el.innerHTML = Array.from({ length: 16 }, (_, i) => `<option value="${i}">t${i}</option>`).join("");
    el.value = String(value);
  }
  const canned = $("canned");
  const key = `${t0},${t1}`;
  canned.value = [...canned.options].some((o) => o.value === key) ? key : "";
}

function fillFixtures() {
  const extra = [{ text: "t3", ids: null }];
  const cases = [...TOKENIZE_FIXTURES, ...extra];
  $("tok-fixture").innerHTML = cases
    .map((c, i) => {
      const raw = c.text === "" ? "(empty)" : JSON.stringify(c.text);
      const label = raw.length > 42 ? `${raw.slice(0, 41)}…` : raw;
      return `<option value="${i}">${label.replaceAll("<", "&lt;")}</option>`;
    })
    .join("");
  $("tok-fixture").dataset.extra = "1";
  window.__tokCases = cases;
  $("tok-fixture").value = String(cases.findIndex((c) => c.text === "Hello"));
}

function rerunSample() {
  const logits = lmHeadLogits();
  if (!logits) return;
  sampleTrace = runSampleTrace(logits, sampleOpts());
}

function rerunTokenize() {
  const text = $("tok-text").value;
  tokTrace = runTokenizeTrace(text, {
    chatml: { enabled: $("tok-chatml").checked, enableThinking: $("tok-think").checked },
  });
}

function rerunTraps() {
  const t0 = Number($("tok0").value);
  const t1 = Number($("tok1").value);
  trapTrace = runTrapTrace([t0, t1], trapFlags(), { gemv: true });
  $("trap-qk").closest("label").classList.toggle("armed", trapFlags().skipQKNorm);
  $("trap-rope").closest("label").classList.toggle("armed", trapFlags().interleavedRope);
  $("trap-headdim").closest("label").classList.toggle("armed", trapFlags().fakeHeadDim);
}

function rerun() {
  stopPlay();
  into = null;
  const t0 = Number($("tok0").value);
  const t1 = Number($("tok1").value);
  try {
    trace = runTinyTrace([t0, t1], { gemv: true });
    rerunSample();
    if (!q8Trace) q8Trace = runQ8Trace();
    rerunTokenize();
    rerunTraps();
  } catch (err) {
    const el = $("error");
    el.hidden = false;
    el.textContent = err.message;
    return;
  }
  $("error").hidden = true;
  fillTokenSelects(t0, t1);
  index = startIndex();
  render();
}

function showSceneEdits() {
  $("decode-edit").hidden = scene !== "decode" && scene !== "sample" && scene !== "traps";
  $("tokenize-edit").hidden = scene !== "tokenize";
  $("sample-edit").hidden = scene !== "sample";
  $("traps-edit").hidden = scene !== "traps";
  for (const btn of $("scenes").querySelectorAll("button")) {
    btn.classList.toggle("current", btn.dataset.scene === scene);
  }
}

function setScene(next) {
  stopPlay();
  into = null;
  scene = next;
  showSceneEdits();
  if (scene === "sample") rerunSample();
  if (scene === "tokenize") rerunTokenize();
  if (scene === "q8" && !q8Trace) q8Trace = runQ8Trace();
  index = startIndex();
  render();
}

function main() {
  fillTokenSelects(3, 7);
  fillFixtures();
  showSceneEdits();
  $("reset").addEventListener("click", () => {
    stopPlay();
    go(startIndex());
  });
  $("back").addEventListener("click", () => stepBack());
  $("step").addEventListener("click", () => go(index + 1));
  $("into").addEventListener("click", () => stepInto());
  $("out").addEventListener("click", () => stepOut());
  $("play").addEventListener("click", () => {
    if (playing) stopPlay();
    else startPlay();
  });
  $("hz").addEventListener("input", () => {
    $("hz-val").textContent = `${$("hz").value} Hz`;
    if (playing) {
      stopPlay();
      startPlay();
    }
  });
  $("pipeline").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-op]");
    if (btn) jumpToOp(btn.dataset.op);
  });
  $("scenes").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-scene]");
    if (btn) setScene(btn.dataset.scene);
  });
  $("canned").addEventListener("change", () => {
    const [a, b] = $("canned").value.split(",").map(Number);
    if (!Number.isInteger(a) || !Number.isInteger(b)) return;
    fillTokenSelects(a, b);
    rerun();
  });
  $("tok0").addEventListener("change", rerun);
  $("tok1").addEventListener("change", rerun);
  $("tok-fixture").addEventListener("change", () => {
    const c = window.__tokCases[Number($("tok-fixture").value)];
    if (!c) return;
    $("tok-text").value = c.text;
    $("tok-chatml").checked = false;
    rerunTokenize();
    if (scene === "tokenize") {
      index = 0;
      into = null;
      render();
    }
  });
  $("tok-text").addEventListener("change", () => {
    rerunTokenize();
    if (scene === "tokenize") {
      index = 0;
      into = null;
      render();
    }
  });
  $("tok-text").addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
      e.preventDefault();
      $("tok-text").dispatchEvent(new Event("change"));
    }
  });
  $("tok-chatml").addEventListener("change", () => {
    rerunTokenize();
    if (scene === "tokenize") {
      index = 0;
      into = null;
      render();
    }
  });
  $("tok-think").addEventListener("change", () => {
    rerunTokenize();
    if (scene === "tokenize") {
      index = 0;
      into = null;
      render();
    }
  });
  const resyncSample = () => {
    rerunSample();
    if (scene === "sample") {
      index = 0;
      into = null;
      render();
    }
  };
  $("temp").addEventListener("input", () => {
    $("temp-val").textContent = String(Number($("temp").value) / 10);
    resyncSample();
  });
  $("topk").addEventListener("input", () => {
    $("topk-val").textContent = $("topk").value;
    resyncSample();
  });
  $("seed").addEventListener("change", resyncSample);
  const resyncTraps = () => {
    const keep = index;
    rerunTraps();
    if (scene === "traps") {
      into = null;
      index = Math.max(0, Math.min(keep, trapTrace.mutated.events.length - 1));
      render();
    }
  };
  $("trap-qk").addEventListener("change", resyncTraps);
  $("trap-rope").addEventListener("change", resyncTraps);
  $("trap-headdim").addEventListener("change", resyncTraps);
  window.addEventListener("keydown", (e) => {
    if (e.target && ["INPUT", "SELECT", "TEXTAREA"].includes(e.target.tagName)) return;
    if (e.key === "ArrowRight" || e.key === "n") {
      e.preventDefault();
      go(index + 1);
    } else if (e.key === "ArrowLeft" || e.key === "p") {
      e.preventDefault();
      stepBack();
    } else if (e.key === "Home") {
      e.preventDefault();
      go(startIndex());
    } else if (e.key === "i") {
      e.preventDefault();
      stepInto();
    } else if (e.key === "o") {
      e.preventDefault();
      stepOut();
    } else if (e.key === " ") {
      e.preventDefault();
      if (playing) stopPlay();
      else startPlay();
    }
  });
  const canvas = $("canvas");
  canvas.addEventListener("mousemove", onCanvasMove);
  canvas.addEventListener("mouseleave", hideTip);
  window.addEventListener("resize", render);
  rerun();
}

main();
