import { runTinyTrace, softmaxFrames } from "./tiny-engine.js";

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

let trace = null;
let index = 0;
let playing = false;
let timer = 0;
/** @type {{ kind: "gemv", row: number } | { kind: "softmax", frame: number } | null} */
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

function residualScale(pos) {
  let m = 1e-6;
  for (const e of trace.events) {
    if (e.pos !== pos) continue;
    for (const name of ["scratch.x", "scratch.dx", "scratch.xn"]) {
      const t = e.tensors[name];
      if (t?.data) m = Math.max(m, absMax(t.data, 0));
    }
  }
  return m;
}

function color(v, scale) {
  const t = Math.max(-1, Math.min(1, v / scale));
  if (t < 0) {
    const u = -t;
    return `rgb(${Math.round(255 - 155 * u)}, ${Math.round(255 - 80 * u)}, 255)`;
  }
  return `rgb(255, ${Math.round(255 - 185 * t)}, ${Math.round(255 - 185 * t)})`;
}

function eventAt() {
  return trace.events[index];
}

function startIndex() {
  const pos = Math.max(0, trace.tokens.length - 1);
  const i = trace.events.findIndex((e) => e.pos === pos);
  return i < 0 ? 0 : i;
}

function isGoldenTokens() {
  return trace.tokens.length === 2 && trace.tokens[0] === 3 && trace.tokens[1] === 7;
}

function canStepInto(ev) {
  return Boolean(ev?.gemv) || ev?.op === "gqa";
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

function drawHeatmap(ctx, x, y, w, h, data, shape, scale, title) {
  ctx.fillStyle = "#8b939e";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, x, y - 6);
  const rows = shape.length === 2 ? shape[0] : 1;
  const cols = shape.length === 2 ? shape[1] : shape[0];
  const cw = w / cols;
  const rh = h / rows;
  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const v = data[r * cols + c] ?? 0;
      ctx.fillStyle = color(v, scale);
      ctx.fillRect(x + c * cw, y + r * rh, Math.max(cw - 1, 1), Math.max(rh - 1, 1));
    }
  }
}

function drawBars(ctx, x, y, w, h, data, scale, winner, title) {
  ctx.fillStyle = "#8b939e";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.fillText(title, x, y - 6);
  const n = data.length;
  const gap = 2;
  const bw = (w - gap * (n - 1)) / n;
  const mid = y + h / 2;
  ctx.strokeStyle = "#2a313c";
  ctx.beginPath();
  ctx.moveTo(x, mid);
  ctx.lineTo(x + w, mid);
  ctx.stroke();
  for (let i = 0; i < n; i++) {
    const v = data[i] ?? 0;
    const bh = (v / scale) * (h / 2);
    ctx.fillStyle = i === winner ? "#3dcc8a" : v >= 0 ? "#e07070" : "#6b9fff";
    const bx = x + i * (bw + gap);
    if (bh >= 0) ctx.fillRect(bx, mid - bh, bw, bh);
    else ctx.fillRect(bx, mid, bw, -bh);
    if (i === winner) {
      ctx.strokeStyle = "#e0b040";
      ctx.strokeRect(bx - 0.5, y, bw + 1, h);
    }
  }
}

function drawPairs(ctx, x, y, w, h, q, heads, dim, title) {
  ctx.fillStyle = "#8b939e";
  ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
  ctx.fillText(title, x, y - 6);
  const half = dim / 2;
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
  for (let hd = 0; hd < heads; hd++) {
    ctx.strokeStyle = pal[hd % pal.length];
    ctx.fillStyle = pal[hd % pal.length];
    for (let i = 0; i < half; i++) {
      const a = q[hd * dim + i] / m;
      const b = q[hd * dim + i + half] / m;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(cx + a * R, cy - b * R);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx + a * R, cy - b * R, 3, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

function drawGemvInto(ctx, pad, innerW, innerH, gemv, row) {
  const { rows, cols, A, x, y } = gemv;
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
    `A [${rows}, ${cols}]  row ${row}   y[r] = Σ_c A[r,c] x[c]`,
  );
  const rh = gridH / rows;
  ctx.strokeStyle = "#e0b040";
  ctx.lineWidth = 2;
  ctx.strokeRect(pad, pad + titleH + row * rh, innerW, Math.max(rh, 2));
  ctx.lineWidth = 1;
  drawHeatmap(ctx, pad, pad + titleH + gridH + gap, innerW, xH, x, [cols], xScale, "x");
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
  );
}

function drawStage(ev) {
  const canvas = $("canvas");
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const pad = 28;
  const innerW = w - pad * 2;
  const innerH = h - pad * 2;
  const scaleX = residualScale(ev.pos);

  if (into?.kind === "gemv" && ev.gemv) {
    drawGemvInto(ctx, pad, innerW, innerH, ev.gemv, into.row);
    return;
  }
  if (into?.kind === "softmax" && ev.op === "gqa") {
    drawSoftmaxInto(ctx, pad, innerW, innerH, ev, into.frame);
    return;
  }

  const tensor = (name) => ev.tensors[name];

  if (ev.op === "embed" || ev.op === "gemv_q" || ev.op === "gemv_k" || ev.op === "gemv_v") {
    const t = tensor(OP_INFO[ev.op].primary);
    drawHeatmap(ctx, pad, pad + 8, innerW, innerH - 8, t.data, t.shape, absMax(t.data), `${t.name} ${JSON.stringify(t.shape)}`);
    return;
  }

  if (ev.op === "rms_attn" || ev.op === "rms_ffn" || ev.op === "rms_out") {
    const a = tensor("scratch.x");
    const b = tensor("scratch.xn");
    const sc = Math.max(absMax(a.data), absMax(b.data));
    drawHeatmap(ctx, pad, pad + 8, innerW, (innerH - 24) / 2, a.data, a.shape, sc, "scratch.x before");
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
    );
    return;
  }

  if (ev.op === "qk_norm") {
    const q = tensor("scratch.q");
    const k = tensor("scratch.k");
    drawHeatmap(ctx, pad, pad + 8, innerW, innerH * 0.55, q.data, q.shape, absMax(q.data), "scratch.q  [2, 8] after per-head RMS");
    drawHeatmap(ctx, pad, pad + innerH * 0.7, innerW, innerH * 0.22, k.data, k.shape, absMax(k.data), "scratch.k  [1, 8]");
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
    const nCtx = trace.config.contextLength;
    const slotW = Math.min(28, innerW / nCtx - 4);
    ctx.fillStyle = "#8b939e";
    ctx.font = "12px ui-sans-serif, system-ui, sans-serif";
    ctx.fillText(`KV slots 0..${nCtx - 1}  write pos ${ev.pos}`, pad, pad);
    for (let i = 0; i < nCtx; i++) {
      ctx.fillStyle = i === ev.pos ? "#e0b040" : i < ev.pos ? "#5a6573" : "#2a313c";
      ctx.fillRect(pad + i * (slotW + 4), pad + 12, slotW, 16);
    }
    drawHeatmap(ctx, pad, pad + 56, innerW, (innerH - 70) / 2, k.data, k.shape, absMax(k.data), "scratch.k written");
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
    );
    return;
  }

  if (ev.op === "gqa") {
    const scores = tensor("scores");
    const probs = tensor("probs");
    const sc = Math.max(absMax(scores.data), 1e-6);
    drawHeatmap(ctx, pad, pad + 8, innerW, innerH * 0.28, scores.data, scores.shape, sc, `scores ${JSON.stringify(scores.shape)}  (causal 0..${ev.pos})`);
    drawHeatmap(ctx, pad, pad + innerH * 0.4, innerW, innerH * 0.28, probs.data, probs.shape, 1, "probs after softmax");
    const attn = tensor("scratch.attn");
    drawHeatmap(ctx, pad, pad + innerH * 0.76, innerW, innerH * 0.18, attn.data, attn.shape, absMax(attn.data), "scratch.attn");
    return;
  }

  if (ev.op === "residual_attn" || ev.op === "swiglu") {
    const x = tensor("scratch.x");
    const dx = tensor("scratch.dx");
    const pre = x.data.map((v, i) => v - (dx.data[i] ?? 0));
    const row = (innerH - 36) / 3;
    drawHeatmap(ctx, pad, pad + 8, innerW, row, pre, x.shape, scaleX, "x before add");
    drawHeatmap(ctx, pad, pad + 20 + row, innerW, row, dx.data, dx.shape, scaleX, "scratch.dx  (same scale)");
    drawHeatmap(ctx, pad, pad + 32 + row * 2, innerW, row, x.data, x.shape, scaleX, "scratch.x after residual");
    return;
  }

  if (ev.op === "lm_head" || ev.op === "sample") {
    const t = tensor("scratch.logits");
    const winner = t.argmax ?? 0;
    drawBars(ctx, pad, pad + 8, innerW, innerH - 8, t.data, absMax(t.data), winner, "scratch.logits  [16]");
    return;
  }

  const first = Object.values(ev.tensors)[0];
  if (first?.data) {
    drawHeatmap(ctx, pad, pad + 8, innerW, innerH - 8, first.data, first.shape, absMax(first.data), first.name);
  }
}

function drawSpark() {
  const canvas = $("spark");
  const { ctx, w, h } = fitCanvas(canvas);
  ctx.clearRect(0, 0, w, h);
  const pts = [];
  for (const e of trace.events) {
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

function renderNumbers(ev) {
  const info = OP_INFO[ev.op] ?? { formula: "", src: "", primary: Object.keys(ev.tensors)[0] };
  const primary = ev.tensors[info.primary] ?? Object.values(ev.tensors)[0];
  const rows = [
    ["shape", primary ? JSON.stringify(primary.shape) : ""],
    ["min / max", primary ? `${fmt(primary.min)} / ${fmt(primary.max)}` : ""],
    ["mean", primary ? fmt(primary.mean) : ""],
    ["rms", primary ? fmt(primary.rms) : ""],
    ["argmax", primary?.argmax ?? ""],
    ["formula", info.formula],
    ["src", info.src],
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
    <p class="note">${ev.note ?? ""}</p>
    <dl>${rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd>`).join("")}</dl>
    <div>${Object.keys(ev.tensors)
      .map((n) => n)
      .join(", ")}</div>
    ${extra}
  `;
}

function renderPipeline(ev) {
  const here = new Set(trace.events.filter((e) => e.pos === ev.pos).map((e) => e.op));
  const reached = new Set();
  for (const e of trace.events) {
    if (e.pos === ev.pos && e.t <= ev.t) reached.add(e.op);
  }
  $("pipeline").innerHTML = PIPELINE.map((op) => {
    const cls = !here.has(op) ? "absent" : op === ev.op ? "current" : reached.has(op) ? "done" : "";
    return `<button type="button" data-op="${op}" class="${cls}">${op}</button>`;
  }).join("");
}

function renderHeader(ev) {
  const toks = trace.tokens.map((id, i) => {
    const cls = i === ev.pos ? "tok current" : "tok";
    return `<span class="${cls}">t${id}</span>`;
  });
  const next =
    ev.op === "sample" || ev.op === "lm_head"
      ? `<span class="tok next">t${trace.sampledId}</span>`
      : `<span class="tok">?</span>`;
  $("prompt").innerHTML = `Prompt ${toks.join("")} ▸ ${next}`;
  const layer = ev.layer === undefined ? "—" : `${ev.layer}/${trace.config.blockCount - 1}`;
  $("meta").textContent = `pos ${ev.pos} · ${ev.scope} · token ${ev.token} · layer ${layer} · ${index + 1}/${trace.events.length}`;

  const logits = lmHeadLogits();
  const diff = logits ? maxAbs(logits, trace.goldenLogits) : Infinity;
  const el = $("checksum");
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
  $("tokens").innerHTML = `TOKENS ${trace.tokens.map((id, i) => (i === ev.pos ? `<strong>t${id}</strong>` : `t${id}`)).join("  ")}`;
  const nCtx = trace.config.contextLength;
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
  renderFooter(ev);
  $("back").disabled = index <= 0 && !into;
  $("step").disabled = index >= trace.events.length - 1;
  $("into").disabled = !canStepInto(ev) || intoDone(ev);
  $("out").disabled = !into;
  $("play").textContent = playing ? "Pause" : "Play";
}

function intoDone(ev) {
  if (into?.kind === "gemv" && ev.gemv) return into.row >= ev.gemv.rows - 1;
  if (into?.kind === "softmax") return into.frame >= 3;
  return false;
}

function go(i) {
  into = null;
  index = Math.max(0, Math.min(trace.events.length - 1, i));
  if (index === trace.events.length - 1 && playing) stopPlay();
  render();
}

function stepInto() {
  const ev = eventAt();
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
  if (index >= trace.events.length - 1) go(startIndex());
  playing = true;
  $("play").textContent = "Pause";
  const hz = Number($("hz").value) || 4;
  timer = setInterval(() => {
    if (index >= trace.events.length - 1) {
      stopPlay();
      render();
      return;
    }
    go(index + 1);
  }, 1000 / hz);
}

function jumpToOp(op) {
  const ev = eventAt();
  const same = trace.events.findIndex((e) => e.pos === ev.pos && e.op === op);
  if (same >= 0) {
    go(same);
    return;
  }
  const later = trace.events.findIndex((e, i) => i > index && e.op === op);
  if (later >= 0) {
    go(later);
    return;
  }
  for (let i = index; i >= 0; i--) {
    if (trace.events[i].op === op) {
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

function rerun() {
  stopPlay();
  into = null;
  const t0 = Number($("tok0").value);
  const t1 = Number($("tok1").value);
  try {
    trace = runTinyTrace([t0, t1], { gemv: true });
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

function main() {
  fillTokenSelects(3, 7);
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
  $("canned").addEventListener("change", () => {
    const [a, b] = $("canned").value.split(",").map(Number);
    if (!Number.isInteger(a) || !Number.isInteger(b)) return;
    fillTokenSelects(a, b);
    rerun();
  });
  $("tok0").addEventListener("change", rerun);
  $("tok1").addEventListener("change", rerun);
  window.addEventListener("keydown", (e) => {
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
  window.addEventListener("resize", render);
  rerun();
}

main();
