/**
 * Labels for stage-canvas hover cards. Names match scratch buffers in
 * `src/model/qwen3.ts`. Not used by `forward()`.
 */

export type CellTip = {
  title: string;
  index: string;
  value: string;
  note?: string;
};

export function splitHead(row: number, headDim: number): { head: number; dim: number } {
  if (!Number.isInteger(headDim) || headDim <= 0) {
    throw new Error(`head_dim ${headDim} must be a positive integer`);
  }
  return { head: Math.floor(row / headDim), dim: row % headDim };
}

export function gemvWeightName(op: string): string {
  switch (op) {
    case "gemv_q":
      return "Wq  (attn_q)";
    case "gemv_k":
      return "Wk  (attn_k)";
    case "gemv_v":
      return "Wv  (attn_v)";
    case "lm_head":
      return "Wemb.T  (tied lm_head)";
    default:
      return "A";
  }
}

export function gemvXName(op: string): string {
  return op === "lm_head" ? "scratch.xn  (after rms_out)" : "scratch.xn  (after rms_attn)";
}

export function gemvYLabel(op: string, row: number, headDim: number): string {
  if (op === "lm_head") return `scratch.logits[${row}]  t${row}`;
  const buf = op === "gemv_q" ? "scratch.q" : op === "gemv_k" ? "scratch.k" : "scratch.v";
  const { head, dim } = splitHead(row, headDim);
  return `${buf}  head ${head}  dim ${dim}`;
}

export function qkvIndex(name: string, head: number, dim: number, nHead: number, headDim: number): string {
  return `${name}  head ${head}/${nHead - 1}  dim ${dim}/${headDim - 1}`;
}

export function gqaIndex(head: number, pos: number, seq: number, kvHead: number): string {
  return `query head ${head}  pos ${pos}/${seq - 1}  → KV head ${kvHead}`;
}
