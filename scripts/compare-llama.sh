#!/usr/bin/env bash
# Greedy token-id identity vs llama.cpp CPU (Phase 7 exit).
#
# Usage:
#   scripts/compare-llama.sh ["prompt"] [n]
#
# Env:
#   TS_LLM_MODEL       GGUF path (default: models/Qwen3-0.6B-Q8_0.gguf)
#   LLAMA_DIR          llama.cpp build/bin (default: /home/boris/dev/llama.cpp/build/bin)
#   LLAMA_COMPLETION   llama-completion binary
#   LLAMA_TOKENIZE     llama-tokenize binary
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODEL="${TS_LLM_MODEL:-$ROOT/models/Qwen3-0.6B-Q8_0.gguf}"
PROMPT="${1:-Hello, my name is}"
N="${2:-16}"
LLAMA_DIR="${LLAMA_DIR:-/home/boris/dev/llama.cpp/build/bin}"
LLAMA="${LLAMA_COMPLETION:-$LLAMA_DIR/llama-completion}"
TOK="${LLAMA_TOKENIZE:-$LLAMA_DIR/llama-tokenize}"

if [[ ! -f "$MODEL" ]]; then
  echo "compare-llama: missing model $MODEL (set TS_LLM_MODEL)" >&2
  exit 1
fi
if [[ ! -x "$LLAMA" ]]; then
  echo "compare-llama: missing llama-completion at $LLAMA (set LLAMA_DIR)" >&2
  exit 1
fi
if [[ ! -x "$TOK" ]]; then
  echo "compare-llama: missing llama-tokenize at $TOK (set LLAMA_DIR)" >&2
  exit 1
fi

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/ts-llm-compare.XXXXXX")"
trap 'rm -rf "$WORKDIR"' EXIT

echo "model:  $MODEL"
echo "prompt: $PROMPT"
echo "n:      $N"
echo

echo ">>> llama-completion (CPU, greedy, f32 KV)"
"$LLAMA" \
  -m "$MODEL" \
  -p "$PROMPT" \
  -n "$N" \
  --temp 0 \
  --top-k 1 \
  -ngl 0 \
  --device none \
  --no-op-offload \
  -no-cnv \
  --special \
  --no-display-prompt \
  --seed 0 \
  -fa off \
  --cache-type-k f32 \
  --cache-type-v f32 \
  >"$WORKDIR/llama.txt" 2>"$WORKDIR/llama.err"

python3 - "$WORKDIR/llama.txt" "$WORKDIR/llama.strip" <<'PY'
import pathlib, sys
raw = pathlib.Path(sys.argv[1]).read_bytes()
pathlib.Path(sys.argv[2]).write_bytes(raw.rstrip(b"\n"))
PY

"$TOK" -m "$MODEL" --ids --no-bos -f "$WORKDIR/llama.strip" >"$WORKDIR/llama.ids" 2>/dev/null
# llama-tokenize prints a trailing newline after [ids]
tr -d '\n' <"$WORKDIR/llama.ids" >"$WORKDIR/llama.ids.one"
echo >>"$WORKDIR/llama.ids.one"

echo "llama text: $(cat "$WORKDIR/llama.strip")"
echo "llama ids:  $(cat "$WORKDIR/llama.ids.one")"
echo

echo ">>> ts-llm --ids"
node --max-old-space-size=8192 "$ROOT/src/cli.ts" \
  --model "$MODEL" \
  --prompt "$PROMPT" \
  --n "$N" \
  --temp 0 \
  --ids \
  >"$WORKDIR/ours.ids" 2>"$WORKDIR/ours.err"

echo "ours ids:   $(cat "$WORKDIR/ours.ids")"
echo

if ! diff -u "$WORKDIR/llama.ids.one" "$WORKDIR/ours.ids"; then
  echo
  echo "compare-llama: token ids differ" >&2
  echo "--- llama stderr (tail) ---" >&2
  tail -20 "$WORKDIR/llama.err" >&2
  echo "--- ts-llm stderr (tail) ---" >&2
  tail -20 "$WORKDIR/ours.err" >&2
  exit 1
fi

echo "ok: token ids match"
