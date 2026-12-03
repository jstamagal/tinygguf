#!/usr/bin/env bash
# Build each GGUF, check two greedy completions, and optionally compare their
# output bytes with a known-good CPU build ($TINYGGUF_REFERENCE_BIN).
# Usage: scripts/regress.sh [outdir]. $REGRESS_LIST defaults to scripts/regress.list.
set -u
OUT=${1:-/tmp/tinygguf-regress}
LLAMA=${TINYGGUF_LLAMA_BIN:-$HOME/Repos/llama.cpp/build-cpu/bin}
REF=${TINYGGUF_REFERENCE_BIN:-}
LIST=${REGRESS_LIST:-$(dirname "$0")/regress.list}
PROMPT='The quick brown fox'
mkdir -p "$OUT" || exit 1
[[ -f $LIST ]] || { echo "no spec list: put one tinygguf spec per line in $LIST (gitignored)"; exit 1; }
mapfile -t SPECS < <(grep -vE '^[[:space:]]*(#|$)' "$LIST")
(( ${#SPECS[@]} )) || { echo "no model specs in $LIST"; exit 1; }

complete_once() {
  local bin=$1 output=$2
  shift 2
  # Limit context even when the source advertises a multi-million-token window.
  "$bin/llama-completion" -m "$f" -p "$PROMPT" -n 16 --temp 0 -no-cnv -t 4 -c 512 \
    --no-display-prompt "$@" >"$output" 2>>"$log" || return 1
  # A prompt echo or an immediate EOS is no evidence of generation.
  LC_ALL=C awk -v prompt="$PROMPT" '
    { sub(/^[[:space:]]+/, ""); sub(/[[:space:]]+$/, "") }
    NF && $0 != prompt && $0 != "[end of text]" { generated = 1 }
    END { exit !generated }
  ' "$output"
}

run_one() {
  local spec=$1 n base f log sz fallbacks
  n=$(printf '%s' "${spec#hf://}" | tr '/:' '_' | cut -c1-60)
  # Separate parallel jobs even if their paths have the same long prefix.
  base="$OUT/$2-$n"
  f="$base.gguf"; log="$base.log"
  tinygguf "$spec" -o "$f" >"$log" 2>&1 || { echo "FAIL build  $spec (see $log)"; return 1; }
  complete_once "$LLAMA" "$base.a" && complete_once "$LLAMA" "$base.b" ||
    { echo "FAIL run or empty output  $spec (see $log)"; return 1; }
  cmp -s "$base.a" "$base.b" ||
    { echo "FAIL repeat mismatch  $spec (compare $base.a and $base.b)"; return 1; }
  if [[ -n $REF ]]; then
    complete_once "$REF" "$base.ref" -ngl 0 ||
      { echo "FAIL reference run or empty output  $spec (see $log)"; return 1; }
    cmp -s "$base.a" "$base.ref" ||
      { echo "FAIL reference mismatch  $spec (compare $base.a and $base.ref)"; return 1; }
  fi
  sz=$(sed -n 's/^wrote [^ ]* *//p' "$log")
  fallbacks=$(grep -c '^  type fallback' "$log")
  echo "OK    $spec  ($sz) $fallbacks type fallbacks"
}

pids=()
for i in "${!SPECS[@]}"; do
  run_one "${SPECS[i]}" "$i" &
  pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
  wait "$pid" || status=1
done
exit "$status"
