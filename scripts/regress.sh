#!/usr/bin/env bash
# Regression: build tiny GGUFs for real targets, then check each one runs in
# llama.cpp and gives identical greedy output twice. Usage: scripts/regress.sh [outdir]
# Specs come from scripts/regress.list (gitignored, one spec per line) or $REGRESS_LIST.
# Always pass -c: tiny files keep the source context_length (up to 2M), and
# llama.cpp sizes the KV cache from it by default (tens of GB).
set -u
OUT=${1:-/tmp/tinygguf-regress}
LLAMA=${TINYGGUF_LLAMA_BIN:-$HOME/Repos/llama.cpp/build-cpu/bin}
mkdir -p "$OUT"
LIST=${REGRESS_LIST:-$(dirname "$0")/regress.list}
[[ -f $LIST ]] || { echo "no spec list: put one tinygguf spec per line in $LIST (gitignored)"; exit 1; }
mapfile -t SPECS < <(grep -vE '^\s*(#|$)' "$LIST")
run_one() {
  local spec=$1 n f log
  n=$(echo "$spec" | sed 's#hf://##; s#[/:]#_#g' | cut -c1-60)
  f="$OUT/$n.gguf"; log="$OUT/$n.log"
  tinygguf "$spec" -o "$f" >"$log" 2>&1 || { echo "FAIL build  $spec"; return; }
  local a b
  a=$("$LLAMA/llama-completion" -m "$f" -p "The quick brown fox" -n 16 --temp 0 -no-cnv -t 4 -c 512 2>/dev/null | md5sum)
  b=$("$LLAMA/llama-completion" -m "$f" -p "The quick brown fox" -n 16 --temp 0 -no-cnv -t 4 -c 512 2>/dev/null | md5sum)
  local sz; sz=$(rg -o 'wrote .*' "$log" | sed 's#^wrote [^ ]* *##')
  if [[ -n "$a" && "$a" == "$b" && "$a" != "d41d8cd98f00b204e9800998ecf8427e  -" ]]; then
    echo "OK    $spec  ($sz) $(rg -c '^  type fallback' "$log" || echo 0) type fallbacks"
  else
    echo "FAIL  run   $spec  (see $log)"
  fi
}
for s in "${SPECS[@]}"; do run_one "$s" & done
wait
