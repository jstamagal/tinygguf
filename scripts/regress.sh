#!/usr/bin/env bash
# Regression: build tiny GGUFs for real targets, then check each one runs in
# llama.cpp and gives identical greedy output twice. Usage: scripts/regress.sh [outdir]
# Always pass -c: tiny files keep the source context_length (up to 2M), and
# llama.cpp sizes the KV cache from it by default (tens of GB).
set -u
OUT=${1:-/tmp/tinygguf-regress}
LLAMA=${TINYGGUF_LLAMA_BIN:-$HOME/Repos/llama.cpp/build-cpu/bin}
mkdir -p "$OUT"
SPECS=(
  "hf://unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL"
  "hf://unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ2_XXS"
  "hf://unsloth/Qwen3.8-27B-GGUF:UD-Q3_K_XL"
  "hf://unsloth/Inkling-2-Mini-GGUF:UD-Q2_K_XL"
  "hf://bartowski/Ling-3.2-air-GGUF/Ling-3.2-air-IQ3_M/Ling-3.2-air-IQ3_M-00001-of-00002.gguf"
  "hf://AtomicChat/Hy4-flash-GGUF/Hy4-flash-AD-IQ2_S-IQ2_XXS-00001-of-00002.gguf"
  "hf://ReadyArt/Omega-Arsenal-31B-Final-GGUF/Omega-Arsenal-31B-Final-ATTN8-Q4_K_M.gguf"
  "hf://bartowski/occamy-ai_occamy-1.0-GGUF/occamy-ai_occamy-1.0-Q4_0.gguf"
  "hf://dealignai/Nanbeige4.3-33B-UNCENSORED-GGUF/Nanbeige4.3-33B-UNCENSORED-Q6_K.gguf"
  "hf://JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF/Mellum2.1-12B-A2.5B-Instruct-MXFP4_MOE.gguf"
  "hf://orcarouter/Ripple-65B-abliterated-GGUF/Ripple-65B-abliterated-Mix-4bit.gguf"
  "hf://prithivMLmods/Inkling-2-Mini-GGUF/Inkling-2-Mini.MXFP4_MOE.gguf"
)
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
