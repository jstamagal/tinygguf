# tinygguf

Point it at any GGUF — local or on Hugging Face — and it writes a **tiny
random-weight GGUF with the same architecture**: same arch string, same tensor
names, same layer count and layer pattern, same tokenizer and chat template,
same per-head dims, and **the same quant type on every tensor** (Unsloth
dynamic mixes of i-quants and k-quants included). Widths, head counts and
expert counts are scaled down, so a 700B model becomes a few hundred MB.

Weights are seeded random bits, so the same seed always gives the same file,
and the same prompt + sampling seed always gives the same garbage out. Use it
to test inference engines (kernels, loaders, graph code, sampling paths) with
no multi-hundred-GB download.

```
tinygguf hf://unsloth/Qwen3.8-Flash-Next-GGUF:UD-Q2_K_XL
tinygguf unsloth/DeepSeek-V4.1-Flash-1017-GGUF:UD-IQ2_XXS -o ds41-tiny.gguf
tinygguf hf://org/repo/path/model-00001-of-00009.gguf      # split files: give any shard
tinygguf /srv/models/some.gguf --strict-types
```

Only the GGUF **headers** are fetched (HTTP range requests, a few MB per
shard). Nothing is downloaded in full.

## Options

| flag | default | meaning |
|---|---|---|
| `-o FILE` | `./<model>-tiny.gguf` | output path |
| `--embd N` | 256 | new `embedding_length`. K/I-quants need rows in multiples of 256 |
| `--experts N` | 2 × `expert_used_count` | new `expert_count` (`expert_used_count` stays exact) |
| `--min-heads N` | 4 | floor for scaled head/group counts |
| `--strict-types` | off | never change a tensor's type: doubles `--embd` until every row fits its quant block |
| `--seed N` | 0 | weight seed. Same seed means a byte-identical file |
| `--set KEY=VAL` | | override any arch hparam, e.g. `--set expert_count=8` |
| `--referee PATH` | auto | `llama-simple` binary or its dir |
| `--no-referee` | | trust the solver alone |

## How it works

1. **Read** every shard's header (metadata + tensor infos) and merge them.
2. **Shrink hparams** by GGUF key name, with no per-arch code:
   - Widths (`embedding_length`, `*feed_forward_length`, `*_rank`, `inner_size`) are scaled by `n_embd/--embd` and rounded up to 256.
   - Counts (`head_count`, `head_count_kv`, `group_count`, `time_step_rank`) are scaled the same way, with a floor of 4 and their divisibility kept.
   - Experts become 2 × used.
   - Hash vocabularies (n-gram/engram tables ≥ 1e6) are divided down. Offset arrays are recomputed.
   - Per-head dims, layers, vocab, rope and tokenizer are not changed.
3. **Solve shapes.** Each original tensor dim is explained as an expression of the original hparams (`v`, `k*v`, `a*b`, `a*b+c`, `a*b/c`, `pad128(max(offset+size))`, ...). The expression is then re-evaluated with the new hparams.
4. **Referee (optional, on by default when found).** llama.cpp's loader knows exactly how each arch derives its tensor shapes:
   - The tool writes a sparse, header-only candidate and runs `llama-simple` on it.
   - It parses `tensor X has wrong shape; expected ...` and learns the expression for that tensor kind in every layer. It repeats until the model loads **and its graph builds**.
   - If the graph asserts with no shape message, the tool retries with exact-ratio scaling for the widths tied to `n_embd`. Example: PLE head_dim × heads == n_embd.
5. **Write** each tensor in its original ggml type:
   - Quant blocks are random bytes. Every bit pattern is a legal weight.
   - Only the fp16/E8M0/UE4M3 scale fields are set, to small finite values.
   - Scales follow Intel's tiny-random recipe so the logits aren't flat: layers ~1/√n_embd, embeddings 1, lm_head 2, routers 1.
   - Norms are ~1. `ssm_a` is negative.

All ggml storage types are supported: F32/F16/BF16/F64/I*, Q4_0…Q8_1, Q2_K…Q8_K, IQ1_S/IQ1_M/IQ2_*/IQ3_*/IQ4_NL/IQ4_XS, TQ1_0/TQ2_0, MXFP4, NVFP4, Q1_0, Q2_0, F8_E4M3.

## Referee

The referee is any recent llama.cpp `llama-simple`. It is searched in this order: `$TINYGGUF_LLAMA_BIN`, `~/Repos/llama.cpp/build-cpu/bin`, `~/Repos/llama.cpp/build/bin`, `PATH`. A CPU build is enough:

```
git clone https://github.com/ggml-org/llama.cpp ~/Repos/llama.cpp
cmake -S ~/Repos/llama.cpp -B ~/Repos/llama.cpp/build-cpu -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build ~/Repos/llama.cpp/build-cpu -j --target llama-simple
```

Without a referee, the shapes come from the solver alone. That works for plain archs. Exotic ones (qwen4exp, deepseek41) need the referee: they took 9 and 6 fixes. For new archs, use a llama.cpp new enough to know them.

## Checked

Each of these loads, runs, and gives identical output twice with the same prompt and seed:

| source | arch | tiny params | file |
|---|---|---|---|
| unsloth/Qwen3.8-Flash-Next-GGUF UD-Q2_K_XL | qwen4exp | 430M | 277 MiB |
| unsloth/DeepSeek-V4.1-Flash-1017-GGUF UD-IQ2_XXS | deepseek41 | 300M | 222 MiB |
| unsloth/Qwen3.8-27B-GGUF UD-Q3_K_XL | qwen35 | 233M | 129 MiB |
| unsloth/Qwen3-30B-A3B-GGUF UD-Q4_K_XL | qwen3moe | 254M | 155 MiB |
| unsloth/gpt-oss-20b-GGUF F16 (MXFP4 experts) | gpt-oss | 150M | 247 MiB |

Most of the size is the full vocab × 256 embedding and output tables (the real tokenizer is kept), plus all layers. To go smaller, use `--experts`.

## Install

```
uv tool install -e ~/Projects/tinygguf      # puts `tinygguf` in ~/.local/bin
```
