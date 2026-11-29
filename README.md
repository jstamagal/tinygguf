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

Each of these is built straight from the hf spec. Each loads in llama.cpp and gives identical greedy output twice, and all but Flash-Next keep **every** tensor's quant type. `scripts/regress.sh` re-runs the set.

| source | arch | tiny params | file | type changes |
|---|---|---|---|---|
| unsloth/Qwen3.8-Flash-Next-GGUF UD-Q2_K_XL | qwen4exp | 430M | 277 MiB | 1 (PLE table IQ4_NL→F16, row 16) |
| unsloth/DeepSeek-V4.1-Flash-1017-GGUF UD-IQ2_XXS | deepseek41 | 300M | 222 MiB | 0 |
| AtomicChat/Hy4-flash-GGUF AD-IQ2_S-IQ2_XXS | hy_v4_flash | 507M | 322 MiB | 0 |
| bartowski/Ling-3.2-air-GGUF IQ3_M | bailingmoe3 | 255M | 199 MiB | 0 |
| unsloth/Inkling-2-Mini-GGUF UD-Q2_K_XL (NVFP4+MXFP4+Q2_0+IQ+K mix) | inkling2_loop | 220M | 181 MiB | 0 |
| unsloth/Qwen3.8-27B-GGUF UD-Q3_K_XL | qwen35 | 233M | 129 MiB | 0 |
| ReadyArt/Omega-Arsenal-31B-Final-GGUF ATTN8-Q4_K_M | gemma4 | 183M | 156 MiB | 0 |
| bartowski/occamy-ai_occamy-1.0-GGUF Q4_0 | qwen35moe | 425M | 264 MiB | 0 |
| dealignai/Nanbeige4.3-33B-UNCENSORED-GGUF Q6_K | llama | 154M | 124 MiB | 0 |
| JetBrains/Mellum2.1-12B-A2.5B-Instruct-GGUF MXFP4_MOE | mellum | 153M | 114 MiB | 0 |
| orcarouter/Ripple-65B-abliterated-GGUF Mix-4bit | ricursive | 230M | 136 MiB | 0 |
| prithivMLmods/Inkling-2-Mini-GGUF MXFP4_MOE | inkling2_loop | 220M | 250 MiB | 0 |

Built copies are in `models/` (gitignored), with `SHA256SUMS`. Rebuilding with the same seed gives the same bytes.

The AngelSlim and peasantsmith Hy4 GGUFs store the PLE table as F8_E4M3 with no `per_layer_token_embd.scale`. Current llama.cpp refuses that ("re-convert the model"), even for the full model. tinygguf still writes the tiny copy, and says the referee rejected the source.

**Running tiny files: always pass a context size** (`-c 512` or similar). The file keeps the source's `context_length` (262K–2M on current models), and llama.cpp sizes the KV cache from it by default. Layers and head dims are not shrunk, so a 136 MiB file can ask for tens of GB.

Most of the size is the full vocab × 256 embedding and output tables (the real tokenizer is kept), plus every layer with 2 × used experts. To go smaller, use `--experts`, for example `--experts 8`.

## Mirror a local Hugging Face cache

`scripts/mirror_hf.py` walks a Hugging Face "friendly view" tree (`owner/repo/file.gguf`, default `~/.cache/huggingface/models`). It writes a tiny copy of every LLM it finds to `models/`, with the same layout.

```
.venv/bin/python scripts/mirror_hf.py --list    # keep/skip table only
.venv/bin/python scripts/mirror_hf.py -j 8      # build + verify; skips outputs that exist (--force rebuilds)
```

- **What counts as an LLM** is read from the header, not the filename:
  - `general.type` is `model`
  - it has a tokenizer and `token_embd.weight`
  - its `blk.N` tensors start at 0 and cover `block_count`

  That drops mmproj/CLIP, LoRA adapters, DFlash/dspark drafters, standalone MTP heads, and diffusion or other tokenizer-less models. LLM-shaped files that serve a non-LLM pipeline, such as diffusion text encoders, go in the script's `EXCLUDE` list.
- **Splits** become one file without the `-0000N-of-0000M` suffix.
- **Broken symlinks and missing shards** are skipped. The script never falls back to the network.
- **Verification:** each build is written to a temp name. It is renamed into place only after it runs in llama.cpp (`-c 512`) and gives identical greedy output twice.
- **`models/MANIFEST.tsv`** lists every source as OK, FAIL or SKIP with the reason.

On the author's cache: 75 LLMs, 73 built and verified, 0 type changes, about 12 GB. The 2 failures are old unsloth Inkling-2-Mini conversions (`inkling2`, 48 blocks declared, 24 present) that current llama.cpp rejects at full size too.

## Install

```
uv tool install -e ~/Projects/tinygguf      # puts `tinygguf` in ~/.local/bin
```
