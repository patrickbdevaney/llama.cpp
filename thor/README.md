# DeepSeek-V4.1-Flash-1017 U312 (and REAP-192) on Jetson AGX Thor with this llama.cpp branch

This branch (`deepseek-v4.1-reap-thor`) is upstream llama.cpp [PR #28696](https://github.com/ggml-org/llama.cpp/pull/28696), which adds the `deepseek41` architecture, plus the commits needed to run our DeepSeek-V4.1-Flash-1017 GGUFs fully on the GPU of one 128 GB Jetson AGX Thor, with image input and optional DSpark speculative decoding:

- [`patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF) (v1.1, **recommended**): 312 of 384 routed experts per layer at about 1.77 bits per weight, GPTQ-rounded NVFP4 dense path. Needs commit `9d19db67f` or later: earlier commits have a CUDA `mul_mat_id` bug that makes this model's output wrong.
- [`patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF) (older): 192 of 384 experts. Its measurements are in [REAP-192 (older build)](#reap-192-older-build).

```bash
git clone -b deepseek-v4.1-reap-thor https://github.com/patrickbdevaney/llama.cpp && cd llama.cpp
thor/build.sh                       # CUDA, sm_110 (CUDA_ARCH=89 etc. for other GPUs)
hf download patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-GGUF --local-dir ~/models/DeepSeek-V4.1-Flash-1017-U312-GGUF
# Engram row files: see "Engram row files" below; put them at $MODEL_DIR/engram_rows or set ENGRAM_DIR
thor/start.sh                       # http://127.0.0.1:8080: text + images, 16K context
```

The DSpark drafter is optional and not the default (see the memory note below). To try it, fetch it into the same directory and start with `DSPARK=1`:

```bash
hf download patrickbdevaney/DeepSeek-V4.1-Flash-1017-REAP192-GGUF dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf \
  --local-dir ~/models/DeepSeek-V4.1-Flash-1017-U312-GGUF
DSPARK=1 thor/start.sh              # vision off by default in this mode, to keep memory headroom
```

## U312 on Thor (measured 2026-12-09 to 2026-12-12)

Measured on one Jetson AGX Thor (CUDA 13.0) with the GGUF and the Engram row files on NVMe, at fork commit `9d19db67f`, greedy decoding, one stream. The serving checks used the same `llama-server` arguments that `thor/start.sh` passes (`-ngl 999 -c 16384 -np 1 --jinja`, `--mmproj`).

| | |
|---|---:|
| decode, `llama-bench` tg128 | 9.0 tok/s |
| prefill, `llama-bench` pp512 / pp2048 | 114.0 / 114.0 tok/s |
| prefill, one 32,768-token prompt (`-c 40960`) | 44.3 tok/s (12.3 min) |
| decode right after that 32K prompt (16 tokens) | 5.7 tok/s |
| lowest free memory while serving, 16K context, mmproj loaded | 9.05 GiB |

- **Accuracy against the CUDA engine** (same U312 weights, 12 held-out rows, 86,547 tokens, scored against the unpruned model): top-32 KL 0.7648 here against 0.7824 on the engine; top-1 agreement 0.7339 against 0.7327. Plain chat, stop conditions and a tool call (`tool_calls` response) passed through `llama-server`.
- **Image input passed** a registered check: 12 of 12 generated-image questions (printed text, counts, tallest bar) answered exactly, and the [`test-1.jpeg`](../tools/mtmd/test-1.jpeg) newspaper answer contains "MEN WALK ON MOON".
- **Looping on code** is no worse than on the CUDA engine on 60 items (40 HumanEvalPack-Rust, 20 VerilogEval): 7 loops and 11 truncations at 4,096 tokens, against 11 and 14 on the engine. 60 items catch only a large difference.
- **DSpark drafter: faster, but tight on memory, so optional.** With `DRAFT_N` 3 and `P_MIN` 0.5 on 12 text prompts it was 1.32× faster than plain decoding (median; range 1.10–1.48×), and 74% of drafted tokens were accepted. With the drafter and the mmproj both loaded at 16K context, free memory fell to 2.82 GiB. The registered limit was 3 GiB, so it is not the default. `DSPARK=1` leaves the mmproj out unless you set `VISION=1`; that lighter configuration was not measured separately.
- **DSpark output is not byte-identical to plain decoding** (7 of 12 prompts gave identical text). Every token is still the target model's greedy choice, but the batched verify pass sums in a different order from single-token decode, so a near-tie can flip. This is llama.cpp's usual speculative behaviour, not a drafter error.
- **The CUDA engine is faster on Thor**: 24.9 tok/s plain decode and 29.0 with speculation at 8K context, 324 tok/s prefill. It is in [`cuda/`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/tree/main/cuda) of the pipeline repository and reads the separate [`U312-Thor`](https://huggingface.co/patrickbdevaney/DeepSeek-V4.1-Flash-1017-U312-Thor) layout. Use this branch if you need llama.cpp.

## `thor/start.sh` settings

| variable | default | |
|---|---|---|
| `MODEL_DIR` | `~/models/DeepSeek-V4.1-Flash-1017-U312-GGUF` | the GGUF shards (U312 or REAP192), plus the optional `mmproj-…-bf16.gguf` and `dspark-…-Q8_0.gguf` |
| `MODEL` | the only `*-00001-of-*.gguf` in `MODEL_DIR` | first shard, if the directory holds more than one model |
| `ENGRAM_DIR` | `$MODEL_DIR/engram_rows` | `engram_L1.v41rows`, `engram_L14.v41rows`, on local NVMe |
| `CTX` | `16384` | see "Context length" below |
| `VISION` | `1` (`0` with `DSPARK=1`) | load the mmproj if it is present |
| `DSPARK` | `0` | `1` adds `-md dspark-… --spec-type draft-dspark`. Optional: on U312 with the mmproj loaded it left 2.82 GiB free, so `VISION` defaults to 0 in this mode |
| `DRAFT_N` | `3` | tokens drafted per step |
| `P_MIN` | `0.5` | stop drafting when DSpark's confidence head is below this. This makes drafting adaptive per step: short drafts on uncertain chat, full drafts on predictable code and math. A sweep of 0, 0.3, 0.5 and 0.7, plus 5 drafts, put 0.5 best by about 4% on code and explanation, from single runs |
| `HOST`, `PORT` | `127.0.0.1`, `8080` | |
| `EXTRA` | | further `llama-server` flags |

The script runs `llama-server -ngl 999 -np 1 --jinja`. It checks that every shard is present and that free memory covers the shards plus 8 GiB (it drops the page cache once if not). It refuses to start beside another model-loading process, because on Thor's unified memory two such processes can hard-reboot the box. It also refuses row files on removable media.

## Engram row files

V4.1's two Engram tables (about 101 GB each) are not in the GGUF. They are read per token with O_DIRECT from two `.v41rows` files, which you build once from base-model shards 47 and 48. Use [`ops/s09_engram_rowfile.py`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/blob/main/ops/s09_engram_rowfile.py) `build`, then `verify --full`; the format is in [`ENGRAM_ROWFILE.md`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/blob/main/llamacpp/ENGRAM_ROWFILE.md). The same files serve the CUDA server. `LLAMA_ENGRAM_ROWFILE_DIR` points the model at them, and `start.sh` sets it.

## Commits on top of PR #28696

| commit | |
|---|---|
| keep hyper-connection tensors F32 when quantizing | mHC mixing needs F32 |
| reader layers reuse their index source's top-k | V4.1 cross-layer index sharing |
| Engram O_DIRECT row-store input | `LLAMA_ENGRAM_ROWFILE_DIR` |
| REAP heal gain on the routed-expert sum | `deepseek41.reap.routed_gain` |
| export the V4.1 DSpark drafter (`--dspark`) + target-layer fix | `convert_hf_to_gguf.py --dspark`; V4.1 taps layer inputs |
| clamp `n_ctx_seq` to 16384 | until the candidate-block mask is validated |
| two-level candidate-block mask | lifts the clamp when `deepseek41.candidate.*` is set (validated at 32K, below) |
| indexer score transposes as two tiled copies | 32K prompts: from more than 2 h to 14.6 min, bit-identical |
| vision projector `deepseek41v` | from PR #30817; Engram off on image ubatches, `bias_vl` on image rows |
| mmproj export for `DeepseekV41ForCausalLM` | `convert_hf_to_gguf.py --mmproj` |
| optional NVFP4 per-tensor `.scale` at every dense matmul | U312's GPTQ NVFP4 dense path |
| per-pool routed experts (mixed ggml types per layer) | U312's IQ1_M / MXFP4 / IQ2 / Q3_K pools |
| CUDA and Metal `mul_mat_id`: an expert may repeat within a token | per-pool graphs (the Metal change has not been run) |
| CUDA `mul_mat_id`: size the MMQ/MMF tile grid for repeated experts (`9d19db67f`) | the fix U312 needs; `test-backend-ops` MUL_MAT_ID 1111/1111 CUDA == CPU |

## Context length

Up to 16,384 tokens the model runs as published. Above that, V4.1 attends through a two-level candidate-block selection: 2048 blocks of 8 rows, chosen at layer 20. That selection is on this branch. The U312 GGUF carries the metadata keys that switch it on; the REAP192 GGUF predates them, so `CTX` above 16384 makes `thor/start.sh` pass them with `--override-kv` (the same values). Without them, the context is clamped to 16,384.

**Validated at 32K on REAP192 (2026-10-30).** On a 32,767-token held-out row, teacher-forced against the CUDA engine as teacher:

| positions | mask on | mask off | on − off, 95% block-bootstrap CI |
|---|---|---|---|
| 12,287–16,382 | KL 0.0563 | KL 0.0563 | identical at every position |
| 16,384–32,766 | KL 0.1050, top-1 0.985 | KL 0.1044, top-1 0.984 | KL +0.00055 [−0.00001, +0.00122]; NLL +0.00024 [−0.00024, +0.00081] |

At 32K the mask is within noise of running without it. That is expected: it keeps 2048 of 4096 blocks, and the indexer's top-512 rows almost always fall inside them. It matches the reference model's semantics and should matter more at 64K and beyond, which has not been measured here.

Long prompts are slow on this branch. One 32K-token prompt takes about 12.3 minutes on U312 (14.6 on REAP192), against about 1 minute for 8K on REAP192, because the indexer and sparse attention run as dense ggml ops. Before the transpose fix in `deepseek41 : indexer score transposes…`, a single 32K prompt did not finish in 2 hours. For long contexts, the CUDA engine is much faster (U312: 324 tok/s at 8K, 360 tok/s on a 200K prompt). U312 quality past 16K was not measured with this GGUF.

## Validation (REAP192)

- **Text.** On 180,224 held-out tokens, teacher-forced against the unpruned model: KL 0.508, top-1 agreement 0.773 (details on the GGUF card).
- **Vision encoder.** Golden-tested on CPU and CUDA against the reference torch ViT + Aligner in f32. Every token row is at least as close as the reference's own bf16 path.
- **DSpark drafter.** All 78 tensors are byte-identical to the pinned reference drafter, and every reference key is present.

## REAP-192 (older build)

These numbers come from `thor/start.sh` at its defaults on a Jetson AGX Thor (CUDA 13.0) with the REAP192 GGUF, on 2026-10-30, over `/v1/chat/completions`, with greedy sampling and one stream.

| | `thor/start.sh` | `DSPARK=1 thor/start.sh` |
|---|---:|---:|
| decode, 256-token chat answers | 12.3–12.5 tok/s | **17.3–20.7 tok/s** (1.38–1.68×) |
| DSpark acceptance (up to 3 drafted per step, `P_MIN` 0.5) | | 73–81% |
| prefill, 1.8K-token prompt | 159 tok/s | |
| prefill, 5.9K-token prompt | 147 tok/s | |
| image + question (215 prompt tokens) | 84 tok/s prompt, 12.4 tok/s answer | |
| memory left while serving | 25 GiB of 122 | 16 GiB |

For the newspaper page the model read the masthead, the date ("MONDAY, JULY 21, 1969"), the headline, the sub-headline and both column headlines correctly. A low-resolution 531×229 crop of the same page made it loop while second-guessing the masthead, so give it legible images.
