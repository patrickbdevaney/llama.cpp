# Prebuilt Linux binaries (DeepSeek-V4.1 fork)

Each `v41-*` release of this fork has prebuilt Linux binaries, so you do not have to compile anything. The workflow `.github/workflows/v41-release-binaries.yml` builds them on GitHub-hosted runners. Each archive holds:

- `llama-server`, `llama-cli`, `llama-mtmd-cli` and `llama-gguf-split`
- the shared libraries they need: `libllama`, `libmtmd`, `libggml*`, the CUDA backend `libggml-cuda.so`, and the CPU backend variants `libggml-cpu-*.so`
- `LICENSE`, `BUILD_INFO.txt` (tag, commit, CUDA version, GPU archs) and this file

These binaries carry the DeepSeek-V4.1 support that upstream llama.cpp lacks: per-pool expert tensors, NVFP4 with a per-tensor scale, the Engram O_DIRECT row store, and the 1214 chat and tokenization fixes.

## Which file

| your machine | file |
|---|---|
| Jetson AGX Thor (sm_110) | `llama-<tag>-bin-linux-aarch64-cuda13.0-sm110-sm121.tar.gz` |
| DGX Spark / GB10 (sm_121) | `llama-<tag>-bin-linux-aarch64-cuda13.0-sm110-sm121.tar.gz` |
| RTX 3090 / 30-series (sm_86), RTX 40-series (sm_89), H100 / H200 (sm_90), RTX 50-series (sm_120), driver R580 or newer | `llama-<tag>-bin-linux-x86_64-cuda13.0-sm86-sm89-sm90-sm120.tar.gz` |
| the same x86_64 GPUs, driver R570 to R575 | `llama-<tag>-bin-linux-x86_64-cuda12.8-sm86-sm89-sm90-sm120.tar.gz` (only if that release has it) |

Other GPUs (for example A100, sm_80) are not in these builds. Build from source for them: `CUDA_ARCH=80 thor/build.sh`.

Each `llama-*` archive has a matching `cudart-llama-<tag>-bin-<target>.tar.gz` with `libcudart`, `libcublas` and `libcublasLt`. You need it only if the machine has the NVIDIA driver but no CUDA toolkit. JetPack 7 on Thor and DGX OS on Spark already have CUDA 13.

## Requirements

- Linux with glibc 2.39 or newer (Ubuntu 24.04, JetPack 7, DGX OS 7). The binaries are built on Ubuntu 24.04, so Ubuntu 22.04 cannot run them.
- `libssl3` and `libgomp1`. Ubuntu 24.04 installs both by default.
- An NVIDIA driver at or above the minimum for the archive's CUDA version:

| archive | minimum driver |
|---|---|
| `cuda13.0` (x86_64) | R580 (580.65 or newer) |
| `cuda13.0` (aarch64) | Thor: JetPack 7.0 or newer (L4T r38). Spark: the DGX OS R580 driver |
| `cuda12.8` (x86_64) | R570 (570.86 or newer) |

Check your driver with `nvidia-smi`, in the header field "Driver Version". These archives hold only native GPU code (no PTX). A GPU that is not in the table cannot JIT-compile it, so use a source build for that GPU.

If no NVIDIA driver is found, the CUDA backend does not load and the binaries run on the CPU. They select the best CPU variant (for example AVX2/AVX-512 on x86, SVE/SME on Arm) at startup. This works, but it is slow for this model.

## Download and verify

```bash
TAG=v41-1214-384-bin1                               # 384-expert build; v41-1214-u312-bin1 = the earlier 312-expert build
TARGET=linux-aarch64-cuda13.0-sm110-sm121          # or linux-x86_64-cuda13.0-sm86-sm89-sm90-sm120
gh release download "$TAG" -R patrickbdevaney/llama.cpp -p "llama-$TAG-bin-$TARGET.tar.gz" -p SHA256SUMS
# without gh: https://github.com/patrickbdevaney/llama.cpp/releases/download/$TAG/<file>
sha256sum --check --ignore-missing SHA256SUMS
tar -xzf "llama-$TAG-bin-$TARGET.tar.gz"
cd "llama-$TAG-bin-$TARGET"
# driver only, no CUDA toolkit: extract the CUDA runtime into the same directory
#   tar -xzf ../cudart-llama-$TAG-bin-<target>.tar.gz --strip-components=1
./llama-server --version
```

The binaries find their libraries through an `$ORIGIN` rpath. Keep the files of the archive together in one directory. You do not need to set `LD_LIBRARY_PATH`.

## Run

The model files and the settings for each machine are in [`thor/README.md`](../thor/README.md). A minimal server looks like this:

```bash
LLAMA_ENGRAM_ROWFILE_DIR=/nvme/engram_rows \
./llama-server -m /path/to/<model>.gguf -ngl 999 -c 16384 -np 1 --jinja \
  --host 127.0.0.1 --port 8080
```

The 384-expert GGUF needs expert tiering on Thor (128 GB): the hot experts stay in memory, the rest are read from NVMe on
demand. Misses are fetched, so the output uses all 384 experts (exact); `LLAMA_TIERED_MISS=mask` drops them instead (faster, lossy).
The configuration measured on Thor with drafter, image model and a 128K context:

```bash
LLAMA_ENGRAM_ROWFILE_DIR=/nvme/engram_rows LLAMA_TIERED=on LLAMA_TIERED_K=16 LLAMA_TIERED_RESERVE_GIB=3 \
LLAMA_TIERED_SPAN=merge LLAMA_TIERED_DEMOTE=32 \
./llama-server -m /path/to/DeepSeek-V4.1-Flash-1214-384-GPTQ.gguf -ngl 999 -c 131072 -np 1 --jinja \
  --mmproj /path/to/mmproj.gguf -md /path/to/drafter.gguf -ctkd q8_0 -ctvd q8_0 --host 127.0.0.1 --port 8080
```

On Thor, `thor/start.sh` from this branch accepts the extracted directory: `BIN=/path/to/llama-<tag>-bin-<target> thor/start.sh`. It runs the memory and process safety checks that are described in the Thor README.

`llama-server` in these builds has no web UI: `LLAMA_BUILD_UI` and `LLAMA_USE_PREBUILT_UI` are OFF, because the prebuilt-UI download step breaks this fork's build. The OpenAI-compatible HTTP API (`/v1/chat/completions`, `/completion`, ...) works as normal.

## Engram setup is separate

The two V4.1 Engram tables (about 101 GB each) are not in the GGUF and not in these archives. You build the two `.v41rows` row files once from base-model shards 47 and 48, and you keep them on local NVMe. Then you point `LLAMA_ENGRAM_ROWFILE_DIR` at their directory. For the steps, see "Engram row files" in [`thor/README.md`](../thor/README.md) and [`ENGRAM_ROWFILE.md`](https://github.com/patrickbdevaney/deepseek-v4.1-flash-reap-thor/blob/main/llamacpp/ENGRAM_ROWFILE.md). The prebuilt binaries read the same row files as a source build.

## Build it yourself

`thor/build.sh` builds the same tools for one GPU arch: `CUDA_ARCH=110` (Thor) is the default. To match the release flags, see the `Configure` step of the workflow.
