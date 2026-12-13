#!/bin/bash
# Launch llama-server for DeepSeek-V4.1-Flash-1017 (U312 or REAP192 GGUF) on one Jetson AGX Thor.
#
#   thor/start.sh                 text + vision, 16K context, port 8080 (the measured default)
#   DSPARK=1 thor/start.sh        add the DSpark drafter (optional, NOT the default: see thor/README.md, memory)
#   VISION=0 PORT=9000 thor/start.sh
#   PROFILE=fork-dspark thor/start.sh     a named profile from thor/profiles/thor.json (same registry as the CUDA engine's start.sh)
#   PROFILE='default +fork_dspark' thor/start.sh   profile + lever edits (non-profile sets are flagged 'untested combination')
#   DRY_RUN=1 thor/start.sh               print the resolved command, do not start
#
# Settings (environment; an explicit variable overrides the profile and is listed as an override in the startup header):
#   PROFILE     lever set, resolved by thor/profiles/lever_resolve.py                default `default`
#   MODEL_DIR   directory holding the GGUF shards (+ mmproj, dspark sidecar)   default ~/models/DeepSeek-V4.1-Flash-1017-U312-GGUF
#   MODEL       first GGUF file, if MODEL_DIR holds more than one model        default the only *-00001-of-*.gguf in MODEL_DIR
#   ENGRAM_DIR  directory holding engram_L1.v41rows / engram_L14.v41rows (NVMe) default $MODEL_DIR/engram_rows
#   CTX         context length; above 16384 the candidate-block mask keys are added  default 16384 (32768 validated)
#   VISION      1 = load the mmproj if present                                default 1 (0 with DSPARK=1, to keep memory headroom)
#   DSPARK      1 = speculative decoding with the DSpark sidecar               default 0. On U312 at 16K with the mmproj
#               also loaded it ran 1.32x faster (median, 12 prompts) but left only 2.82 GiB free (limit 3), so it is opt-in
#   DRAFT_N     tokens drafted per step with DSPARK=1                          default 3
#   P_MIN       DSpark confidence cutoff per drafted token (0 = always draft DRAFT_N)  default 0.5
#   HOST PORT   listen address                                                 default 127.0.0.1 8080
#   EXTRA       further llama-server arguments, appended verbatim
set -euo pipefail
here=$(cd "$(dirname "$0")/.." && pwd)
BIN=${BIN:-$here/build-thor/bin}
MODEL_DIR=${MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1017-U312-GGUF}
ENGRAM_DIR=${ENGRAM_DIR:-$MODEL_DIR/engram_rows}
PROFILE=${PROFILE:-default}
DRY_RUN=${DRY_RUN:-0}

die() { echo "start.sh: $*" >&2; exit 1; }

[ -x "$BIN/llama-server" ] || die "no $BIN/llama-server; run thor/build.sh first"
# The lever set (profiles/thor.json, resolver profiles/lever_resolve.py): sets CTX VISION DSPARK DRAFT_N P_MIN HOST PORT, prints
# the resolved set to stderr, refuses (never silently drops) a lever that is unknown, failed its gate or conflicts.
RESOLVER=$(dirname "$0")/profiles/lever_resolve.py
[ -f "$RESOLVER" ] || die "missing $RESOLVER (copy of the pipeline repo's profiles/; ops/runner/sync_to_fork.sh)"
resolved=$(python3 -I "$RESOLVER" --engine fork --profile "$PROFILE" --registry "$(dirname "$0")/profiles/thor.json" --ckpt "$MODEL_DIR") \
    || die "profile '$PROFILE' refused (see the [runner] line above)"
eval "$resolved"
if [ -n "${MODEL:-}" ]; then
    model=$MODEL
else
    shopt -s nullglob
    found=("$MODEL_DIR"/*-00001-of-*.gguf)
    shopt -u nullglob
    [ "${#found[@]}" = 1 ] || die "expected one *-00001-of-*.gguf in $MODEL_DIR, found ${#found[@]}; set MODEL=/path/to/first.gguf"
    model=${found[0]}
fi
[ -f "$model" ] || die "missing $model"
shards=("$model")
if [[ $model =~ ^(.*)-00001-of-([0-9]{5})\.gguf$ ]]; then
    shards=()
    for i in $(seq -f %05g 1 "$((10#${BASH_REMATCH[2]}))"); do
        f=${BASH_REMATCH[1]}-$i-of-${BASH_REMATCH[2]}.gguf
        [ -f "$f" ] || die "missing shard $f"
        shards+=("$f")
    done
fi
# Free memory needed: the weights plus 8 GiB for the KV cache, compute buffers and Engram reads.
need=$(stat -Lc %s "${shards[@]}" | awk '{s += $1} END {printf "%d", s / 1073741824 + 8}')

# Engram: two ~101 GB row files read with O_DIRECT. They must be on local NVMe; USB disks stall decode.
for l in 1 14; do
    [ -f "$ENGRAM_DIR/engram_L$l.v41rows" ] || die "missing $ENGRAM_DIR/engram_L$l.v41rows (see thor/README.md, 'Engram row files')"
done
case $(realpath "$ENGRAM_DIR") in /media/*|/mnt/usb*) die "ENGRAM_DIR is on removable media; copy the row files to NVMe" ;; esac

# Thor has unified memory: a second model-loading process beside this one can hard-reboot the box.
if [ "$DRY_RUN" != 1 ]; then
for p in llama-server llama-cli llama-mtmd-cli v41_server v41_decode vllm; do
    pgrep -x "$p" >/dev/null && die "$p is already running; stop it first (unified memory)"
done
avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
if [ "$avail" -lt $((need + 4)) ]; then
    echo "start.sh: only $avail GiB available; dropping page cache" >&2
    sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1 || true
    avail=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$avail" -ge "$need" ] || die "only $avail GiB available, need ~$need"
fi
fi

args=(-m "$model" -ngl 999 -c "$CTX" -np 1 --jinja --host "$HOST" --port "$PORT")
# Above 16384 tokens V4.1 attends through a two-level candidate-block selection (layer 20, 2048 blocks
# of 8). The REAP192 GGUF predates the keys that enable it, so pass them (the U312 GGUF already has the
# same values); without them the context is clamped to 16384.
if [ "$CTX" -gt 16384 ]; then
    args+=(--override-kv deepseek41.candidate.source_layer=int:20
           --override-kv deepseek41.candidate.topk_blocks=int:2048
           --override-kv deepseek41.candidate.block_size=int:8)
fi

mmproj=$MODEL_DIR/mmproj-DeepSeek-V4.1-Flash-1017-bf16.gguf
if [ "$VISION" = 1 ]; then
    if [ -f "$mmproj" ]; then args+=(--mmproj "$mmproj"); else echo "start.sh: no mmproj in $MODEL_DIR, text only" >&2; fi
fi

if [ "$DSPARK" = 1 ]; then
    draft=$MODEL_DIR/dspark-DeepSeek-V4.1-Flash-1017-Q8_0.gguf
    [ -f "$draft" ] || die "DSPARK=1 but no $draft"
    args+=(-md "$draft" -ngld 999 --spec-type draft-dspark --spec-draft-n-max "$DRAFT_N" --spec-draft-p-min "$P_MIN")
fi

export LLAMA_ENGRAM_ROWFILE_DIR=$ENGRAM_DIR
export LD_LIBRARY_PATH=$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
echo "start.sh: llama-server ${args[*]} ${EXTRA:-}" >&2
[ "$DRY_RUN" = 1 ] && exit 0
# shellcheck disable=SC2086
exec "$BIN/llama-server" "${args[@]}" ${EXTRA:-}
