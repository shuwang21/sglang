#!/usr/bin/env bash
# Unattended multi-model validation of --training-free-loop on a 2-GPU node.
#
#   cd ~/loop-pr && . ~/env.sh
#   bash benchmark/training_free_loop/run_overnight.sh
#
# Runs the steps below one after another. A failed step is logged and the next
# one starts. Each step that finishes writes a marker, so rerunning the script
# (e.g. after a crash) skips the steps already done. Every step has a time cap,
# so one stuck step cannot use up the allocation.
#
# Progress: results/overnight/progress.log (one line per step start/end).
# Results:  results/gptoss_sessions/session_*   (run_session.sh steps)
#           results/greedy_checks/*             (greedy_checks.sh steps)
#           results/speed/*                     (speed step)
#
# Knobs: STEPS (space-separated step names to run, default all, in order),
#        SKIP_DOWNLOAD=1.

set -uo pipefail

# Knobs left exported by earlier manual runs must not leak into these steps.
unset MODEL LOOP_CONFIG TP_SIZE REASONING_PARSER CUDA_GRAPH RADIX_CACHE TASKS_FILE \
  GPUS SESSION_DIR TIME_BUDGET_MIN EXTRA_SERVER_ARGS CONCURRENCY

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
TOOLS="$REPO/benchmark/training_free_loop"
STATE="$REPO/results/overnight"
TASKS="$STATE/tasks"
mkdir -p "$STATE" "$TASKS" "$REPO/results/speed"
PYTHON="${PYTHON:-python}"
PROGRESS="$STATE/progress.log"

log() { printf '[%s] %s\n' "$(date '+%m-%d %H:%M')" "$*" | tee -a "$PROGRESS"; }

loop_cfg() {  # $1 start, $2 end, [$3 k=2], [$4 beta=0.35], [$5 mode=block]
  printf '{"start":%s,"end":%s,"k":%s,"mode":"%s","anchor_beta":%s,"decode_mode":"full","cache_strategy":"last_iteration"}' \
    "$1" "$2" "${3:-2}" "${5:-block}" "${4:-0.35}"
}

# --------------------------------------------------------------------------
# Task files (written here so the script needs nothing else on the node)
# --------------------------------------------------------------------------
seeds() { seq -s' ' 0 $(( $1 - 1 )); }
echo "aime25_think_s16|--dataset aime25 --temperature 0.6 --top-p 0.95 --max-tokens 32768 --seeds $(seeds 16) --concurrency 128" > "$TASKS/aime25_think_s16.txt"
echo "aime25_low_s64|--dataset aime25 --reasoning-effort low --temperature 1.0 --top-p 1.0 --max-tokens 32768 --seeds $(seeds 64) --concurrency 256" > "$TASKS/aime25_low_s64.txt"
echo "aime24_low_s64|--dataset aime24 --reasoning-effort low --temperature 1.0 --top-p 1.0 --max-tokens 32768 --seeds $(seeds 64) --concurrency 256" > "$TASKS/aime24_low_s64.txt"
echo "mmlu_pro_medium_strat36|--dataset mmlu_pro --reasoning-effort medium --per-category 36 --seeds 0 1 2 3 --concurrency 128" > "$TASKS/mmlu_pro_medium_strat36.txt"

# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
gpus_free() {  # wait until no sglang server runs and both GPUs are (nearly) empty
  pkill -f sglang.launch_server 2>/dev/null || true
  local i used
  for i in $(seq 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -n 1)
    (( used < 2000 )) && return 0
    (( i == 30 )) && pkill -9 -f sglang.launch_server 2>/dev/null
    sleep 5
  done
  log "WARNING: GPU memory still in use (${used} MiB) after 5 min"
}

step() {  # $1 name, $2 time cap (minutes), rest = command
  local name="$1" cap="$2"; shift 2
  if [[ -n "${STEPS:-}" && " $STEPS " != *" $name "* ]]; then return 0; fi
  if [[ -f "$STATE/$name.done" ]]; then log "skip $name (done earlier)"; return 0; fi
  gpus_free
  log "START $name (cap ${cap} min)"
  local t0=$SECONDS code
  timeout --signal=INT --kill-after=300 "${cap}m" "$@" > "$STATE/$name.log" 2>&1
  code=$?
  gpus_free
  local mins=$(( (SECONDS - t0) / 60 ))
  if (( code == 0 )); then
    touch "$STATE/$name.done"
    log "DONE  $name in ${mins} min"
  elif (( code == 124 )); then
    touch "$STATE/$name.done"
    log "CAP   $name hit its ${cap}-min cap (partial results kept)"
  else
    log "FAIL  $name exit $code after ${mins} min (see results/overnight/$name.log)"
  fi
  tail -n 4 "$STATE/$name.log" | sed 's/^/        /' | tee -a "$PROGRESS"
}


speed() {  # gpt-oss baseline (GPU 0) vs loop (GPU 1), bench_serving at 3 concurrencies
  local cfg; cfg="$(loop_cfg 12 15)"
  local out="$REPO/results/speed/$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$out"
  CUDA_VISIBLE_DEVICES=0 setsid "$PYTHON" -m sglang.launch_server --model-path openai/gpt-oss-20b \
    --host 127.0.0.1 --port 30000 --disable-radix-cache > "$out/server_base.log" 2>&1 &
  CUDA_VISIBLE_DEVICES=1 setsid "$PYTHON" -m sglang.launch_server --model-path openai/gpt-oss-20b \
    --host 127.0.0.1 --port 30001 --disable-radix-cache --training-free-loop "$cfg" > "$out/server_loop.log" 2>&1 &
  local i
  for i in $(seq 240); do
    curl -sf 127.0.0.1:30000/health > /dev/null && curl -sf 127.0.0.1:30001/health > /dev/null && break
    sleep 5
  done
  echo "loop config: $cfg" > "$out/info.txt"
  local c port arm
  for c in 1 16 64; do
    for port in 30000 30001; do
      arm=$([[ $port == 30000 ]] && echo base || echo loop)
      "$PYTHON" -m sglang.benchmark.serving --backend sglang --host 127.0.0.1 --port "$port" \
        --dataset-name random-ids --random-input-len 1024 --random-output-len 1024 \
        --random-range-ratio 1.0 --num-prompts $(( c * 8 )) --max-concurrency "$c" \
        > "$out/${arm}_c$c.txt" 2>&1
    done
  done
  pkill -f sglang.launch_server
  grep -h -E "Output token throughput|Median TPOT|Median TTFT" "$out"/*_c*.txt > /dev/null && \
    for f in "$out"/*_c*.txt; do echo "== $(basename "$f")"; grep -E "Output token throughput|Median TPOT|Median TTFT" "$f"; done | tee "$out/SUMMARY.txt"
}

export -f speed loop_cfg
export REPO PYTHON

# Commands run under `timeout`, so they must be programs, not shell functions.

# --------------------------------------------------------------------------
# Plan (priority order)
# --------------------------------------------------------------------------
log "===== overnight run, git $(git rev-parse --short HEAD) ====="

# Newer huggingface_hub ships the `hf` CLI; older ones only `huggingface-cli`.
HF_CLI="$(command -v hf || command -v huggingface-cli || echo hf)"
if [[ "${SKIP_DOWNLOAD:-0}" != 1 ]]; then
  for m in openai/gpt-oss-20b Qwen/Qwen2.5-7B-Instruct unsloth/Llama-3.1-8B-Instruct Qwen/Qwen3-8B Qwen/Qwen3-30B-A3B; do
    step "download_$(basename "$m")" 60 "$HF_CLI" download "$m"
  done
fi

# 1. Greedy correctness checks, one per architecture (PR-required).
step greedy_gptoss     60 env MODEL=openai/gpt-oss-20b LOOP_CONFIG="$(loop_cfg 12 15)" bash "$TOOLS/greedy_checks.sh"
step greedy_qwen2      60 env MODEL=Qwen/Qwen2.5-7B-Instruct LOOP_CONFIG="$(loop_cfg 14 18)" bash "$TOOLS/greedy_checks.sh"
step greedy_llama      60 env MODEL=unsloth/Llama-3.1-8B-Instruct LOOP_CONFIG="$(loop_cfg 16 20)" bash "$TOOLS/greedy_checks.sh"
step greedy_qwen3      60 env MODEL=Qwen/Qwen3-8B LOOP_CONFIG="$(loop_cfg 18 22)" bash "$TOOLS/greedy_checks.sh"
step greedy_qwen3moe   90 env MODEL=Qwen/Qwen3-30B-A3B LOOP_CONFIG="$(loop_cfg 12 15)" bash "$TOOLS/greedy_checks.sh"

# 2. Qwen3 (dense) AIME 2025, mid-depth window (PR-required: covers Qwen3).
step aime25_qwen3_8b  180 env MODEL=Qwen/Qwen3-8B REASONING_PARSER=qwen3 CUDA_GRAPH=1 \
  LOOP_CONFIG="$(loop_cfg 18 22)" TASKS_FILE="$TASKS/aime25_think_s16.txt" bash "$TOOLS/run_session.sh"

# 3. gpt-oss AIME 2025 in the serving setup (radix cache + CUDA graphs).
step aime25_gptoss_serving 240 env MODEL=openai/gpt-oss-20b RADIX_CACHE=1 CUDA_GRAPH=1 \
  LOOP_CONFIG="$(loop_cfg 12 15)" TASKS_FILE="$TASKS/aime25_low_s64.txt" bash "$TOOLS/run_session.sh"

# 4. gpt-oss speed: baseline vs loop, CUDA graphs on.
step speed_gptoss 60 bash -c speed

# 5. gpt-oss AIME 2024 (second year for the PR table).
step aime24_gptoss 240 env MODEL=openai/gpt-oss-20b CUDA_GRAPH=1 \
  LOOP_CONFIG="$(loop_cfg 12 15)" TASKS_FILE="$TASKS/aime24_low_s64.txt" bash "$TOOLS/run_session.sh"

# 6. gpt-oss mode=layer (not yet run on a GPU).
step aime25_gptoss_layer 240 env MODEL=openai/gpt-oss-20b CUDA_GRAPH=1 \
  LOOP_CONFIG="$(loop_cfg 12 15 2 0.35 layer)" TASKS_FILE="$TASKS/aime25_low_s64.txt" bash "$TOOLS/run_session.sh"

# 7. Qwen3-MoE with a mid-depth window [24,30) (exploration).
step aime25_qwen3moe_mid 180 env MODEL=Qwen/Qwen3-30B-A3B REASONING_PARSER=qwen3 CUDA_GRAPH=1 TP_SIZE=2 \
  LOOP_CONFIG="$(loop_cfg 24 30)" TASKS_FILE="$TASKS/aime25_think_s16.txt" bash "$TOOLS/run_session.sh"

# 8. gpt-oss MMLU-Pro medium effort (data for the default cache_strategy).
step mmlu_pro_gptoss_medium 180 env MODEL=openai/gpt-oss-20b CUDA_GRAPH=1 \
  LOOP_CONFIG="$(loop_cfg 12 15)" TASKS_FILE="$TASKS/mmlu_pro_medium_strat36.txt" bash "$TOOLS/run_session.sh"

log "===== all steps finished ====="
cat "$PROGRESS"
