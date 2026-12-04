#!/usr/bin/env bash
# Greedy correctness checks for the training-free loop on one model, two GPUs.
#
# Three pairs of servers, one server per GPU (GPU 0 and GPU 1), each pair
# compared with compare_greedy.py (16 prompts, batch size 1, every prompt
# twice so each server must first reproduce itself):
#
#   1. baseline  vs  loop with anchor_beta=1.0, cache_strategy=first
#      x_1 = g(x_0) and the cache keeps iteration 1's K/V, so the output must
#      be IDENTICAL. A difference means the looped stack does not call its
#      layers the way the model does (wrong per-layer args, wrong residual).
#   2. loop eager  vs  loop with CUDA graphs (decode + prefill), LOOP_CONFIG
#      Must be IDENTICAL, apart from a rare late divergence (bf16 differences
#      between graph and eager kernels). An early difference means the loop
#      runs differently under CUDA graphs.
#   3. baseline  vs  loop, LOOP_CONFIG
#      Must DIFFER on most prompts. All identical means the loop never ran.
#
# Usage (from the repo root, venv active):
#   MODEL=Qwen/Qwen2.5-7B-Instruct \
#   LOOP_CONFIG='{"start":14,"end":18,"k":2,"mode":"block","anchor_beta":0.35,"decode_mode":"full","cache_strategy":"last_iteration"}' \
#   bash benchmark/training_free_loop/greedy_checks.sh
#
# Knobs: MODEL, LOOP_CONFIG (required), PORT (default 31000; uses PORT and
# PORT+1), MAX_NEW_TOKENS (default 256), EXTRA_SERVER_ARGS (both servers),
# STARTUP_TIMEOUT (default 1200 s), OUT_DIR.
# Output: OUT_DIR/{1_beta1,2_eager_vs_graph,3_baseline_vs_loop}.txt, the server
# logs, and SUMMARY.txt.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
: "${MODEL:?set MODEL}"
: "${LOOP_CONFIG:?set LOOP_CONFIG}"
PORT="${PORT:-31000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS:-}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1200}"
PYTHON="${PYTHON:-python}"
OUT_DIR="${OUT_DIR:-results/greedy_checks/$(basename "$MODEL")_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"

# LOOP_CONFIG with anchor_beta=1.0 and cache_strategy=first.
BETA1_CONFIG="$("$PYTHON" -c '
import json, sys
c = json.loads(sys.argv[1]); c["anchor_beta"] = 1.0; c["cache_strategy"] = "first"
print(json.dumps(c))' "$LOOP_CONFIG")"
EAGER=(--disable-decode-cuda-graph --disable-prefill-cuda-graph)

PIDS=()
log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$OUT_DIR/SUMMARY.txt"; }

stop_servers() {
  local pid
  for pid in "${PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep 15
  for pid in "${PIDS[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null; done
  PIDS=()
}
trap stop_servers EXIT
trap 'exit 130' INT TERM

start() {  # $1 = gpu, $2 = port, $3 = log name, rest = extra server args
  local gpu="$1" port="$2" name="$3"; shift 3
  local cmd=("$PYTHON" -m sglang.launch_server --model-path "$MODEL"
    --host 127.0.0.1 --port "$port" --disable-radix-cache "$@")
  # shellcheck disable=SC2206
  [[ -n "$EXTRA_SERVER_ARGS" ]] && cmd+=($EXTRA_SERVER_ARGS)
  printf '%q ' "${cmd[@]}" > "$OUT_DIR/$name.log.cmd"
  CUDA_VISIBLE_DEVICES="$gpu" setsid "${cmd[@]}" > "$OUT_DIR/$name.log" 2>&1 < /dev/null &
  PIDS+=("$!")
}

wait_healthy() {  # every server answers /health, or fail
  local waited=0 port
  while :; do
    local ready=0
    for port in "$PORT" "$((PORT + 1))"; do
      curl -sf "http://127.0.0.1:$port/health" > /dev/null && ready=$((ready + 1))
    done
    (( ready == 2 )) && return 0
    local pid
    for pid in "${PIDS[@]}"; do
      kill -0 "$pid" 2>/dev/null || { log "ERROR: a server exited during startup (see $OUT_DIR/*.log)"; return 1; }
    done
    (( waited >= STARTUP_TIMEOUT )) && { log "ERROR: not healthy after ${STARTUP_TIMEOUT}s"; return 1; }
    sleep 5; waited=$((waited + 5))
  done
}

pair() {  # $1 = check name, $2 = expectation; then: left args -- right args
  local name="$1" expect="$2"; shift 2
  local left=() right=() seen=0 arg
  for arg in "$@"; do
    if [[ "$arg" == -- && $seen == 0 ]]; then seen=1; continue; fi
    if (( seen )); then right+=("$arg"); else left+=("$arg"); fi
  done
  log "=== $name (expect: $expect) ==="
  start 0 "$PORT" "${name}_gpu0" ${left[@]+"${left[@]}"}
  start 1 "$((PORT + 1))" "${name}_gpu1" ${right[@]+"${right[@]}"}
  if wait_healthy; then
    "$PYTHON" benchmark/training_free_loop/compare_greedy.py \
      --ports "$PORT" "$((PORT + 1))" --max-new-tokens "$MAX_NEW_TOKENS" \
      > "$OUT_DIR/$name.txt" 2>&1
    log "$name: $(grep -h "identical across servers\|WARNING\|Error\|error" "$OUT_DIR/$name.txt" | tail -n 2 | tr "\n" " ")"
  fi
  stop_servers
}

{
  echo "model: $MODEL"
  echo "loop_config: $LOOP_CONFIG"
  echo "beta1_config: $BETA1_CONFIG"
  echo "git_head: $(git rev-parse HEAD)"
} | tee "$OUT_DIR/info.txt"

pair 1_beta1 "identical" \
  -- --training-free-loop "$BETA1_CONFIG"
pair 2_eager_vs_graph "identical (rare late divergence ok)" \
  "${EAGER[@]}" --training-free-loop "$LOOP_CONFIG" -- --training-free-loop "$LOOP_CONFIG"
pair 3_baseline_vs_loop "mostly DIFFERENT" \
  -- --training-free-loop "$LOOP_CONFIG"

log "done: $OUT_DIR"
cat "$OUT_DIR/SUMMARY.txt"
