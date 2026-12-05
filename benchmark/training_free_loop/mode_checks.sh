#!/usr/bin/env bash
# Greedy checks for the serving modes the evals did not cover: every eval ran
# with CUDA graphs on and the radix (prefix) cache off. One server per GPU,
# compared with compare_greedy.py (16 prompts, batch size 1, every prompt
# sent twice, so each server must reproduce itself). Pairs:
#
#   0_baseline_eager_vs_graph  baseline eager vs CUDA graphs: the noise floor
#                              for greedy_checks.sh pair 2 (loop eager vs
#                              graph), which had no baseline to compare with
#   1_baseline_radix           baseline radix off vs on: the noise floor for 2
#   2_loop_radix               loop radix off vs on: expect the same agreement
#                              as pair 1. With radix on, the second send of a
#                              prompt reuses the cached prefix (looped K/V), so
#                              "not reproducible on one server" must stay 0
#                              on the radix server.
#
# Usage (from the repo root, venv active):
#   bash benchmark/training_free_loop/mode_checks.sh
#
# Knobs: MODEL (openai/gpt-oss-20b), LOOP_CONFIG (default [12,15) k=2
# beta=0.35 block last_iteration), PORT (31000; uses PORT and PORT+1),
# MAX_NEW_TOKENS (256), STARTUP_TIMEOUT (1200 s), OUT_DIR.
# Exit status: non-zero when a server failed to start.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
MODEL="${MODEL:-openai/gpt-oss-20b}"
DEFAULT_LOOP_CONFIG='{"start":12,"end":15,"k":2,"mode":"block","anchor_beta":0.35,"decode_mode":"full","cache_strategy":"last_iteration"}'
LOOP_CONFIG="${LOOP_CONFIG:-$DEFAULT_LOOP_CONFIG}"
PORT="${PORT:-31000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1200}"
PYTHON="${PYTHON:-python}"
OUT_DIR="${OUT_DIR:-results/mode_checks/$(basename "$MODEL")_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"

EAGER=(--disable-decode-cuda-graph --disable-prefill-cuda-graph)
LOOP=(--training-free-loop "$LOOP_CONFIG")
RADIX=RADIX_ON  # marker: this server keeps the radix cache

PIDS=()
FAILED=0
log() { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*" | tee -a "$OUT_DIR/SUMMARY.txt"; }

stop_servers() {
  local pid
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  sleep 15
  for pid in ${PIDS[@]+"${PIDS[@]}"}; do kill -KILL -- "-$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null; done
  PIDS=()
}
trap stop_servers EXIT
trap 'exit 130' INT TERM

start() {  # $1 = gpu, $2 = port, $3 = log name, rest = server args (RADIX_ON keeps the radix cache)
  local gpu="$1" port="$2" name="$3"; shift 3
  local cmd=("$PYTHON" -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$port")
  local radix=0 arg
  for arg in "$@"; do
    if [[ "$arg" == "$RADIX" ]]; then radix=1; else cmd+=("$arg"); fi
  done
  (( radix )) || cmd+=(--disable-radix-cache)
  printf '%q ' "${cmd[@]}" > "$OUT_DIR/$name.log.cmd"
  CUDA_VISIBLE_DEVICES="$gpu" setsid "${cmd[@]}" > "$OUT_DIR/$name.log" 2>&1 < /dev/null &
  PIDS+=("$!")
}

wait_healthy() {  # both servers answer /health, or fail
  local waited=0 port pid ready
  while :; do
    ready=0
    for port in "$PORT" "$((PORT + 1))"; do
      curl -sf "http://127.0.0.1:$port/health" > /dev/null && ready=$((ready + 1))
    done
    (( ready == 2 )) && return 0
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do
      kill -0 "$pid" 2>/dev/null || { log "ERROR: a server exited during startup (see $OUT_DIR/*.log)"; FAILED=1; return 1; }
    done
    (( waited >= STARTUP_TIMEOUT )) && { log "ERROR: not healthy after ${STARTUP_TIMEOUT}s"; FAILED=1; return 1; }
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
    log "$name: first divergence at chars: $(grep -o "at char [0-9]*" "$OUT_DIR/$name.txt" | awk '{print $3}' | sort -n | tr "\n" " ")"
  fi
  stop_servers
}

{
  echo "model: $MODEL"
  echo "loop_config: $LOOP_CONFIG"
  echo "git_head: $(git rev-parse HEAD)"
} | tee "$OUT_DIR/info.txt"

pair 0_baseline_eager_vs_graph "identical (rare late divergence ok)" \
  "${EAGER[@]}" --
pair 1_baseline_radix "identical (rare late divergence ok)" \
  -- "$RADIX"
pair 2_loop_radix "same agreement as pair 1; radix server reproduces itself" \
  "${LOOP[@]}" -- "${LOOP[@]}" "$RADIX"

log "done: $OUT_DIR"
cat "$OUT_DIR/SUMMARY.txt"
exit "$FAILED"
