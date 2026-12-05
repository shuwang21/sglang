#!/usr/bin/env bash
# Greedy checks for the training-free loop under pipeline parallelism (PP=2),
# on a 2-GPU node. Each pair runs two servers side by side on GPUs 0 and 1
# (a PP=1 server uses GPU 0 only), each with a reduced --mem-fraction-static
# so both fit; the second server starts only after the first is healthy, so
# its memory check sees the first one's allocation. Pairs:
#
#   0_baseline_pp1_vs_pp2   baseline PP=1 vs PP=2: the noise floor (expect
#                           identical, apart from a rare late divergence)
#   1_handoff_pp1_vs_pp2    loop window ending at the PP rank boundary (the
#                           window output goes to the next rank through
#                           _pp_handoff), PP=1 vs PP=2: expect the same
#                           agreement as pair 0
#   2_inner_pp1_vs_pp2      loop window starting at the second rank's first
#                           layer, PP=1 vs PP=2: same expectation
#   3_baseline_vs_loop_pp2  baseline vs loop (handoff window), both PP=2:
#                           expect mostly DIFFERENT (the loop runs under PP)
#
# Usage (from the repo root, venv active):
#   bash benchmark/training_free_loop/pp_checks.sh
#
# Knobs: MODEL (openai/gpt-oss-20b), HANDOFF_CONFIG and INNER_CONFIG (loop
# configs; defaults [9,12) and [12,15) for a 24-layer model split 12/12),
# MEM_FRACTION (0.35), PORT (31000; uses PORT and PORT+1), MAX_NEW_TOKENS
# (256), STARTUP_TIMEOUT (1200 s), OUT_DIR.

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
MODEL="${MODEL:-openai/gpt-oss-20b}"
cfg() { printf '{"start":%s,"end":%s,"k":2,"mode":"block","anchor_beta":0.35,"decode_mode":"full","cache_strategy":"last_iteration"}' "$1" "$2"; }
HANDOFF_CONFIG="${HANDOFF_CONFIG:-$(cfg 9 12)}"
INNER_CONFIG="${INNER_CONFIG:-$(cfg 12 15)}"
MEM_FRACTION="${MEM_FRACTION:-0.35}"
PORT="${PORT:-31000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1200}"
PYTHON="${PYTHON:-python}"
OUT_DIR="${OUT_DIR:-results/pp_checks/$(basename "$MODEL")_$(date +%Y%m%d_%H%M%S)}"
mkdir -p "$OUT_DIR"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"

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

start() {  # $1 = port, $2 = log name, rest = extra server args
  local port="$1" name="$2"; shift 2
  local cmd=("$PYTHON" -m sglang.launch_server --model-path "$MODEL"
    --host 127.0.0.1 --port "$port" --disable-radix-cache
    --mem-fraction-static "$MEM_FRACTION" "$@")
  printf '%q ' "${cmd[@]}" > "$OUT_DIR/$name.log.cmd"
  CUDA_VISIBLE_DEVICES=0,1 setsid "${cmd[@]}" > "$OUT_DIR/$name.log" 2>&1 < /dev/null &
  PIDS+=("$!")
}

wait_healthy() {  # $1 = port; the newest server answers /health, or fail
  local port="$1" waited=0 pid
  while ! curl -sf "http://127.0.0.1:$port/health" > /dev/null; do
    for pid in ${PIDS[@]+"${PIDS[@]}"}; do
      kill -0 "$pid" 2>/dev/null || { log "ERROR: a server exited during startup (see $OUT_DIR/*.log)"; FAILED=1; return 1; }
    done
    (( waited >= STARTUP_TIMEOUT )) && { log "ERROR: port $port not healthy after ${STARTUP_TIMEOUT}s"; FAILED=1; return 1; }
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
  start "$PORT" "${name}_a" ${left[@]+"${left[@]}"}
  if wait_healthy "$PORT"; then
    start "$((PORT + 1))" "${name}_b" ${right[@]+"${right[@]}"}
    if wait_healthy "$((PORT + 1))"; then
      "$PYTHON" benchmark/training_free_loop/compare_greedy.py \
        --ports "$PORT" "$((PORT + 1))" --max-new-tokens "$MAX_NEW_TOKENS" \
        > "$OUT_DIR/$name.txt" 2>&1
      log "$name: $(grep -h "identical across servers\|WARNING\|Error\|error" "$OUT_DIR/$name.txt" | tail -n 2 | tr "\n" " ")"
      log "$name: first divergence at chars: $(grep -o "at char [0-9]*" "$OUT_DIR/$name.txt" | awk '{print $3}' | sort -n | tr "\n" " ")"
    fi
  fi
  stop_servers
}

{
  echo "model: $MODEL"
  echo "handoff_config: $HANDOFF_CONFIG"
  echo "inner_config: $INNER_CONFIG"
  echo "mem_fraction_static: $MEM_FRACTION"
  echo "git_head: $(git rev-parse HEAD)"
} | tee "$OUT_DIR/info.txt"

PP2=(--pp-size 2)
pair 0_baseline_pp1_vs_pp2 "identical (rare late divergence ok)" \
  -- "${PP2[@]}"
pair 1_handoff_pp1_vs_pp2 "same agreement as pair 0" \
  --training-free-loop "$HANDOFF_CONFIG" -- "${PP2[@]}" --training-free-loop "$HANDOFF_CONFIG"
pair 2_inner_pp1_vs_pp2 "same agreement as pair 0" \
  --training-free-loop "$INNER_CONFIG" -- "${PP2[@]}" --training-free-loop "$INNER_CONFIG"
pair 3_baseline_vs_loop_pp2 "mostly DIFFERENT" \
  "${PP2[@]}" -- "${PP2[@]}" --training-free-loop "$HANDOFF_CONFIG"

# Exit non-zero when a server failed to start (a step wrapper then logs FAIL);
# compare_greedy.py exits 1 on any mismatch, which pair 3 expects, so it does
# not count.
log "done: $OUT_DIR"
cat "$OUT_DIR/SUMMARY.txt"
exit "$FAILED"
