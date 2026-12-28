#!/usr/bin/env bash
# Correctness checks for a DeepSeek V4.1 loop config, one server at a time
# (compare_greedy.py --save / --load), same server flags as run_session.sh:
#
#   1. baseline vs loop with anchor_beta=1 and cache_strategy "first": must match
#      (the loop then returns the first pass and keeps its KV).
#   2. LOOP eager vs LOOP with decode CUDA graphs: must match.
#   3. baseline eager vs baseline with decode CUDA graphs: the control for 2. If
#      2 fails and 3 fails too, the gap is not the loop's.
#
# Run from the repo root, venv active. Resumable: saved outputs are reused.
#
#   GPUS=1,2,4,7 LOOP='{"start":9,...}' bash benchmark/training_free_loop/greedy_checks.sh
#
# Env: GPUS (required), LOOP (the loop config under test, required),
#      OUT (results/tfl_sessions/greedy_checks), PORT (30000), MAX_NEW_TOKENS (256),
#      MODEL (deepseek-ai/DeepSeek-V4.1-Flash-1017), STARTUP_TIMEOUT (2400)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
TOOLS="$REPO/benchmark/training_free_loop"
: "${GPUS:?set GPUS, e.g. GPUS=1,2,4,7}" "${LOOP:?set LOOP to the loop config JSON}"
OUT="${OUT:-results/tfl_sessions/greedy_checks}"
PORT="${PORT:-30000}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-256}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-2400}"
URL="http://127.0.0.1:$PORT"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/servers"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/checks.log"; }

# beta=1 + "first" variant of LOOP: same window and k.
IDENTITY=$(python -c 'import json,sys; c=json.loads(sys.argv[1]); c.update(anchor_beta=1.0, cache_strategy="first"); print(json.dumps(c))' "$LOOP")

SERVER_PID=""
stop_server() {
  [[ -n "$SERVER_PID" ]] || return 0
  kill -TERM -- "-$SERVER_PID" 2>/dev/null || true
  for _ in $(seq 30); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$SERVER_PID" 2>/dev/null || true
  wait "$SERVER_PID" 2>/dev/null || true
  SERVER_PID=""
  sleep 5
}
trap stop_server EXIT

run() {  # $1 = name, $2 = eager|graph, $3 = loop JSON or null
  local name="$1" graphs="$2" loop="$3"
  if [[ -s "$OUT/$name.json" ]]; then log "$name: done, skipping"; return; fi
  local cmd=(python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT"
    --tp-size 4 --ep-size 4 --attention-backend dsv4 --log-level info --reasoning-parser deepseek-v41
    --trust-remote-code --moe-a2a-backend none --no-enable-decoder-swa-bounded-replay
    --engram-config '{"placement":"cpu"}' --context-length 65536 --max-running-requests 4
    --disable-radix-cache --disable-prefill-cuda-graph)
  [[ "$graphs" == eager ]] && cmd+=(--disable-decode-cuda-graph)
  [[ "$loop" != null ]] && cmd+=(--training-free-loop "$loop")
  log "$name: starting server ($graphs, loop=$loop)"
  CUDA_VISIBLE_DEVICES="$GPUS" setsid "${cmd[@]}" > "$OUT/servers/$name.log" 2>&1 < /dev/null &
  SERVER_PID=$!
  local t0; t0=$(date +%s)
  until curl -sf "$URL/health" > /dev/null; do
    kill -0 "$SERVER_PID" 2>/dev/null || { log "$name: server died, see $OUT/servers/$name.log"; exit 1; }
    (( $(date +%s) - t0 < STARTUP_TIMEOUT )) || { log "$name: startup timeout"; exit 1; }
    sleep 10
  done
  log "$name: server up after $(( $(date +%s) - t0 ))s"
  python "$TOOLS/compare_greedy.py" --ports "$PORT" --save "$OUT/$name.json" \
    --max-new-tokens "$MAX_NEW_TOKENS" 2>&1 | tee -a "$OUT/checks.log"
  stop_server
}

compare() {  # $1 = label, $2 $3 = names
  log "== $1: $2 vs $3"
  if python "$TOOLS/compare_greedy.py" --load "$OUT/$2.json" "$OUT/$3.json" 2>&1 | tee -a "$OUT/checks.log"; then
    log "== $1: MATCH"
  else
    log "== $1: DIFFER"
  fi
}

# Graph servers first: check 1 needs only these two.
run baseline_graph graph null
run identity_graph graph "$IDENTITY"
compare "1. beta=1 + first equals baseline" baseline_graph identity_graph
run loop_graph graph "$LOOP"
run loop_eager eager "$LOOP"
compare "2. loop eager equals loop graph" loop_eager loop_graph
run baseline_eager eager null
compare "3. control: baseline eager vs graph" baseline_eager baseline_graph
grep "^\[.*\] == " "$OUT/checks.log" | tail -6
