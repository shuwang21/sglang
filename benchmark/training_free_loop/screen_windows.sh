#!/usr/bin/env bash
# Run screen_windows.py over every config in CONFIGS, one server at a time
# (eager, same flags as run_session.sh for deepseek-v41). Resumable: configs
# whose scores exist are skipped. Run from the repo root, venv active.
#
#   GPUS=1,2,4,7 SAMPLES=results/tfl_sessions/<session>/runs/aime_nothink_s16/baseline/samples.jsonl \
#     bash benchmark/training_free_loop/screen_windows.sh
#
# Env: GPUS (required), SAMPLES (required), OUT (results/tfl_sessions/window_screen,
#      so fetch_results.sh picks it up),
#      CONFIGS (tasks/window_screen.txt), PER_SIDE (4), PORT (30000),
#      PREPARE_ARGS (extra prepare flags, e.g. "--dataset livecodebench
#      --categories hard"; SAMPLES may list several files, space-separated),
#      MODEL (deepseek-ai/DeepSeek-V4.1-Flash-1017), STARTUP_TIMEOUT (2400)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
TOOLS="$REPO/benchmark/training_free_loop"
: "${GPUS:?set GPUS, e.g. GPUS=1,2,4,7}" "${SAMPLES:?set SAMPLES to the baseline samples.jsonl}"
OUT="${OUT:-results/tfl_sessions/window_screen}"
CONFIGS="${CONFIGS:-$TOOLS/tasks/window_screen.txt}"
PER_SIDE="${PER_SIDE:-4}"
PORT="${PORT:-30000}"
MODEL="${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-2400}"
URL="http://127.0.0.1:$PORT"
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$OUT/scores" "$OUT/servers"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$OUT/screen.log"; }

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

while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  name="${line%%|*}"; loop="${line#*|}"
  if [[ -s "$OUT/scores/$name.jsonl" ]]; then log "$name: done, skipping"; continue; fi
  cmd=(python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT"
    --tp-size 4 --ep-size 4 --attention-backend dsv4 --log-level info --reasoning-parser deepseek-v41
    --trust-remote-code --moe-a2a-backend none --no-enable-decoder-swa-bounded-replay
    --engram-config '{"placement":"cpu"}' --context-length 65536 --max-running-requests 4
    --disable-radix-cache --disable-decode-cuda-graph --disable-prefill-cuda-graph)
  [[ "$loop" != null ]] && cmd+=(--training-free-loop "$loop")
  log "$name: starting server on GPUs $GPUS"
  CUDA_VISIBLE_DEVICES="$GPUS" setsid "${cmd[@]}" > "$OUT/servers/$name.log" 2>&1 < /dev/null &
  SERVER_PID=$!
  t0=$(date +%s)
  until curl -sf "$URL/health" > /dev/null; do
    kill -0 "$SERVER_PID" 2>/dev/null || { log "$name: server died, see $OUT/servers/$name.log"; exit 1; }
    (( $(date +%s) - t0 < STARTUP_TIMEOUT )) || { log "$name: startup timeout"; exit 1; }
    sleep 10
  done
  log "$name: server up after $(( $(date +%s) - t0 ))s"
  if [[ ! -s "$OUT/items.json" ]]; then
    read -r -a samples <<< "$SAMPLES"
    read -r -a prepare_args <<< "${PREPARE_ARGS:-}"
    python "$TOOLS/screen_windows.py" prepare --samples "${samples[@]}" --out "$OUT/items.json" \
      --per-side "$PER_SIDE" --base-url "$URL" "${prepare_args[@]}" 2>&1 | tee -a "$OUT/screen.log"
  fi
  python "$TOOLS/screen_windows.py" score --items "$OUT/items.json" \
    --out "$OUT/scores/$name.jsonl" --base-url "$URL" 2>&1 | tee -a "$OUT/screen.log"
  stop_server
  if [[ -s "$OUT/scores/baseline.jsonl" ]] && (( $(ls "$OUT/scores" | wc -l) > 1 )); then
    python "$TOOLS/screen_windows.py" report --dir "$OUT/scores" > "$OUT/report.md"
    cat "$OUT/report.md" | tee -a "$OUT/screen.log"
  fi
done < "$CONFIGS"
log "all configs done -> $OUT/report.md"
