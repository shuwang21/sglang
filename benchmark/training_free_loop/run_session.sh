#!/usr/bin/env bash
# One-shot baseline-vs-loop session for short-lived GPU allocations, adapted
# from 1df9e787 (shuwang/training-free-loop).
#
# The GPUs are split into consecutive groups of TP_SIZE, one server per group.
# With 2 or more groups the first half serves the baseline and the second half
# the loop, at the same time; with one group, baseline then loop. Every server
# is checked through /server_info before the eval starts.
#
# Usage (from the repo root, venv active; see setup_node.sh for a fresh node):
#   PROFILE=deepseek-v41 DRY_RUN=1 bash benchmark/training_free_loop/run_session.sh
#   PROFILE=deepseek-v41 TIME_BUDGET_MIN=200 bash benchmark/training_free_loop/run_session.sh
#
# Results go to results/tfl_sessions/session_<timestamp>/ (and its tarball).
# Pull them to the laptop with fetch_results.sh. Rerunning with the same
# SESSION_DIR resumes it; changed settings are refused (plan.txt).
#
# Knobs (environment variables, all optional):
#   PROFILE         gpt-oss (default), qwen3 or deepseek-v41
#   MODEL           default per profile; deepseek-v41:
#                   deepseek-ai/DeepSeek-V4.1-Flash-1017
#   LOOP_CONFIG     --training-free-loop JSON. deepseek-v41 default: a width
#                   WINDOW_WIDTH (2) non-source block near the middle, chosen
#                   by select_window.py, k=2, beta=0, last_iteration
#   BASELINE_ONLY   1: baseline servers on every group, no loop arm
#   DRY_RUN         1: print the server commands and exit
#   GPUS            comma-separated GPU ids; default: CUDA_VISIBLE_DEVICES or
#                   every GPU nvidia-smi lists
#   TP_SIZE         default 1; deepseek-v41: 4 (TP=EP=4, so 8 GPUs run both
#                   arms in parallel). V4.1 supports only 1 or 4
#   ATTENTION_BACKEND  default auto (fa3 on SM8x/SM9x, else triton);
#                   deepseek-v41: dsv4
#   CONCURRENCY     in-flight requests per server, default 64; deepseek-v41: 4
#   TASKS_FILE      one task per line, "<name>|<eval_gptoss.py run args>";
#                   default tasks/smoke.txt
#   TIME_BUDGET_MIN stop the evals this many minutes after the start; 0 = none
#   REPORT_EVERY_MIN  refresh reports + tarball while evals run, default 10
#   RADIX_CACHE     0 (default): --disable-radix-cache. 1: radix cache on
#   CUDA_GRAPH      0 (default): eager. 1: CUDA graphs; deepseek-v41 keeps
#                   prefill eager and graphs decode only, in both arms
#   EXTRA_SERVER_ARGS  appended to every server command
#   STARTUP_TIMEOUT seconds to wait for /health, default 1200; deepseek-v41 2400
#   PORT            first server port, default 30000
#   SESSION_DIR     default results/tfl_sessions/session_<timestamp>
#   ARMS            arms to run, in order, when not in parallel; default
#                   "baseline loop". "loop" resumes only the loop arm of a
#                   SESSION_DIR whose baseline is complete
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"

PROFILE="${PROFILE:-gpt-oss}"
PYTHON="${PYTHON:-python}"
TOOLS="$REPO/benchmark/training_free_loop"
DRY_RUN="${DRY_RUN:-0}"
BASELINE_ONLY="${BASELINE_ONLY:-0}"
ARMS="${ARMS:-baseline loop}"
DEFAULT_LOOP_CONFIG='{"start":12,"end":15,"k":2,"mode":"block","anchor_beta":0.35,"decode_mode":"full"}'
case "$PROFILE" in
  gpt-oss) MODEL="${MODEL:-openai/gpt-oss-20b}" ;;
  qwen3) MODEL="${MODEL:-Qwen/Qwen3-8B}" ;;
  deepseek-v41)
    MODEL="${MODEL:-deepseek-ai/DeepSeek-V4.1-Flash-1017}"
    TP_SIZE="${TP_SIZE:-4}"
    CONCURRENCY="${CONCURRENCY:-4}"
    STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-2400}"
    ATTENTION_BACKEND="${ATTENTION_BACKEND:-dsv4}"
    if [[ "$BASELINE_ONLY" == 0 && -z "${LOOP_CONFIG:-}" ]]; then
      DEFAULT_LOOP_CONFIG=$("$PYTHON" "$TOOLS/select_window.py" "$MODEL" "${WINDOW_WIDTH:-2}")
    fi
    ;;
  *) echo "Unknown PROFILE $PROFILE" >&2; exit 1 ;;
esac
LOOP_CONFIG="${LOOP_CONFIG:-$DEFAULT_LOOP_CONFIG}"
if [[ "$BASELINE_ONLY" == 1 ]]; then LOOP_CONFIG=null; fi
PORT="${PORT:-30000}"
CONCURRENCY="${CONCURRENCY:-64}"
TIME_BUDGET_MIN="${TIME_BUDGET_MIN:-0}"
REPORT_EVERY_MIN="${REPORT_EVERY_MIN:-10}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-1200}"
EXTRA_SERVER_ARGS="${EXTRA_SERVER_ARGS:-}"

RADIX_CACHE="${RADIX_CACHE:-0}"
TP_SIZE="${TP_SIZE:-1}"
[[ "$TP_SIZE" =~ ^[1-9][0-9]*$ ]] \
  || { echo "ERROR: TP_SIZE must be a positive integer, got '$TP_SIZE'" >&2; exit 1; }
CUDA_GRAPH="${CUDA_GRAPH:-0}"
for _flag in RADIX_CACHE CUDA_GRAPH DRY_RUN BASELINE_ONLY; do
  [[ "${!_flag}" == 0 || "${!_flag}" == 1 ]] \
    || { echo "ERROR: $_flag must be 0 or 1, got '${!_flag}'" >&2; exit 1; }
done
if [[ "$PROFILE" == gpt-oss ]]; then export SGLANG_ENABLE_JIT_DEEPGEMM="${SGLANG_ENABLE_JIT_DEEPGEMM:-0}"; fi
export PYTHONPATH="$REPO/python${PYTHONPATH:+:$PYTHONPATH}"

# GPUs that exist on this box, as nvidia-smi numbers them ("" without it).
PRESENT_GPUS="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | tr -d ' ' | paste -sd, - || true)"
present() { [[ -z "$PRESENT_GPUS" || ",$PRESENT_GPUS," == *",$1,"* || ! "$1" =~ ^[0-9]+$ ]]; }
if [[ -z "${GPUS:-}" ]]; then
  # Some nodes export CUDA_VISIBLE_DEVICES for more GPUs than they have
  # (e.g. "0,1" with one H200); keep only the ids that exist.
  GPUS=""
  IFS=, read -r -a _wanted <<< "${CUDA_VISIBLE_DEVICES:-}"
  for _gpu in ${_wanted[@]+"${_wanted[@]}"}; do
    _gpu="${_gpu// /}"
    [[ -z "$_gpu" ]] && continue
    if present "$_gpu"; then GPUS="${GPUS:+$GPUS,}$_gpu"
    else echo "WARNING: CUDA_VISIBLE_DEVICES lists GPU $_gpu, which nvidia-smi does not show (present: $PRESENT_GPUS); skipping it" >&2
    fi
  done
  if [[ -n "${CUDA_VISIBLE_DEVICES+x}" && -z "$GPUS" ]]; then
    echo "No allocated GPUs visible" >&2; exit 1
  fi
  GPUS="${GPUS:-${PRESENT_GPUS:-0}}"
fi
IFS=, read -r -a GPU_LIST <<< "${GPUS// /}"
for _gpu in "${GPU_LIST[@]}"; do
  [[ -n "$_gpu" ]] || { echo "Empty GPU id"; exit 1; }
  present "$_gpu" || { echo "ERROR: GPUS=$GPUS includes $_gpu, but nvidia-smi shows only: $PRESENT_GPUS" >&2; exit 1; }
done
if [[ $(printf '%s\n' "${GPU_LIST[@]}" | sort -u | wc -l) -ne ${#GPU_LIST[@]} ]]; then
  echo "Duplicate GPU id" >&2; exit 1
fi
# One server per group of TP_SIZE consecutive GPUs, as "0,1" for TP_SIZE=2.
if (( ${#GPU_LIST[@]} < TP_SIZE )); then
  echo "ERROR: TP_SIZE=$TP_SIZE needs $TP_SIZE GPUs, have ${#GPU_LIST[@]} (GPUS=$GPUS)" >&2
  exit 1
fi
GPU_GROUPS=()
for (( _i = 0; _i + TP_SIZE <= ${#GPU_LIST[@]}; _i += TP_SIZE )); do
  _group="${GPU_LIST[*]:_i:TP_SIZE}"
  GPU_GROUPS+=("${_group// /,}")
done
IDLE_GPUS=("${GPU_LIST[@]:${#GPU_GROUPS[@]}*TP_SIZE}")
if [[ "$BASELINE_ONLY" == 1 ]]; then
  BASE_GPUS=("${GPU_GROUPS[@]}")
  LOOP_GPUS=(disabled)
  PARALLEL=0
elif (( ${#GPU_GROUPS[@]} >= 2 )); then
  half=$(( ${#GPU_GROUPS[@]} / 2 ))
  BASE_GPUS=("${GPU_GROUPS[@]:0:half}")
  LOOP_GPUS=("${GPU_GROUPS[@]:half:half}")
  (( ${#GPU_GROUPS[@]} % 2 )) && IDLE_GPUS+=("${GPU_GROUPS[${#GPU_GROUPS[@]}-1]}")
  PARALLEL=1
else
  BASE_GPUS=("${GPU_GROUPS[0]}")
  LOOP_GPUS=("${GPU_GROUPS[0]}")
  PARALLEL=0
fi

ATTENTION_BACKEND="${ATTENTION_BACKEND:-auto}"
if [[ "$ATTENTION_BACKEND" == auto ]]; then
  GPU_CAP="$(nvidia-smi -i "${GPU_LIST[0]}" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' ' || true)"
  case "$GPU_CAP" in
    8.*|9.*|"") ATTENTION_BACKEND=fa3 ;;  # "" = no nvidia-smi: keep the old default
    *) ATTENTION_BACKEND=triton ;;
  esac
fi

TASKS_FILE="${TASKS_FILE:-$TOOLS/tasks/smoke.txt}"
if [[ -n "${TASKS_FILE:-}" ]]; then
  TASKS=()
  while IFS= read -r line || [[ -n "$line" ]]; do
    [[ -z "${line// }" || "$line" == \#* ]] && continue
    TASKS+=("$line")
  done < "$TASKS_FILE"
fi

(( ${#TASKS[@]} )) || { echo "Empty task file"; exit 1; }
for task in "${TASKS[@]}"; do
  [[ "$task" =~ ^[a-zA-Z0-9_-]+[|].+ ]] || { echo "Invalid task: $task"; exit 1; }
done
SESSION_DIR="${SESSION_DIR:-results/tfl_sessions/session_$(date +%Y%m%d_%H%M%S)}"
EVAL="$TOOLS/eval_gptoss.py"
if [[ "$PROFILE" == deepseek-v41 && "$TP_SIZE" != 1 && "$TP_SIZE" != 4 ]]; then
  echo "DeepSeek V4.1 requires TP=EP=4 or 1" >&2; exit 1
fi
if [[ "$BASELINE_ONLY" == 0 ]]; then
  "$PYTHON" - "$PROFILE" "$LOOP_CONFIG" <<'EOF'
import json, sys
c=json.loads(sys.argv[2])
if c.get("k",2)<2 or not 0<=c["start"]<c["end"]:
    sys.exit("Expected k>=2 and a nonempty loop window")
if sys.argv[1]=="deepseek-v41" and not c.get("experimental_mhc"):
    sys.exit("V4.1 requires experimental_mhc=true")
if not 0<=c.get("anchor_beta",0)<=1:
    sys.exit("Expected anchor_beta in [0, 1]")
EOF
fi
if [[ "$DRY_RUN" == 0 ]]; then
  command -v setsid >/dev/null || { echo "Install util-linux for setsid"; exit 1; }
  mkdir -p "$SESSION_DIR"/{runs,reports,servers}
  SESSION_DIR="$(cd "$SESSION_DIR" && pwd)"
  TARBALL="$SESSION_DIR.tar.gz"
  plan=$(printf '%s\n' "$PROFILE" "$MODEL" "$TP_SIZE" "$LOOP_CONFIG" "$CUDA_GRAPH" "$RADIX_CACHE" \
    "$ATTENTION_BACKEND" "$EXTRA_SERVER_ARGS" "${TASKS[@]}")
  if [[ -f "$SESSION_DIR/plan.txt" && "$plan" != "$(cat "$SESSION_DIR/plan.txt")" ]]; then
    echo "Session settings changed. Choose a new SESSION_DIR." >&2; exit 1
  fi
  printf '%s\n' "$plan" > "$SESSION_DIR/plan.txt"
  exec > >(tee -a "$SESSION_DIR/session.log") 2>&1
fi
SERVER_PIDS=()
SERVER_PORTS=()
SERVER_LOGS=()
EVAL_PIDS=()
T0=$(date +%s)
DEADLINE=0
(( TIME_BUDGET_MIN > 0 )) && DEADLINE=$(( T0 + TIME_BUDGET_MIN * 60 ))

log() { printf '[%s +%dm] %s\n' "$(date +%H:%M:%S)" $(( ($(date +%s) - T0) / 60 )) "$*"; }

pack() {
  # Re-pack the whole session (small: jsonl + logs + reports) into one file.
  tar czf "$TARBALL.tmp" -C "$(dirname "$SESSION_DIR")" "$(basename "$SESSION_DIR")" \
    && mv "$TARBALL.tmp" "$TARBALL"
  log "packed -> $TARBALL ($(du -h "$TARBALL" | cut -f1))"
}

report() {  # $1 = task name; paired report from whatever both arms have so far
  local name="$1" run="$SESSION_DIR/runs/$1"
  [[ -s "$run/baseline/samples.jsonl" && -s "$run/loop/samples.jsonl" ]] || return 0
  "$PYTHON" "$EVAL" summarize "$run/baseline" "$run/loop" \
    --output "$SESSION_DIR/reports/$name.md" --title "$name" > /dev/null \
    && log "report: reports/$name.md" \
    || { log "WARNING: summarize $name failed"; return 1; }
  cat "$SESSION_DIR"/reports/*.md > "$SESSION_DIR/SUMMARY.md" 2>/dev/null || true
}

port_free() {  # $1 = port
  "$PYTHON" - "$1" <<'EOF'
import socket, sys
s = socket.socket()
# Like the server (uvicorn sets SO_REUSEADDR): TIME_WAIT leftovers from client
# connections do not block a new listener, only a live one does.
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", int(sys.argv[1])))
except OSError:
    sys.exit(1)
EOF
}

healthy() {  # $1 = port
  "$PYTHON" - "$1" <<'EOF'
import sys, urllib.request
try:
    with urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=5) as r:
        sys.exit(0 if r.status == 200 else 1)
except Exception:
    sys.exit(1)
EOF
}

alive() {  # running and not a zombie
  local state
  state=$(ps -o stat= -p "$1" 2>/dev/null || true)
  [[ -n "$state" && "$state" != Z* ]]
}

stop_servers() {
  (( ${#SERVER_PIDS[@]} )) || return 0
  local pid port
  log "stopping ${#SERVER_PIDS[@]} server(s) (pids ${SERVER_PIDS[*]})"
  for pid in "${SERVER_PIDS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  for _ in $(seq 60); do
    local any=0
    for pid in "${SERVER_PIDS[@]}"; do alive "$pid" && any=1; done
    (( any )) || break
    sleep 1
  done
  for pid in "${SERVER_PIDS[@]}"; do
    kill -KILL -- "-$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  for port in "${SERVER_PORTS[@]}"; do
    local freed=0
    for _ in $(seq 60); do port_free "$port" && { freed=1; break; }; sleep 1; done
    (( freed )) || log "WARNING: port $port still busy after 60s"
  done
  SERVER_PIDS=(); SERVER_PORTS=(); SERVER_LOGS=()
}

start_server() {  # $1 = baseline|loop, $2 = gpu, $3 = port, $4 = log file
  local mode="$1" gpu="$2" port="$3" logfile="$4"
  local cmd=("$PYTHON" -m sglang.launch_server --model-path "$MODEL"
    --host 127.0.0.1 --port "$port"
    --tp-size "$TP_SIZE" --attention-backend "$ATTENTION_BACKEND"
    --log-level info --reasoning-parser "$PROFILE")
  if [[ "$PROFILE" == deepseek-v41 ]]; then
    cmd+=(--trust-remote-code --ep-size "$TP_SIZE" --moe-a2a-backend none --no-enable-decoder-swa-bounded-replay
          --engram-config '{"placement":"cpu"}' --context-length 65536 --max-running-requests "$CONCURRENCY")
  fi
  [[ "$RADIX_CACHE" == 1 ]] || cmd+=(--disable-radix-cache)
  if [[ "$CUDA_GRAPH" == 0 ]]; then
    cmd+=(--disable-decode-cuda-graph --disable-prefill-cuda-graph)
  elif [[ "$PROFILE" == deepseek-v41 ]]; then
    # The V4.1 loop supports decode graphs only. Both arms use the same graphs.
    cmd+=(--disable-prefill-cuda-graph)
  fi
  [[ "$mode" == loop ]] && cmd+=(--training-free-loop "$LOOP_CONFIG")
  if [[ -n "$EXTRA_SERVER_ARGS" ]]; then
    local extra
    read -r -a extra <<< "$EXTRA_SERVER_ARGS"
    cmd+=("${extra[@]}")
  fi

  if [[ "$DRY_RUN" == 1 ]]; then
    printf 'CUDA_VISIBLE_DEVICES=%s ' "$gpu"; printf '%q ' "${cmd[@]}"; echo
    return
  fi
  for _ in $(seq 30); do port_free "$port" && break; sleep 2; done
  port_free "$port" || { echo "Busy port $port"; exit 1; }
  { echo "CUDA_VISIBLE_DEVICES=$gpu"; printf '%q ' "${cmd[@]}"; echo; } > "$logfile.cmd"
  log "starting $mode server on GPU $gpu, port $port -> $logfile"
  CUDA_VISIBLE_DEVICES="$gpu" setsid "${cmd[@]}" > "$logfile" 2>&1 < /dev/null &
  SERVER_PIDS+=("$!"); SERVER_PORTS+=("$port"); SERVER_LOGS+=("$logfile")
}

wait_servers() {  # every started server healthy, or fail
  local waited=0 i
  while :; do
    local ready=0
    for i in "${!SERVER_PIDS[@]}"; do
      if healthy "${SERVER_PORTS[$i]}"; then
        ready=$((ready + 1))
      elif ! alive "${SERVER_PIDS[$i]}"; then
        log "ERROR: server on port ${SERVER_PORTS[$i]} exited during startup; last lines of ${SERVER_LOGS[$i]}:"
        tail -n 40 "${SERVER_LOGS[$i]}"
        stop_servers
        return 1
      fi
    done
    (( ready == ${#SERVER_PIDS[@]} )) && break
    if (( waited >= STARTUP_TIMEOUT )); then
      log "ERROR: servers not healthy after ${STARTUP_TIMEOUT}s"
      stop_servers
      return 1
    fi
    sleep 5; waited=$((waited + 5))
  done
  log "${#SERVER_PIDS[@]} server(s) ready after ${waited}s"
}

start_arm() {  # $1 = mode, $2 = task name, $3 = eval args, rest = ports
  local mode="$1" name="$2" args="$3"; shift 3
  local urls=() port expected=null
  [[ "$mode" == baseline ]] || expected="$LOOP_CONFIG"
  for port in "$@"; do urls+=("http://127.0.0.1:$port"); done
  log "eval $name / $mode on ${#urls[@]} server(s)"
  # Lines are prefixed with the arm, since both arms share session.log.
  local eval_args
  read -r -a eval_args <<< "$args"
  "$PYTHON" "$EVAL" run --base-url "${urls[@]}" --concurrency "$CONCURRENCY" \
    "${eval_args[@]}" --profile "$PROFILE" --expected-loop "$expected" --output "$SESSION_DIR/runs/$name/$mode" \
    > >(awk -v p="[$mode] " '{ print p $0; fflush() }') 2>&1 &
  EVAL_PIDS+=("$!")
}

stop_evals() {
  (( ${#EVAL_PIDS[@]} )) || return 0
  local pid
  for pid in "${EVAL_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${EVAL_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  EVAL_PIDS=()
}

wait_evals() {  # $1 = task name, $2 = deadline (epoch s, 0 = none); 1 if cut off
  local name="$1" deadline="$2" last pid
  last=$(date +%s)
  while :; do
    local running=0
    for pid in "${EVAL_PIDS[@]}"; do alive "$pid" && running=1; done
    (( running )) || break
    if (( deadline > 0 && $(date +%s) >= deadline )); then
      log "time budget reached: stopping evals"
      stop_evals
      return 1
    fi
    if (( $(date +%s) - last >= REPORT_EVERY_MIN * 60 )); then
      report "$name" || true; pack; last=$(date +%s)
    fi
    sleep 3
  done
  local failed=0
  for pid in "${EVAL_PIDS[@]}"; do wait "$pid" || failed=1; done
  EVAL_PIDS=()
  if (( failed )); then log "ERROR: an eval of $name failed"; exit 1; fi
  return 0
}

on_exit() {
  local code=$?
  stop_evals
  stop_servers
  for task in "${TASKS[@]}"; do report "${task%%|*}" || true; done
  pack || true
  log "exit code $code; session dir $SESSION_DIR"
  log "pull it from the laptop: bash benchmark/training_free_loop/fetch_results.sh <you>@<node>"
}
if [[ "$DRY_RUN" == 1 ]]; then
  echo "profile=$PROFILE loop=$LOOP_CONFIG tasks=${TASKS[*]}"
  port="$PORT"
  for gpu in "${BASE_GPUS[@]}"; do start_server baseline "$gpu" "$port" /dev/null; port=$((port+1)); done
  if [[ "$BASELINE_ONLY" == 0 ]]; then
    if (( ! PARALLEL )); then port="$PORT"; fi
    for gpu in "${LOOP_GPUS[@]}"; do start_server loop "$gpu" "$port" /dev/null; port=$((port+1)); done
  fi
  exit 0
fi
trap on_exit EXIT
trap 'exit 130' INT TERM
# ssh disconnect outside tmux: the terminal (and the tee into session.log)
# goes away, so log straight to the file, then clean up like Ctrl-C.
# Without this, bash dies on SIGHUP and the setsid'd servers keep the GPUs.
trap 'exec >> "$SESSION_DIR/session.log" 2>&1; exit 129' HUP

# --------------------------------------------------------------------------
# Session metadata (what was run, on which commit and machine)
# --------------------------------------------------------------------------
{
  echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host: $(hostname)"
  echo "git_head: $(git rev-parse HEAD)"
  echo "git_branch: $(git rev-parse --abbrev-ref HEAD)"
  echo "git_status:"; git status --porcelain
  echo "profile: $PROFILE"
  echo "model: $MODEL"
  echo "training_free_loop: $LOOP_CONFIG"
  echo "SGLANG_ENABLE_JIT_DEEPGEMM=${SGLANG_ENABLE_JIT_DEEPGEMM:-default}"
  echo "GPUS=$GPUS TP_SIZE=$TP_SIZE (parallel=$PARALLEL; baseline ${BASE_GPUS[*]}; loop ${LOOP_GPUS[*]})"
  echo "CONCURRENCY=$CONCURRENCY per server; TIME_BUDGET_MIN=$TIME_BUDGET_MIN"
  echo "RADIX_CACHE=$RADIX_CACHE CUDA_GRAPH=$CUDA_GRAPH"
  echo "ATTENTION_BACKEND=$ATTENTION_BACKEND (GPU compute capability ${GPU_CAP:-n/a})"
  echo "HF_HOME=${HF_HOME:-<unset>}"
  echo "tasks:"; printf '  %s\n' "${TASKS[@]}"
  echo "python: $("$PYTHON" --version 2>&1)"
} > "$SESSION_DIR/session_info.txt"
"$PYTHON" - > "$SESSION_DIR/packages.txt" <<'EOF'
from importlib.metadata import distributions
print("\n".join(sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata["Name"]}, key=str.lower)))
EOF
nvidia-smi > "$SESSION_DIR/nvidia-smi.txt" 2>&1 || true
if (( ${#IDLE_GPUS[@]} )); then
  log "WARNING: GPU(s) ${IDLE_GPUS[*]} stay idle (TP_SIZE=$TP_SIZE, ${#GPU_LIST[@]} GPUs)"
fi
if [[ "$BASELINE_ONLY" == 1 ]]; then
  log "Baseline only on ${BASE_GPUS[*]}"
elif (( PARALLEL )); then
  log "session $SESSION_DIR, ${#TASKS[@]} task(s); baseline on GPUs ${BASE_GPUS[*]}, loop on GPUs ${LOOP_GPUS[*]}, in parallel"
else
  log "session $SESSION_DIR, ${#TASKS[@]} task(s); one server on GPU(s) ${BASE_GPUS[0]} (TP_SIZE=$TP_SIZE): baseline, then loop"
fi
log "attention backend: $ATTENTION_BACKEND (GPU compute capability ${GPU_CAP:-n/a})"

# --------------------------------------------------------------------------
# Preflight: fail in seconds, not after an hour
# --------------------------------------------------------------------------
"$PYTHON" -c "import sglang, datasets" \
  || { log "ERROR: sglang/datasets not importable in this venv"; exit 1; }
for task in "${TASKS[@]}"; do
  name="${task%%|*}"; args="${task#*|}"
  log "preflight dataset: $name"
  read -r -a eval_args <<< "$args"
  "$PYTHON" "$EVAL" run --prepare-only "${eval_args[@]}" --profile "$PROFILE" \
    || { log "ERROR: dataset for $name failed to load (gated GPQA needs a local --data-file)"; exit 1; }
done

# --------------------------------------------------------------------------
# Tasks
# --------------------------------------------------------------------------
start_group() {  # $1 = mode, rest = GPU groups ("0" or "0,1"); one server per group
  local mode="$1" gpu port; shift
  GROUP_PORTS=()
  for gpu in "$@"; do
    port=$(( PORT + ${#SERVER_PIDS[@]} ))
    start_server "$mode" "$gpu" "$port" "$SESSION_DIR/servers/${CURRENT_TASK}_${mode}_gpu${gpu//,/-}.log"
    GROUP_PORTS+=("$port")
  done
}

failed=0
for task in "${TASKS[@]}"; do
  name="${task%%|*}"; args="${task#*|}"
  CURRENT_TASK="$name"
  if (( DEADLINE > 0 && $(date +%s) >= DEADLINE )); then
    log "time budget used up; skipping $name"; break
  fi
  t=$(date +%s)
  if [[ "$BASELINE_ONLY" == 1 ]]; then
    cut=0
    start_group baseline "${BASE_GPUS[@]}"
    wait_servers || { failed=1; break; }
    start_arm baseline "$name" "$args" "${GROUP_PORTS[@]}"
    wait_evals "$name" "$DEADLINE" || cut=1
    stop_servers
  elif (( PARALLEL )); then
    log "=== $name: baseline + loop in parallel ==="
    start_group baseline "${BASE_GPUS[@]}"; base_ports=("${GROUP_PORTS[@]}")
    start_group loop "${LOOP_GPUS[@]}"; loop_ports=("${GROUP_PORTS[@]}")
    wait_servers || { failed=1; break; }
    start_arm baseline "$name" "$args" "${base_ports[@]}"
    start_arm loop "$name" "$args" "${loop_ports[@]}"
    cut=0; wait_evals "$name" "$DEADLINE" || cut=1
    stop_servers
  else
    cut=0
    for mode in $ARMS; do
      log "=== $name / $mode ==="
      start_group "$mode" "${BASE_GPUS[0]}"
      wait_servers || { failed=1; break 2; }
      deadline="$DEADLINE"
      if [[ "$mode" == baseline && "$DEADLINE" -gt 0 ]]; then
        # Leave the loop arm as much time as the baseline gets.
        deadline=$(( $(date +%s) + (DEADLINE - $(date +%s)) / 2 ))
      fi
      start_arm "$mode" "$name" "$args" "${GROUP_PORTS[@]}"
      wait_evals "$name" "$deadline" || cut=1
      stop_servers
      pack
    done
  fi
  log "$name took $(( ($(date +%s) - t) / 60 )) min$( (( cut )) && echo ' (cut off by the time budget)')"
  report "$name" || failed=1
  pack
done

log "all tasks done (failed=$failed)"
[[ -f "$SESSION_DIR/SUMMARY.md" ]] && cat "$SESSION_DIR/SUMMARY.md"
exit "$failed"
