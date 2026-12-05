# Shared helpers for the unattended drivers (run_overnight.sh, run_followup.sh).
# Source it after setting STATE (marker and log directory); it defines
# PROGRESS, log, loop_cfg, gpus_free and step.
#
# step NAME CAP_MIN CMD...  runs CMD under a time cap with the GPUs freed
# before and after, logs START/DONE/CAP/FAIL to $PROGRESS, and writes
# $STATE/NAME.done on success or on hitting the cap, so a rerun skips it.
# STEPS (space-separated names) restricts a run to those steps.

: "${STATE:?set STATE before sourcing step_lib.sh}"
mkdir -p "$STATE"
PROGRESS="$STATE/progress.log"

log() { printf '[%s] %s\n' "$(date '+%m-%d %H:%M')" "$*" | tee -a "$PROGRESS"; }

loop_cfg() {  # $1 start, $2 end, [$3 k=2], [$4 beta=0.35], [$5 mode=block], [$6 cache=last_iteration]
  printf '{"start":%s,"end":%s,"k":%s,"mode":"%s","anchor_beta":%s,"decode_mode":"full","cache_strategy":"%s"}' \
    "$1" "$2" "${3:-2}" "${5:-block}" "${4:-0.35}" "${6:-last_iteration}"
}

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

step() {  # $1 name, $2 time cap (minutes), rest = command (a program, not a shell function)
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
    log "FAIL  $name exit $code after ${mins} min (see $STATE/$name.log)"
  fi
  tail -n 4 "$STATE/$name.log" | sed 's/^/        /' | tee -a "$PROGRESS"
}
