#!/usr/bin/env bash
# Follow-up runs after run_overnight.sh, gpt-oss-20b on a 2-GPU node:
#   1. cache_strategy ablation: first / last / last_iteration, same window
#   2. PP=2 greedy checks (pp_checks.sh)
#   3. k / anchor_beta sweep around the default (k=2, beta=0.35)
# All evals are AIME 2025, low effort, 64 seeds, CUDA graphs on, radix cache
# off, window [12,15) block (the overnight defaults), so the rows compare
# directly with each other.
#
#   cd ~/loop-pr && . ~/env.sh
#   bash benchmark/training_free_loop/run_followup.sh
#
# Same mechanics as run_overnight.sh (step_lib.sh): one step after another,
# a time cap per step, a failed step is logged and the next one starts, a
# rerun skips finished steps. Knob: STEPS (space-separated step names).
#
# Progress: results/followup/progress.log
# Results:  results/gptoss_sessions/session_*  (eval steps)
#           results/pp_checks/*                (PP step)

set -uo pipefail

unset MODEL LOOP_CONFIG TP_SIZE REASONING_PARSER CUDA_GRAPH RADIX_CACHE TASKS_FILE \
  GPUS SESSION_DIR TIME_BUDGET_MIN EXTRA_SERVER_ARGS CONCURRENCY

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
TOOLS="$REPO/benchmark/training_free_loop"
STATE="$REPO/results/followup"
# shellcheck source=step_lib.sh
. "$TOOLS/step_lib.sh"

AIME25="$TOOLS/tasks/aime25_low_s64.txt"
eval_step() {  # $1 step name, $2 loop config
  step "$1" 60 env MODEL=openai/gpt-oss-20b CUDA_GRAPH=1 \
    LOOP_CONFIG="$2" TASKS_FILE="$AIME25" bash "$TOOLS/run_session.sh"
}

log "===== follow-up run, git $(git rev-parse --short HEAD) ====="

# 1. cache_strategy ablation (k=2, beta=0.35).
eval_step cache_last_iteration "$(loop_cfg 12 15 2 0.35 block last_iteration)"
eval_step cache_first          "$(loop_cfg 12 15 2 0.35 block first)"
eval_step cache_last           "$(loop_cfg 12 15 2 0.35 block last)"

# 2. Pipeline parallelism (PP=2).
step pp_checks 60 bash "$TOOLS/pp_checks.sh"

# 3. k / anchor_beta sweep (cache_strategy=last_iteration).
eval_step sweep_k3_b035 "$(loop_cfg 12 15 3 0.35)"
eval_step sweep_k2_b020 "$(loop_cfg 12 15 2 0.2)"
eval_step sweep_k2_b050 "$(loop_cfg 12 15 2 0.5)"

log "===== all steps finished ====="
cat "$PROGRESS"
