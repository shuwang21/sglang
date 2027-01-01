# DeepSeek V4.1 training-free loop: baseline vs loop

Paired evals of DeepSeek-V4.1-Flash with and without a training-free loop, on
the same prompts and seeds. One server per 4 GPUs (TP=EP=4). Decode runs with
CUDA graphs and prefill stays eager.

## Loop

`{"start":18,"end":20,"k":2,"mode":"block","anchor_beta":0,"experimental_mhc":true,"cache_strategy":"last_iteration"}`

The loop covers layers 18 and 19 (0-indexed, of 40). With k=2, it takes two
half-steps toward the window's output: x ← x + (g(x) − x)/2, where g runs both
layers. β=0 means the output comes entirely from that iteration, with no blend
back toward the single-pass output. The KV from the last pass is kept. Every
pass enters with the window's entry pre weights, which the layers above the
window produce. The exit pre is blended with the same β as the residual. The
gpt-oss runs used β=0.35. β=1 matches the baseline only with
`"cache_strategy":"first"`. With `last_iteration`, the KV comes from the
second pass. `select_window.py` picks the width-2 window closest to the
middle that holds no kv, index or candidate source layer and no Engram layer.
This model's source layers are 2, 8, 14 and 20, its index sources also include
24, 28, 32 and 36, and its Engram layers are 1 and 14. Override the window with
`LOOP_CONFIG`.

`"pin_routing":true` keeps each MoE layer's routing from the window's first
pass: later passes reuse its router logits, so the expert ids and weights stay
fixed. The paper does this in layer mode (`"mode":"layer"`). Without it, every
pass routes again from its own input.

## Run

```bash
git clone -b shuwang21/layer-boundary-model https://github.com/shuwang21/sglang.git ~/layer-boundary-model
bash ~/layer-boundary-model/benchmark/training_free_loop/setup_node.sh
. ~/env.sh && cd ~/layer-boundary-model
PROFILE=deepseek-v41 CUDA_GRAPH=1 TASKS_FILE=benchmark/training_free_loop/tasks/aime_s5.txt \
  bash benchmark/training_free_loop/run_session.sh
```

With 8 GPUs, both arms run at once. With 4 GPUs, the baseline runs first and
the loop runs second. `BASELINE_ONLY=1` skips the loop arm. Reports go to
`results/tfl_sessions/session_*/reports/`. Pull them back with
`fetch_results.sh`.

| File | Purpose |
| --- | --- |
| `setup_node.sh` | Sets up a fresh node: uv, Rust, venv, model and data downloads. Needs no credentials. |
| `run_session.sh` | Starts the servers, checks `/server_info`, runs the tasks and writes paired reports. |
| `eval_gptoss.py` | Runs the paired evals (AIME, GPQA Diamond, LiveCodeBench, MMLU-Pro) and the reports. |
| `screen_windows.sh`, `screen_windows.py` | Screens loop configs (`tasks/window_screen.txt`) by teacher-forced likelihood of a finished baseline's right vs wrong answers: one eager server start and a few minutes of prefill per config. |
| `lcb.py` | Loads LiveCodeBench and grades it by running the tests in subprocesses. |
| `knk.py` | Loads Knights and Knaves logic puzzles (`--dataset knk`) and grades the full knight / knave assignment. |
| `bbeh.py` | Loads BIG-Bench Extra Hard (`--dataset bbeh`, logic tasks by default, `--bbeh-tasks` to pick) and grades with the official BBEH matching. |
| `olympiad_physics.py` | Loads OlympiadBench physics (`--dataset olympiad_physics`, 199 text-only single-answer problems) and grades numbers within the problem's error and expressions with math-verify. |
| `tasks/*.txt` | One task per line: `name\|eval_gptoss.py args`. |

## Results (thinking unless noted, max 32k tokens, temperature 0.6, top-p 0.95)

| Task | Baseline | Loop | Δ | Paired p | Truncated (base / loop) |
| --- | ---: | ---: | ---: | ---: | ---: |
| AIME 24+25, 5 seeds | 0.960 | 0.950 | −0.010 | 0.55 | 3.7% / 3.7% |
| GPQA Diamond, 5 seeds | 0.886 | 0.879 | −0.007 | 0.21 | 4.8% / 4.7% |
| LiveCodeBench v5+v6, 3 seeds | 0.872 | 0.876 | +0.004 | 0.61 | 9.4% / 9.1% |
| AIME, reasoning effort 10, 5 seeds | 0.967 | 0.980 | +0.013 | 0.69 | 2.0% / 1.7% |
| AIME, non-thinking, 16 seeds | 0.782 | 0.747 | −0.035 | 0.08 | 0.7% / 1.5% |

The p column is a per-question sign test.

- **No gain on this window.** In thinking mode, most errors are answers cut off
  at 32k, and both arms are cut off at about the same rate. Among answers that
  finish, the two arms score the same (LiveCodeBench hard: 93.5% vs 93.3%).
- **Non-thinking trends worse.** Almost no answers are cut off. The loop's
  extra errors are wrong answers, not truncation.
- **The effort budget had no visible effect.** Budget 10 gave the same length
  and accuracy as the default (75). The recipe's own tiers are low=50, high=75
  and max=100. `tasks/aime_effort_tiers_s3.txt` (with `BASELINE_ONLY=1`) checks
  whether those tiers change the reasoning length.
- **32k is tight.** The recipe's default limit in thinking mode is 65536.

Only one window has been tested so far.
