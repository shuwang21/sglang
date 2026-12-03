# Training-free loop on gpt-oss-20b: how to run

Experiments for `--training-free-loop` (arXiv:2605.23872) on
`openai/gpt-oss-20b`. The default configuration:

```json
{"start":12,"end":15,"k":2,"mode":"block","anchor_beta":0.35,"decode_mode":"full"}
```

- The window `[12, 15)` is 0-based and half-open: layers 12, 13 and 14 of 24.
- Iteration k=1 is the model's own pass. The output is the paper's anchored
  update `beta * g(x0) + (1 - beta) * F^K(x0)`.
- KV: every iteration writes its K/V and attends to it, on every attention
  backend; after the update one more pass of the window writes the entry the
  cache keeps, chosen by `cache_strategy`: `first` (default, iteration k=1's
  K/V) or `last` (the window output's). The extra pass costs one more window
  evaluation per looped forward. The paper is inconsistent about its default
  (Appendix N.1 marks `last`, Appendix D calls `first` the robust default and
  finds it better on long CoT), so `last` is worth one control run.
- `mode`: `block` iterates the whole window; `layer` iterates each window
  layer K times before the next (the paper's default for MoE models).
- `decode_mode=full` (the default, and the paper's setting for generation)
  also loops decode tokens. `bypass` loops prefill only (the paper's setting
  for loglikelihood evaluations).

Code: `make_pp_layers` reads `--training-free-loop` and attaches a loop plan
to the decoder stack (`python/sglang/srt/layers/utils/training_free_loop.py`);
`GptOssModel.forward` runs the stack through
`python/sglang/srt/layers/utils/layer_runner.py`, which executes the plan.
Only gpt-oss is allowed; other models fail at startup. CPU tests:
`test/registered/unit/layers/test_training_free_loop.py`.

The AIME tables below were measured with the earlier hook implementation
(branch `shuwang/training-free-loop`). Section 3c checks that this
implementation produces the same tokens before reusing them.

Results before this branch (AIME 2024/2025 low +7.9/+8.7, MMLU-Pro medium
+0.76) were measured with the per-model implementation on `shuwang/looped`,
which sits on an older sglang. Re-measure here before comparing new arms
against them.

## Quick path: one short allocation with `run_session.sh`

**Block vs layer mode.** Same task file, one session per mode; only
`LOOP_CONFIG` changes (the baseline arm is identical in both):

```bash
. ~/env.sh && TASKS_FILE=benchmark/training_free_loop/tasks/aime24_low_s64.txt bash benchmark/training_free_loop/run_session.sh
```

```bash
. ~/env.sh && LOOP_CONFIG='{"start":12,"end":15,"k":2,"mode":"layer","anchor_beta":0.35,"decode_mode":"full"}' TASKS_FILE=benchmark/training_free_loop/tasks/aime24_low_s64.txt bash benchmark/training_free_loop/run_session.sh
```

Machines are lent for at most 4 hours and their disks are wiped afterwards.
`run_session.sh` runs the whole session unattended:

- **2 or more GPUs:** the baseline and loop arms run at the same time. The
  first half of the GPUs each run a baseline server, the second half a loop
  server (one server per GPU, ports `PORT`, `PORT+1`, ...), and each arm's
  eval spreads its requests over its servers. With 4 GPUs: baseline on GPUs
  0 and 1, loop on GPUs 2 and 3.
- **1 GPU:** baseline first, then loop, on the same GPU.

The servers use exactly the flags of sections 1 and 2.

**Cut-off safe.** The eval runs (question, seed) pairs in a fixed hashed
order, so whatever finished is a uniform random subset of the questions. This
matters because MMLU-Pro is sorted by category: `--limit 500` alone picks 500
business questions. The paired report covers the questions both arms
finished, and says so when the run is incomplete. While the evals run, the
report and the tarball are refreshed every `REPORT_EVERY_MIN` (10) minutes.

**Shared GPU nodes: no credentials on the box.** The nodes are shared
between tenants. Leave no GitHub or Hugging Face token on them: no
`hf auth login`, no git credential helper, no `gh`. Run no coding agents
there. Everything below works without credentials:

- gpt-oss-20b and MMLU-Pro are not gated, so they download anonymously.
- Results are pulled from your laptop over ssh and committed there.

```bash
# on the node, after section 0 (venv active, HF_HOME set); for a 4h allocation
TIME_BUDGET_MIN=200 bash benchmark/training_free_loop/run_session.sh
```

`TIME_BUDGET_MIN` stops the evals that many minutes after the start and
writes the final report, leaving time to pull the results before the
allocation ends. With 1 GPU, the baseline gets half of what is left when it
starts, so the loop arm gets as much time.

Before any server starts, the script loads every task's dataset, so a data
problem fails within seconds. Servers bind to 127.0.0.1 only.

Default tasks:

| GPUs | task |
| --- | --- |
| 2+ | all of MMLU-Pro (12,032 questions), medium effort, seed 0 |
| 1 | `--per-category 36` (504 questions, all 14 categories), medium effort, seeds 0 and 1 |

The full run does not finish in 4h; it is meant to be cut off by the time
budget. Other knobs (see the header of `run_session.sh`): `GPUS` (default:
all GPUs), `CONCURRENCY` (in-flight requests per server, default 64), `PORT`.

To run a different plan, put one task per line in a file,
`<name>|<eval_gptoss.py run args>`, and pass `TASKS_FILE=that_file`.
`--per-category N` takes a fixed pseudo-random N questions from every
category; use it instead of `--limit` on MMLU-Pro.

**Sizing the next session.** The eval prints `req/min` and `out tok/s` per
arm. Use the first 15 minutes to compare concurrencies: run a short task
file at `CONCURRENCY=64` and at `CONCURRENCY=128` (watch the server log's
token usage for KV-cache pressure) and keep the faster one.

**AIME 2024 on one GPU** (`tasks/aime24_low_s5.txt`): 30 problems x 5
seeds at low effort, `max_tokens` 32768, all 150 requests in flight at once
(`--concurrency 150`); baseline first, then loop.

```bash
. ~/env.sh && TASKS_FILE=benchmark/training_free_loop/tasks/aime24_low_s5.txt bash benchmark/training_free_loop/run_session.sh
```

`--dataset aime24` reads `HuggingFaceH4/aime_2024`, `--dataset aime25`
`MathArena/aime_2025`, and `--dataset aime` both (60 problems, the year as
the category, so the report adds a per-year table); none is gated. The prompt
asks for a last line `Answer: N`; `\boxed{N}` is accepted too, and answers
compare as integers ("033" = "33"). With 30 problems the paired tests have
little power: a gain shows up as the 5-seed mean per problem, so read the
per-seed accuracies and the sign test together.

Other AIME task files, all with 64 seeds. Medium effort truncates at 32768
tokens (AIME 2024: 5.3% of baseline vs 8.3% of loop answers, which penalises
the loop), so the medium files for AIME 2025 use 65536; low effort does not
truncate at 32768.

| file | problems | effort | max_tokens |
| --- | --- | --- | ---: |
| `tasks/aime24_low_s64.txt` | AIME 2024 (30) | low | 32768 |
| `tasks/aime24_medium_s64.txt` | AIME 2024 (30) | medium | 32768 |
| `tasks/aime24_medium_s64_64k.txt` | AIME 2024 (30) | medium | 65536 |
| `tasks/aime25_low_s64.txt` | AIME 2025 (30) | low | 32768 |
| `tasks/aime25_medium_s64_64k.txt` | AIME 2025 (30) | medium | 65536 |
| `tasks/aime_low_s64.txt` | AIME 2024 + 2025 (60) | low | 32768 |
| `tasks/aime_medium_s64_64k.txt` | AIME 2024 + 2025 (60) | medium | 65536 |

After a fix to answer extraction (e.g. `Answer: \(25\)` was missed before),
re-score saved runs without a server; the first run keeps
`samples.jsonl.orig`. Work on a copy if `fetch_results.sh --watch` is still
syncing that directory, or rsync will put the old rows back.

```bash
python benchmark/training_free_loop/eval_gptoss.py rescore <baseline_dir> <loop_dir>
```

**GPQA (gated) without a login on the node:**

1. On your laptop, where you are logged in to Hugging Face, export the subset:

   ```bash
   python -c "from datasets import load_dataset as l; l('Idavidrein/gpqa','gpqa_diamond',split='train').to_csv('gpqa_diamond.csv')"
   ```

2. Copy it over: `scp gpqa_diamond.csv <node>:sglang-loop-runner/`.
3. Add a task line to the tasks file:

   ```text
   gpqa_diamond_medium|--dataset gpqa --data-file gpqa_diamond.csv --reasoning-effort medium --seeds 0 1
   ```

GPQA's authors ask that its questions are not published online. The raw
outputs (`samples.jsonl`) often restate the question, so do not push GPQA
sessions to a public repository.

**Getting the results off the node: pull from the laptop.** On your laptop
(macOS Terminal, inside this checkout), run:

```bash
bash benchmark/training_free_loop/fetch_results.sh --watch <you>@<node>
```

**Leave the `--watch` running while a session runs.** It fetches every 10
minutes (`--watch=SEC` to change). Allocations are reclaimed at the end
without warning, the disk is wiped, and anything not fetched is lost.
Without `--watch` it fetches once.

The script does three things:

- It rsyncs `~/sglang-loop-runner/results/gptoss_sessions/` from the node into
  `../looped-sessions/`. Tarballs are skipped.
- It commits every session to the results-only branch `shuwang/looped-results`
  and pushes it with your laptop's own git credentials. The commit goes through
  `push_results.sh`, which uses a temporary index, so this checkout is not
  touched.
- It prints the `SUMMARY.md` paths.

You can run it as often as you like while a session is running, for example
after every task. Pass a second argument if the checkout on the node is not
`~/sglang-loop-runner`.

Read the committed results later:

```bash
git fetch origin shuwang/looped-results
```

```bash
# first time: a separate worktree that holds only results
git worktree add -b shuwang/looped-results ../looped-results origin/shuwang/looped-results
```

```bash
# later
git -C ../looped-results pull
```

If a node can push without a stored token, `PUSH_RESULTS=1` makes
`run_session.sh` push from the node after every report. The default is 0.
The session is also re-packed into `results/gptoss_sessions/session_<time>.tar.gz`
after every report. Each session directory contains:

| path | what it is |
| --- | --- |
| `SUMMARY.md`, `reports/*.md`/`*.json` | baseline-vs-loop reports, the results |
| `runs/<task>/{baseline,loop}/samples.jsonl` | every answer with its raw output, needed to re-analyse later |
| `servers/*.log`, `servers/*.log.cmd` | server logs and the exact launch command (proof the loop config was on) |
| `session_info.txt`, `packages.txt`, `nvidia-smi.txt`, `session.log` | git commit, versions, GPU, timeline |

To have the script upload the tarball itself, set `UPLOAD_CMD`. `{}` is replaced
by the tarball path, for example `UPLOAD_CMD='rclone copy {} myremote:gptoss/'`.

- **Ctrl-C:** the in-flight requests are dropped, the servers are stopped,
  the report is written and the tarball is re-packed.
- **Resume:** rerun with `SESSION_DIR=<that session dir>`. Pairs already
  answered are skipped, and the hashed order continues where it stopped. On a
  new node, first copy the session back from the laptop, then resume it:

  ```bash
  rsync -a ../looped-sessions/session_<time>/ <you>@<node>:sglang-loop-runner/results/gptoss_sessions/session_<time>/
  ```

  ```bash
  # on the node
  SESSION_DIR=results/gptoss_sessions/session_<time> TIME_BUDGET_MIN=200 bash benchmark/training_free_loop/run_session.sh
  ```

`session.log` records how long each run took. Use it to size the next session.

## 0. Environment (GPU node)

A fresh node (empty disk, no system CUDA, no sudo) is set up by one script:

```bash
git clone -b shuwang/training-free-loop-runner https://github.com/shuwang21/sglang.git ~/sglang-loop-runner
```

```bash
bash ~/sglang-loop-runner/benchmark/training_free_loop/setup_node.sh
```

It installs uv and Rust, creates the venv, installs sglang in editable mode with the
dependencies pinned in `python/pyproject.toml`, and fixes the pip-wheel CUDA. The
fixes are:

- `CUDA_HOME` points at the venv's `nvidia/cu13`, which `deep_ep` needs.
- nvcc/crt/nvvm are pinned to 13.0.x, matching the 13.0 runtime headers.
  Otherwise flashinfer fails with "CUDA compiler and CUDA toolkit headers are
  incompatible".
- `lib64` and `libcudart.so` symlinks are added, without which JIT links fail
  with `cannot find -lcudart`.
- The JIT caches are cleared.

It then writes `~/env.sh`, checks the GPUs and nvcc, and downloads the model
and MMLU-Pro. Both are public, so no login is needed. The script is safe to
rerun. In every new shell:

```bash
. ~/env.sh
```

For the manual commands below, also set:

```bash
export MODEL=openai/gpt-oss-20b
export LOOP='{"start":12,"end":15,"k":2,"mode":"block","anchor_beta":0.35,"decode_mode":"full"}'
```

Never log in to Hugging Face on a shared node. GPQA is gated: see "GPQA
(gated) without a login on the node" above.

## 1. Baseline server

```bash
python -m sglang.launch_server --model-path $MODEL --port 30000 \
  --tp-size 1 --attention-backend fa3 --disable-radix-cache \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --log-level info \
  --reasoning-parser gpt-oss
```

`fa3` runs only on SM8x/SM9x (A100, H100, H200). On Blackwell (B200 is
SM100) use `--attention-backend triton` for both servers; `run_session.sh`
picks this on its own (`ATTENTION_BACKEND=auto`).

## 2. Loop server

It is identical to the baseline except for `--training-free-loop`:

```bash
python -m sglang.launch_server --model-path $MODEL --port 30001 \
  --tp-size 1 --attention-backend fa3 --disable-radix-cache \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --log-level info \
  --reasoning-parser gpt-oss \
  --training-free-loop "$LOOP"
```

Notes:

- `--reasoning-parser gpt-oss` is my addition. It only changes how the
  response is split into `reasoning_content` and `content`; it does not change
  the model computation. It is needed for the "reasoning length" column.
  Without it, answer extraction still works (it takes the last `Answer: X` in
  the content), but reasoning length shows `n/a`. Use the same setting on both
  servers.
- With one GPU, run the two servers one after the other on the same card. Two
  servers can share one H200 only if each has `--mem-fraction-static 0.4` or so.
- Look for the `training-free loop: layers [12, 15) ...` line in the server log
  to confirm that the loop server really built the loop plan.

## 3. Sanity checks (before any real numbers)

`eval_gptoss.py run` writes `<output>/samples.jsonl`. The field `output` is the
final content, and `reasoning` is the reasoning text.

### 3a. k=1 must match baseline exactly

With `k <= 1` no plan is built, so the model runs unchanged. Restart the loop server with
`--training-free-loop '{"start":12,"end":15,"k":1}'` and run both servers greedily and
serially. Use `--concurrency 1` so that batching cannot change the numerics.

```bash
for port in 30000 30001; do
  python benchmark/training_free_loop/eval_gptoss.py run \
    --base-url http://127.0.0.1:$port --dataset mmlu_pro --limit 50 \
    --reasoning-effort low --seeds 0 --temperature 0 --max-tokens 4096 \
    --concurrency 1 --output results/gptoss/k1_check_$port
done
```

```bash
python - results/gptoss/k1_check_30000 results/gptoss/k1_check_30001 <<'EOF'
import json, sys
def load(d):
    return {(r["id"], r["seed"]): r for r in map(json.loads, open(f"{d}/samples.jsonl"))}
a, b = load(sys.argv[1]), load(sys.argv[2])
diff = [k for k in a if (a[k].get("reasoning"), a[k].get("output")) != (b[k].get("reasoning"), b[k].get("output"))]
print(f"{len(a)} samples, {len(diff)} differ:", diff[:10])
EOF
```

Expected result: `0 differ`. If anything differs, stop and investigate. The
fallback is supposed to be byte-identical to the original code.

`anchor_beta=1.0` makes the window output g(x0), the plain model's, but it is
a regression check for `cache_strategy=first` only. `last` and
`last_iteration` store looped K/V for the window
layers even at beta=1, so later tokens read a different history and the
generation differs from the baseline by design. beta=1 is also not
bit-identical to the baseline under `first`: the loop hands the next layer a
summed bf16 stream where the plain model adds the residual inside the fused
add+norm, so greedy outputs can diverge late.

### 3b. The loop produces sane text

Restart the loop server with the real `$LOOP`, then:

```bash
python benchmark/training_free_loop/eval_gptoss.py run \
  --base-url http://127.0.0.1:30001 --dataset mmlu_pro --limit 3 \
  --reasoning-effort low --seeds 0 --temperature 0 --max-tokens 2048 \
  --concurrency 1 --output results/gptoss/loop_smoke3
```

```bash
python -c "import json; [print(r['id'], r['predicted'], r['finish_reason'], '\n', (r.get('reasoning') or '')[:600], '\n---\n', r['output'][:400], '\n=====') for r in map(json.loads, open('results/gptoss/loop_smoke3/samples.jsonl'))]"
```

The reasoning and the answer should be readable English, and each output
should end in an `Answer: X` line. Garbage or repeated tokens means the loop or
KV gating is broken. In that case, do not run the eval matrix.

### 3c. Same tokens as the hook implementation

The PR branch `shuwang/training-free-loop-pr` has both implementations on one
upstream base: the hook version at `f0edf5bfca` and the runner version on
top of it (`b5d21385ae`). Comparing those two commits isolates the
implementation; comparing against `shuwang/training-free-loop` would also
change the upstream code. Set each up in its own directory and env file
(the scripts come from the `~/sglang-loop-runner` clone; it needs no install
of its own for this check):

```bash
git clone -b shuwang/training-free-loop-runner https://github.com/shuwang21/sglang.git ~/sglang-loop-runner
COMMIT=f0edf5bfca DIR=~/loop-hook ENV_FILE=~/env-hook.sh bash ~/sglang-loop-runner/benchmark/training_free_loop/setup_node.sh
COMMIT=b5d21385ae DIR=~/loop-runner ENV_FILE=~/env-runner.sh SKIP_DOWNLOAD=1 bash ~/sglang-loop-runner/benchmark/training_free_loop/setup_node.sh
```

Start the same loop config on both, one GPU each, eager first (two tmux
windows):

```bash
. ~/env-hook.sh && CUDA_VISIBLE_DEVICES=0 python -m sglang.launch_server --model-path $MODEL --port 30000 \
  --tp-size 1 --attention-backend fa3 --disable-radix-cache \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --training-free-loop "$LOOP"
```

```bash
. ~/env-runner.sh && CUDA_VISIBLE_DEVICES=1 python -m sglang.launch_server --model-path $MODEL --port 30001 \
  --tp-size 1 --attention-backend fa3 --disable-radix-cache \
  --disable-decode-cuda-graph --disable-prefill-cuda-graph --training-free-loop "$LOOP"
```

With one GPU, start both on `CUDA_VISIBLE_DEVICES=0` and add
`--mem-fraction-static 0.4` to each (gpt-oss-20b is ~13 GB; start the second
only after the first prints "The server is fired up"). Batch size stays 1 on
each server, so sharing the card does not change the numerics.

```bash
python ~/sglang-loop-runner/benchmark/training_free_loop/compare_greedy.py --ports 30000 30001
```

Expected: every prompt identical (batch size 1, both servers on the same
kernels). Run it for each cache strategy and both modes, since they take
different paths:

- `"mode":"block","cache_strategy":"last_iteration"` (the AIME config);
- `"mode":"block","cache_strategy":"first"` (the rewrite pass);
- `"mode":"layer","cache_strategy":"first"`.

Then repeat the first with CUDA graphs on (drop both `--disable-*-cuda-graph`
flags on both servers). Check that the runner server's log has the
`training-free loop: layers [12, 15) ...` line. A difference here is a bug in
one of the two implementations; do not reuse the AIME tables until it is
explained.

## 4. Experiments

There are 2 reasoning efforts (low, medium) × 5 seeds (the default `0 1 2 3 4`)
× {baseline, loop}, with temperature 1.0, top-p 1.0 and max-tokens 16384.

Start with a `--per-category 15` smoke run on every cell, then do the full runs.
Do not use `--limit` alone on MMLU-Pro: the dataset is sorted by category, so
the first N questions are all business.

```bash
run_cell () {  # $1 port, $2 tag (baseline|loop), $3 dataset, $4 effort, rest = extra args
  port=$1; tag=$2; ds=$3; effort=$4; shift 4
  python benchmark/training_free_loop/eval_gptoss.py run \
    --base-url http://127.0.0.1:$port --dataset $ds --reasoning-effort $effort \
    --output results/gptoss/${ds}_${effort}_${tag}${SUFFIX} "$@"
}
```

```bash
# smoke on the baseline server (port 30000)
SUFFIX=_c15; for e in low medium; do run_cell 30000 baseline mmlu_pro $e --per-category 15; done
```

```bash
# smoke on the loop server (port 30001)
SUFFIX=_c15; for e in low medium; do run_cell 30001 loop mmlu_pro $e --per-category 15; done
```

```bash
python benchmark/training_free_loop/eval_gptoss.py summarize \
  results/gptoss/mmlu_pro_low_baseline_c15 results/gptoss/mmlu_pro_low_loop_c15 \
  --output results/gptoss/report_mmlu_pro_low_c15.md
```

Run the full runs the same way, with `SUFFIX=` and no `--per-category`.
Several servers with the same flags can serve one run:
`--base-url http://127.0.0.1:30000 http://127.0.0.1:30002` (`--concurrency` is
per server). For GPQA, use
`--dataset gpqa`, which defaults to `gpqa_main` (448 questions), or add
`--hf-config gpqa_diamond` (198 questions). The diamond subset is the one with
published gpt-oss numbers.

The `run` command resumes. If it is interrupted or some requests error, rerun
the same command with the same `--output`. It refuses to resume into a directory
that was written with different settings.

The report contains:

- Accuracy per seed, with the mean and standard deviation.
- Mean completion tokens and reasoning length.
- Truncation rate (`finish_reason == length`) and extraction-failure rate.
- A sign test and a Wilcoxon test on the per-question mean accuracy over the 5
  seeds.
- An exact McNemar test on seed 0.
- Accuracy per category, with a sign test per category.

A large difference in truncation or extraction failure between baseline and
loop means the accuracy delta is partly a formatting/length effect. Look at
those columns first.

To check whether the gain comes from longer reasoning, run
`analyze_length.py` on the same two directories. It relates each question's
accuracy change to its loop/baseline length ratio, and compares against
seed-vs-seed noise inside each arm when there are two or more seeds:

```bash
python benchmark/training_free_loop/analyze_length.py <baseline_dir> <loop_dir>
```

Seeds: the request `seed` becomes the sampling seed whenever top_k > 1 (the
default top_k is the whole vocabulary), so a seed reproduces its sample. Two
baseline runs of AIME 2025 low (64 seeds, sessions 20261130_180551 and
_182914) agree question for question. Concurrent requests can still diverge
slightly, since batching is not bit-invariant.

### 4a. Which K/V the decode cache keeps (measured)

The decode cache decides how much the loop helps. All rows below use AIME 2025
low, 64 seeds, block [12,15), K=2, beta=0.35, fa3 on one H200 per arm, CUDA
graphs off, radix cache off unless noted. The first three rows ran on one
node and their baselines are identical question for question, so they share
one baseline (0.356). The later rows ran on another node: the baseline mean
is the same but the per-question samples differ, so each row is against its
own session's baseline.

| cache_strategy | a decode token's window K/V that later tokens read | loop acc | vs baseline | Wilcoxon p | sign | completion tokens | session |
| --- | --- | ---: | ---: | ---: | --- | ---: | --- |
| `first` | iteration k=1 (not looped) | 0.390 | +3.4 pp | 0.019 | 18/9 | +7% | 20261130_164713 (aime25 half) |
| `last` | recomputed from the window output | 0.427 | +7.0 pp | 0.004 | 17/7 | +30% | 20261130_182914 |
| `decode_last_iteration` (removed, see below) | iteration k=K (looped) | 0.455 | +9.9 pp | 5e-5 | 24/3 | +28% | 20261130_180551 |
| `last_iteration` | iteration k=K (looped; the prompt too) | **0.459** | **+10.2 pp** (base 0.357) | 8e-5 | 22/4 | +30% | 20261201_005829 |
| `decode_last_iteration` (removed), radix cache on | iteration k=K | 0.442 | +7.5 pp (base 0.368) | 1e-4 | 21/5 | +27% | 20261201_003217 |
| `last_iteration`, TP=2 | iteration k=K | 0.446 | +9.2 pp (base 0.354) | 6e-5 | 21/4 | +30% | 20261201_013923 |
| `last_iteration`, radix cache + CUDA graphs on (serving setup) | iteration k=K | 0.441 | +7.4 pp (base 0.367) | 7e-5 | 23/4 | +30% | 20261201_022227 |

`decode_last_iteration` kept iteration k=1's K/V in prefill and the last
iteration's in decode; it was added only to reproduce the earlier prototype.
Paired loop against loop on the same 30 questions x 64 seeds,
`last_iteration` ties it (+0.4 pp, 10/15, Wilcoxon p=0.64): storing the prompt
looped neither helps nor hurts, and what matters is the generated tokens' K/V.
`last_iteration` follows one rule for every token and needs no rewrite pass,
so `decode_last_iteration` has been removed; its rows stay as history. The
radix-cache row is 2.4 pp below its radix-off counterpart, within the noise
(rough standard error ~2.2 pp). TP=2 against TP=1 for `last_iteration`:
-1.3 pp, 10/19, Wilcoxon p=0.14, so the all-reduce the loop adds at the
window boundary, in place of FlashInfer's all-reduce fusion, does not move
the result. The two nodes' baselines agree (+0.05 pp, p=0.63).

Radix cache, paired on one node:

- the baseline does not move: radix on vs off +1.0 pp, 13/12, p=0.67. The two
  radix-on baselines match on 17 of 30 questions, so they are one sample, not
  two;
- the loop may lose ~1.5 pp (weak evidence): `last_iteration` with radix and
  CUDA graphs vs without, -1.8 pp, 7/15, Wilcoxon p=0.06;
  `decode_last_iteration` with radix only (graphs off) vs without, -1.3 pp,
  8/18, sign p=0.08. Neither is significant alone, but they agree in sign
  and size, and the second has graphs off, so the cause is the radix cache.
  Every AIME prompt shares a ~50-token template; on a hit that prefix enters
  the loop as fixed K/V (see "Prefix semantics" in the PR);
- in the serving setup the loop still gains +7.4 pp (p=7e-5). Decode ran at
  1 to 50+ concurrent requests, all on CUDA graphs, which checks the decode
  graphs at larger batch sizes statistically.

The earlier per-model implementation (`shuwang/looped` at 9c653aefa1, B200,
triton) kept the last iteration's K/V in decode with no rewrite pass and
scored 0.455 (+8.75 pp, 24/3, +31% tokens) on the same task.
`decode_last_iteration` reproduced it on H200, so the hardware and kernels
are not the cause.

Head to head on the same 30 questions:

- `decode_last_iteration` beats `last`: 19/6, sign p=0.015, Wilcoxon p=0.04.
- `decode_last_iteration` beats `first`: 19/4, Wilcoxon p=0.001.
- `last` beats `first`: 17/9, Wilcoxon p=0.03.
- `last_iteration` ties `decode_last_iteration`: +0.4 pp, p=0.64.
- `last_iteration` beats `last`: 19/5, Wilcoxon p=0.009; beats `first`: 20/7,
  p=0.002.

Reading: with `first`, every generated token's history in the window layers is
the un-looped representation, so the loop changes only the current token and
its effect does not carry forward. With `last` or `last_iteration`, the
history is looped too and the effect builds up over the generation, with
longer reasoning. This runs against the paper's default (stash `first`, and
its warning against keeping an intermediate iterate in the cache).
`last_iteration` is also the cheapest: it never runs the rewrite pass. It is
the leading candidate for the default.

Open before changing the default:

- generalisation: AIME 2024, medium effort, GPQA / MMLU-Pro;
- whether the gain is more thinking or better thinking (the loop writes
  ~30% more tokens; compare with baseline at medium effort, or at equal
  token budgets);
- whether the radix cache really costs ~1.5 pp (one more paired run with and
  without `RADIX_CACHE=1`, same config); removing it would need versioned KV.

Run one strategy against baseline with `run_session.sh`:

```bash
LOOP_CONFIG='{"start":12,"end":15,"k":2,"mode":"block","anchor_beta":0.35,"cache_strategy":"last_iteration"}' \
  TASKS_FILE=benchmark/training_free_loop/tasks/aime25_low_s64.txt \
  TIME_BUDGET_MIN=<minutes left minus 25> bash benchmark/training_free_loop/run_session.sh
```

`TP_SIZE=2` runs every server with `--tp-size 2` on consecutive pairs of GPUs;
on two GPUs that is one server, so baseline and loop run one after the other
(about twice the wall time). It checks the extra all-reduce the loop adds to
complete the residual stream at the window boundary.

`RADIX_CACHE=1` and `CUDA_GRAPH=1` switch on the radix cache and SGLang's
default CUDA graphs on both servers (both default to 0, as in every run
above; `session_info.txt` records them). Change one at a time against a run
that has it off, so a difference has one cause.

Compare two loop runs directly (the "baseline" column is the first directory):

```bash
python benchmark/training_free_loop/eval_gptoss.py summarize <loop_dir_A> <loop_dir_B> \
  --output a_vs_b.md --title "A vs B"
```

`summarize` pairs only the questions both directories have, but its
"mean ± std" row covers every row in each directory. When one side has more
questions (e.g. a 60-question `aime` run against a 30-question `aime25` run),
read the paired tests and the per-category table, not that row.

## 5. Check the baseline against public numbers first

Before reading anything into baseline-vs-loop, compare the **baseline** with
OpenAI's published gpt-oss-20b numbers at the same reasoning effort (model card
/ gpt-oss paper). Those numbers are for GPQA Diamond, so use
`--hf-config gpqa_diamond`, or `--data-file gpqa_diamond.csv` on a shared node. MMLU-Pro is not in the card, so use GPQA Diamond
for this check. If the baseline is clearly off, the eval setup is wrong. Fix
that first. Things to check:

- the prompt format
- `reasoning_effort` actually reaching the chat template (completion tokens
  should grow clearly from low to medium)
- the truncation rate at 16384 tokens
- the extraction failure rate
- whether the reasoning parser is on

## Known limitations

- **CUDA graph:** checked. At batch size 1, loop eager vs loop with CUDA
  graphs, greedy, one prompt at a time: 14/16 prompts identical for 256
  tokens, the other 2 diverging after ~150 tokens (bf16 differences between
  graph and eager kernels; `compare_greedy.py`). At larger batch sizes,
  statistically: the `RADIX_CACHE=1 CUDA_GRAPH=1` A/B decoded at 1 to 50+
  concurrent requests on graphs and kept a significant gain. The eval runs
  keep graphs off unless `CUDA_GRAPH=1`.
- **Batch decode:** every A/B decodes in batches (up to 256 requests in flight
  per server) and the gains hold. Greedy outputs under concurrency are not
  bit-reproducible, even on one server, because batching is not
  batch-invariant; compare greedy outputs one prompt at a time.
- **Earlier results:** runs before the KV rewrite existed had prefill
  iterations k>=2 write no KV. On FA3, which reads the new tokens' K/V back
  from the paged cache, those iterations attended over iteration k=1's K/V,
  and decode left the last iteration's K/V in the cache. Rerun them.
- **KV rewrite:** the rewrite pass recomputes the window, so
  the kept K/V equal iteration k=1's up to kernel nondeterminism (e.g. MoE
  reductions); not yet checked on a GPU.
- **Unsupported setups:** `--training-free-loop` with EAGLE3/DFlash aux hidden-state
  capture raises `NotImplementedError`. So does `--enable-two-batch-overlap`
  (it runs layers as split operations, not through the layer runner), and
  forward modes other than prefill / decode / mixed / idle (speculative verify,
  PD prebuilt). `--enable-torch-compile` is rejected at startup until it is
  checked. TP=1 and TP=2 have been run. Mixed and idle batches and
  `decode_mode=bypass` decode take the original path. Speculative decoding is
  rejected at startup.
- **Models:** gpt-oss only (`GptOssForCausalLM`); any other architecture
  raises at startup. Supporting another model means running its decoder stack
  through `run_layer_stack` and adding it to the allowlist; DeepSeek-V4.1 and
  Kimi-K3.1 wait for the LayerBoundary refactor.
