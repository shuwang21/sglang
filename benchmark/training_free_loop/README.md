# DeepSeek V4.1 training-free loop probe

This experiment checks whether reasoning length and AIME accuracy change together.
It needs a local V4.1 checkpoint that fits on one CUDA device. No multi-GPU path
has been validated. Use the same server arguments for all arms.

## Select a window

Check the text config for a contiguous interval excluding `engram_layer_ids`,
`kv_source_layer_ids`, `index_source_layer_ids` and `candidate_source_layer_id`.
Only ratios 0, 1 and 2 are eligible. The server rejects unsupported windows.
The example [2,4) may need to move on your checkpoint.

Euler operates on all residual streams. Every replay uses the window entry's
lagged pre weights. The downstream layer takes the last Euler evaluation's
pre for beta 0 or the first evaluation's pre for beta 1. A KV rewrite does
not change this selection. This is an experimental choice. Intermediate beta
values are unsupported.

## Run one server at a time

From the repository root, set `MODEL` to the checkpoint path. Launch the baseline.

```bash
python -m sglang.launch_server --model-path "$MODEL" \
    --reasoning-parser deepseek-v41 --tp-size 1 --pp-size 1 \
    --cuda-graph-backend-prefill disabled --cuda-graph-backend-decode disabled \
    --no-enable-decoder-swa-bounded-replay
```

In another shell with the same `MODEL`, run a small probe. The first invocation
uses the pinned UNO dataset loader to populate the data directory if needed.

```bash
python -m benchmark.training_free_loop.aime --model "$MODEL" \
    --data-dir /tmp/aime --limit 5 --seeds 42 43 --output baseline.json
```

Restart the server with one additional argument per arm. Keep the window fixed.

| Arm | Value of `--training-free-loop` (single-quote the JSON in the shell) |
| --- | --- |
| Degenerate | `{"experimental_mhc":true,"start":2,"end":4,"k":2,"anchor_beta":1,"cache_strategy":"first"}` |
| Euler | `{"experimental_mhc":true,"start":2,"end":4,"k":2,"anchor_beta":0,"cache_strategy":"last_iteration"}` |
| Rewrite | `{"experimental_mhc":true,"start":2,"end":4,"k":2,"anchor_beta":0,"cache_strategy":"first"}` |

Use a new output file for each arm.

```bash
python -m benchmark.training_free_loop.aime --model "$MODEL" \
    --data-dir /tmp/aime --limit 5 --seeds 42 43 \
    --baseline baseline.json --output euler.json
```

The probe checks the configured loop via `/server_info`. It does not instrument
physical layer execution. Verify degenerate logits and KV behavior separately
before interpreting scores. The grader accepts a final boxed decimal integer
and counts missing answers as incorrect. Inspect invalid and truncated fractions.
Reasoning statistics are null if usage is missing or always zero. Accuracy and
its delta are fractions. Timings include HTTP overhead. Use the full dataset
and multiple seeds to investigate any apparent gain. A small probe alone cannot
establish an improvement.
