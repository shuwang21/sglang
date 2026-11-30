# gpt-oss eval: aime25_low_s64

- baseline: `/data/shuwang21/home/sglang-loop/results/gptoss_sessions/session_20261130_182914/runs/aime25_low_s64/baseline`
- loop: `/data/shuwang21/home/sglang-loop/results/gptoss_sessions/session_20261130_182914/runs/aime25_low_s64/loop`
- dataset: aime25 {'path': 'MathArena/aime_2025', 'config': None, 'split': 'train'}, limit=None, per_category=None, reasoning_effort=low, temperature=1.0, top_p=1.0, max_tokens=32768
- seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]; paired questions: 2
- **incomplete run: baseline 1306, loop 794 of 990 (question, seed) pairs.** Pairs run in hashed order, so the paired questions are a random subset.

## Accuracy per seed

| seed | baseline | loop | delta |
| ---: | ---: | ---: | ---: |
| 0 | 0.3000 | 0.5000 | +0.2000 |
| 1 | 0.3667 | 0.4333 | +0.0667 |
| 2 | 0.2667 | 0.4667 | +0.2000 |
| 3 | 0.4000 | 0.4667 | +0.0667 |
| 4 | 0.3000 | 0.4333 | +0.1333 |
| 5 | 0.4000 | 0.2667 | -0.1333 |
| 6 | 0.3667 | 0.4333 | +0.0667 |
| 7 | 0.3333 | 0.4828 | +0.1494 |
| 8 | 0.3000 | 0.3667 | +0.0667 |
| 9 | 0.4667 | 0.3793 | -0.0874 |
| 10 | 0.4333 | 0.4643 | +0.0310 |
| 11 | 0.3000 | 0.3793 | +0.0793 |
| 12 | 0.3000 | 0.4444 | +0.1444 |
| 13 | 0.5000 | 0.4333 | -0.0667 |
| 14 | 0.3333 | 0.3929 | +0.0595 |
| 15 | 0.4000 | 0.3103 | -0.0897 |
| 16 | 0.2667 | 0.4483 | +0.1816 |
| 17 | 0.3333 | 0.4643 | +0.1310 |
| 18 | 0.3667 | 0.4074 | +0.0407 |
| 19 | 0.3333 | 0.4615 | +0.1282 |
| 20 | 0.4333 | 0.4615 | +0.0282 |
| 21 | 0.3667 | 0.5200 | +0.1533 |
| 22 | 0.3000 | 0.5217 | +0.2217 |
| 23 | 0.4828 | 0.6087 | +0.1259 |
| 24 | 0.3333 | 0.5652 | +0.2319 |
| 25 | 0.3667 | 0.5789 | +0.2123 |
| 26 | 0.4000 | 0.6316 | +0.2316 |
| 27 | 0.4333 | 0.5882 | +0.1549 |
| 28 | 0.3333 | 0.5333 | +0.2000 |
| 29 | 0.2667 | 0.6000 | +0.3333 |
| 30 | 0.4138 | 0.8750 | +0.4612 |
| 31 | 0.3667 | 0.6000 | +0.2333 |
| 32 | 0.3333 | 1.0000 | +0.6667 |
| mean ± std | 0.3605 ± 0.0624 | 0.5006 ± 0.1424 | +0.1401 |

## Generation statistics

| metric | baseline | loop |
| --- | ---: | ---: |
| mean completion tokens | 1997.4 | 2392.6 |
| mean reasoning tokens | 1366.1 | 1785.4 |
| mean reasoning length (chars) | 3886.0 | 5113.4 |
| truncation rate (finish_reason=length) | 0.0000 | 0.0000 |
| answer extraction failure rate | 0.0153 | 0.0365 |
| request errors (excluded) | 0 | 0 |
| scored rows | 1306 | 794 |

## Paired tests

| test | statistic | p-value |
| --- | --- | ---: |
| sign test, per-question mean over 33 seeds (loop − baseline) | +2 / −0 / =0 | 0.5 |
| Wilcoxon signed-rank (scipy), same differences | W=0.0, n=2 | 0.5 |
| McNemar exact, seed 0 (30 questions) | baseline-only 1 / loop-only 7 | 0.07031 |
