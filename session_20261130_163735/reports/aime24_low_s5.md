# gpt-oss eval: aime24_low_s5

- baseline: `/data/shuwang21/home/sglang-loop/results/gptoss_sessions/session_20261130_163735/runs/aime24_low_s5/baseline`
- loop: `/data/shuwang21/home/sglang-loop/results/gptoss_sessions/session_20261130_163735/runs/aime24_low_s5/loop`
- dataset: aime24 {'path': 'HuggingFaceH4/aime_2024', 'config': None, 'split': 'train'}, limit=None, per_category=None, reasoning_effort=low, temperature=1.0, top_p=1.0, max_tokens=32768
- seeds: [0, 1, 2, 3, 4]; paired questions: 30

## Accuracy per seed

| seed | baseline | loop | delta |
| ---: | ---: | ---: | ---: |
| 0 | 0.4667 | 0.4333 | -0.0333 |
| 1 | 0.5000 | 0.4333 | -0.0667 |
| 2 | 0.3667 | 0.5667 | +0.2000 |
| 3 | 0.4667 | 0.4333 | -0.0333 |
| 4 | 0.4667 | 0.5667 | +0.1000 |
| mean ± std | 0.4533 ± 0.0506 | 0.4867 ± 0.0730 | +0.0333 |

## Generation statistics

| metric | baseline | loop |
| --- | ---: | ---: |
| mean completion tokens | 1963.9 | 2247.9 |
| mean reasoning tokens | 1349.6 | 1602.1 |
| mean reasoning length (chars) | 3782.4 | 4473.8 |
| truncation rate (finish_reason=length) | 0.0000 | 0.0000 |
| answer extraction failure rate | 0.0067 | 0.0200 |
| request errors (excluded) | 0 | 0 |
| scored rows | 150 | 150 |

## Paired tests

| test | statistic | p-value |
| --- | --- | ---: |
| sign test, per-question mean over 5 seeds (loop − baseline) | +12 / −8 / =10 | 0.5034 |
| Wilcoxon signed-rank (scipy), same differences | W=85.0, n=20 | 0.4517 |
| McNemar exact, seed 0 (30 questions) | baseline-only 6 / loop-only 5 | 1 |
