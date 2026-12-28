# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License").

"""Screen loop configs by teacher-forced likelihood instead of full evals.

A full paired eval costs about two hours per loop config; this costs a server
start plus a few minutes of prefill. It reuses a finished baseline run:

1. ``prepare`` picks questions the baseline answered both right and wrong
   (finished, not truncated) and stores, per sampled answer, the prompt token
   ids (rendered by the server's own chat template) plus the answer's ids.
2. ``score`` feeds every prompt + answer to a running server (baseline or
   loop) and records the answer tokens' log-likelihood. Prefill only.
3. ``report`` compares each config with the baseline.

The metric is the per-question margin: mean per-token NLL of the wrong
answers minus that of the right answers. Any perturbation raises the NLL of
the baseline's own samples, so the raw NLL favours doing nothing; the margin
cancels that. A config whose margin grows (positive delta) makes the right
answers relatively more likely, which is what a loop that helps should do.
This is a proxy: check it against configs with known accuracy (e.g. beta 0 vs
0.35 on [18,20)) before trusting the ranking.

    python screen_windows.py prepare --samples .../baseline/samples.jsonl --out items.json
    python screen_windows.py score --items items.json --out scores/loop_15_18.jsonl
    python screen_windows.py report --dir scores --base baseline
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_gptoss as ev  # noqa: E402


def load_rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def select(rows, per_side):
    """(question id -> chosen rows): questions with both right and wrong
    finished answers, up to ``per_side`` of each, lowest seeds first."""

    by_q = defaultdict(lambda: ([], []))
    for r in sorted(rows, key=lambda r: (r["id"], r["seed"])):
        if r.get("error") or r.get("finish_reason") != "stop":
            continue
        by_q[r["id"]][0 if r["correct"] else 1].append(r)
    return {
        qid: right[:per_side] + wrong[:per_side]
        for qid, (right, wrong) in sorted(by_q.items())
        if right and wrong
    }


def prepare(args):
    url = args.base_url.rstrip("/")
    model = ev.resolve_model(url, None)
    questions, _ = ev.load_questions(
        argparse.Namespace(
            dataset=args.dataset, limit=None, per_category=None,
            categories=args.categories, data_file=args.data_file,
            hf_dataset=None, hf_config=None, split=None,
            lcb_files=args.lcb_files, lcb_start=None, lcb_end=None,
        )
    )
    questions = {q["id"]: q for q in questions}
    rows = [r for path in args.samples for r in load_rows(path)]
    chosen = select(rows, args.per_side)
    items, prompt_ids = [], {}
    for qid, rows in chosen.items():
        if qid not in prompt_ids:
            prompt_ids[qid] = ev._post(
                url + "/tokenize",
                dict(
                    model=model,
                    messages=[{"role": "user", "content": ev.prompt_for(questions[qid])}],
                    chat_template_kwargs={"thinking": args.thinking},
                ),
                timeout=120,
            )["tokens"]
        for r in rows:
            answer = ev._post(
                url + "/tokenize",
                dict(model=model, prompt=r["output"], add_special_tokens=False),
                timeout=120,
            )["tokens"]
            items.append(
                dict(id=qid, seed=r["seed"], correct=r["correct"],
                     prompt_len=len(prompt_ids[qid]), input_ids=prompt_ids[qid] + answer)
            )
    Path(args.out).write_text(json.dumps(dict(samples=args.samples, items=items)))
    n_right = sum(i["correct"] for i in items)
    print(f"{len(chosen)} questions, {n_right} right + {len(items) - n_right} wrong answers, "
          f"{sum(len(i['input_ids']) for i in items)} tokens -> {args.out}")


def score_one(url, item):
    start = item["prompt_len"]
    meta = ev._post(
        url + "/generate",
        dict(
            input_ids=item["input_ids"],
            sampling_params=dict(temperature=0, max_new_tokens=1),
            return_logprob=True,
            logprob_start_len=start,
        ),
        timeout=1800,
    )["meta_info"]
    entries = meta["input_token_logprobs"]
    answer = item["input_ids"][start:]
    # Align on token ids: keep the entries for the answer tokens.
    entries = [e for e in entries if e[0] is not None][-len(answer):]
    if [e[1] for e in entries] != answer[-len(entries):] or len(entries) < len(answer) - 1:
        raise SystemExit(f"{item['id']} seed {item['seed']}: logprob tokens do not match the input")
    return dict(id=item["id"], seed=item["seed"], correct=item["correct"],
                n=len(entries), logprob=sum(e[0] for e in entries))


def score(args):
    url = args.base_url.rstrip("/")
    items = json.loads(Path(args.items).read_text())["items"]
    loop = ev._get(url + "/server_info")["training_free_loop"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    with ThreadPoolExecutor(args.concurrency) as pool:
        results = list(pool.map(lambda i: score_one(url, i), items))
    out.write_text("".join(json.dumps(dict(r, loop=loop)) + "\n" for r in results))
    print(f"{len(results)} answers scored in {time.time() - t:.0f}s -> {out}")


def margins(rows):
    """question id -> (mean NLL wrong - mean NLL right, mean NLL right, mean NLL wrong)."""

    by_q = defaultdict(lambda: ([], []))
    for r in rows:
        by_q[r["id"]][0 if r["correct"] else 1].append(-r["logprob"] / r["n"])
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    return {q: (mean(w) - mean(c), mean(c), mean(w)) for q, (c, w) in by_q.items()}


def report(args):
    files = {p.stem: p for p in sorted(Path(args.dir).glob("*.jsonl"))}
    if args.base not in files:
        raise SystemExit(f"no {args.base}.jsonl in {args.dir}")
    base = margins(load_rows(files.pop(args.base)))
    lines = [
        "| config | loop | Δ margin (×1e-3) | sign + / − | p | Δ NLL right (×1e-3) | Δ NLL wrong (×1e-3) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, path in files.items():
        rows = load_rows(path)
        cur = margins(rows)
        qs = sorted(set(cur) & set(base))
        d = [cur[q][0] - base[q][0] for q in qs]
        dr = [cur[q][1] - base[q][1] for q in qs]
        dw = [cur[q][2] - base[q][2] for q in qs]
        s = ev.sign_test(d)
        avg = lambda v: 1e3 * sum(v) / len(v)  # noqa: E731
        loop = rows[0].get("loop")
        if isinstance(loop, str):
            loop = json.loads(loop)
        tag = f"[{loop['start']},{loop['end']}) k={loop.get('k')} β={loop.get('anchor_beta')}" if loop else "none"
        lines.append(
            f"| {name} | {tag} | {avg(d):+.2f} | {s['positive']} / {s['negative']} | "
            f"{s['p']:.3g} | {avg(dr):+.2f} | {avg(dw):+.2f} |"
        )
    print("\n".join(lines))
    print("\nΔ margin > 0: right answers became relatively more likely than wrong ones. "
          "Δ NLL: how much the config perturbs the baseline's own answers.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--samples", required=True, nargs="+",
                   help="baseline samples.jsonl (several: rows are pooled)")
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", default="aime")
    p.add_argument("--data-file", help="as eval_gptoss.py, e.g. GPQA csv")
    p.add_argument("--lcb-files", nargs="+", help="as eval_gptoss.py")
    p.add_argument("--categories", nargs="+", help="as eval_gptoss.py")
    p.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--per-side", type=int, default=4)
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p = sub.add_parser("score")
    p.add_argument("--items", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--concurrency", type=int, default=1,
                   help="above 1, batch composition adds small logit noise")
    p.add_argument("--base-url", default="http://127.0.0.1:30000")
    p = sub.add_parser("report")
    p.add_argument("--dir", required=True)
    p.add_argument("--base", default="baseline")
    args = parser.parse_args(argv)
    dict(prepare=prepare, score=score, report=report)[args.action](args)


if __name__ == "__main__":
    main()
