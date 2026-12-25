# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License").

"""Send the same prompts, greedy, to two SGLang servers and diff the outputs.

    python benchmark/training_free_loop/compare_greedy.py --ports 30000 30001

SGLang is not batch-invariant by default: a request's logits depend on the
batch it shares, so concurrent greedy requests can diverge even on one server.
By default the prompts therefore run one at a time (--concurrency 1, batch
size 1 on both servers; each prompt still goes to both servers at once).
Every prompt is sent --repeat times, and each server's repeats must agree
with each other before the two servers are compared; a server that disagrees
with itself makes the comparison meaningless and is reported as such. With
--concurrency above 1, start both servers with
--enable-deterministic-inference. Exits 1 on any difference. With room for
one server only, run them one after the other:

    python benchmark/training_free_loop/compare_greedy.py --ports 30000 --save eager.json
    python benchmark/training_free_loop/compare_greedy.py --ports 30000 --save graph.json
    python benchmark/training_free_loop/compare_greedy.py --load eager.json graph.json

Typical pairs:

- baseline vs loop with anchor_beta=1.0 and cache_strategy "first"
  (x_1 = g(x_0), KV from the first pass): must match. With "last_iteration"
  the KV comes from the last pass, so the outputs can differ;
- loop eager (--disable-decode-cuda-graph --disable-prefill-cuda-graph) vs
  the same loop config with CUDA graphs: must match.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

PROMPTS = [
    "The capital of France is",
    "Explain why the sky is blue in two sentences.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "List three prime numbers greater than 100 and explain how you checked them.",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "What is 17 * 23? Show your work.",
    "Translate 'good morning, how are you?' into French, Spanish and German.",
    "Describe the difference between a list and a tuple in Python.",
    "A train leaves at 3pm travelling 60 km/h. When has it covered 150 km?",
    "Give a short proof that the square root of 2 is irrational.",
    "Name the planets of the solar system in order from the sun.",
    "What causes the seasons on Earth?",
    "Write a haiku about autumn leaves.",
    "Explain what a hash table is to a beginner.",
    "Why do we use version control? Give two reasons.",
    "Convert 72 degrees Fahrenheit to Celsius and explain the formula.",
]


def generate(port, prompt, max_new_tokens):
    payload = {
        "text": prompt,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
    }
    request = Request(
        f"http://127.0.0.1:{port}/generate",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        return json.loads(response.read())["text"]


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b)) if len(a) != len(b) else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--ports", type=int, nargs="+")
    parser.add_argument("--save", help="with one port: write its outputs here")
    parser.add_argument(
        "--load", nargs=2, help="compare two files written by --save; no server"
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--repeat", type=int, default=2, help="send every prompt this many times"
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="prompts in flight per server (above 1 needs "
        "--enable-deterministic-inference on both servers)",
    )
    args = parser.parse_args(argv)
    if args.load:
        if args.ports or args.save:
            parser.error("--load takes no --ports or --save")
    elif not args.ports or len(args.ports) != (1 if args.save else 2):
        parser.error("use --ports A B, or --ports A --save FILE, or --load F1 F2")

    def both(prompt):
        with ThreadPoolExecutor(len(args.ports)) as pool:
            return list(
                pool.map(
                    lambda port: generate(port, prompt, args.max_new_tokens),
                    args.ports,
                )
            )

    if args.load:
        saved = [json.load(open(path)) for path in args.load]
        settings = [{k: v for k, v in s.items() if k != "texts"} for s in saved]
        if settings[0] != settings[1]:
            sys.exit(f"Saved with different settings: {settings}")
        args.repeat = saved[0]["repeat"]
        args.max_new_tokens = saved[0]["max_new_tokens"]
        args.ports = list(args.load)
        texts = list(zip(saved[0]["texts"], saved[1]["texts"]))
    else:
        prompts = [p for p in PROMPTS for _ in range(args.repeat)]
        with ThreadPoolExecutor(args.concurrency) as pool:
            texts = list(pool.map(both, prompts))
    if args.save:
        with open(args.save, "w") as handle:
            json.dump(
                dict(
                    repeat=args.repeat,
                    max_new_tokens=args.max_new_tokens,
                    concurrency=args.concurrency,
                    texts=[t[0] for t in texts],
                ),
                handle,
            )
        print(f"saved {len(texts)} outputs to {args.save}")
        return 0

    def show(label, a, b, names):
        at = first_difference(a, b)
        print(f"{label} at char {at}")
        print(f"  {names[0]}: ...{a[max(0, at - 40) : at + 80]!r}")
        print(f"  {names[1]}: ...{b[max(0, at - 40) : at + 80]!r}")

    unstable = mismatches = 0
    for j, prompt in enumerate(PROMPTS):
        runs = texts[j * args.repeat : (j + 1) * args.repeat]
        stable = True
        for side, port in enumerate(args.ports):
            for r in range(1, len(runs)):
                if runs[r][side] != runs[0][side]:
                    stable = False
                    show(
                        f"UNSTABLE port {port}, {prompt!r}: repeat 0 vs {r}",
                        runs[0][side],
                        runs[r][side],
                        ("repeat 0", f"repeat {r}"),
                    )
        if not stable:
            unstable += 1
            continue
        a, b = runs[0]
        if a != b:
            mismatches += 1
            show(f"DIFF {prompt!r}", a, b, args.ports)
    compared = len(PROMPTS) - unstable
    print(
        f"{compared - mismatches}/{compared} identical across servers; "
        f"{unstable}/{len(PROMPTS)} prompts not reproducible on one server "
        f"(concurrency {args.concurrency}, repeat {args.repeat}, "
        f"max_new_tokens={args.max_new_tokens})"
    )
    if unstable:
        print(
            "WARNING: a server disagrees with itself, so cross-server "
            "differences are not meaningful; use --concurrency 1 or "
            "--enable-deterministic-inference"
        )
    return 1 if mismatches or unstable else 0


if __name__ == "__main__":
    sys.exit(main())
