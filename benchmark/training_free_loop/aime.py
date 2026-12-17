"""Small paired AIME probe for one running SGLang server at a time."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from urllib.request import Request, urlopen

from benchmark.uno.math_data import MATH_INSTRUCTION, prepare_benchmark_data
from benchmark.uno.math_grader import extract_last_boxed_content


def request(url, payload=None):
    data = json.dumps(payload).encode() if payload is not None else None
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=3600) as response:
        return json.load(response)


def grade(response, expected):
    choice = response["choices"][0]
    reason = choice["finish_reason"]
    if reason not in ("stop", "length"):
        raise RuntimeError(f"Unexpected finish reason {reason!r}")
    text = choice["message"].get("content") or ""
    answer = extract_last_boxed_content(text.split("</think>")[-1])
    prediction = int(answer) if answer and answer.isdecimal() else None
    usage = response["usage"]
    details = usage.get("completion_tokens_details") or {}
    return dict(
        prediction=prediction,
        correct=prediction == int(expected),
        truncated=reason == "length",
        completion_tokens=usage["completion_tokens"],
        reasoning_tokens=usage.get("reasoning_tokens", details.get("reasoning_tokens")),
    )


def summarize(rows):
    reasoning = [row["reasoning_tokens"] for row in rows]
    # Some servers return a zero placeholder without a reasoning parser.
    available = None not in reasoning and any(reasoning)
    return dict(
        samples=len(rows),
        accuracy=statistics.mean(row["correct"] for row in rows),
        truncated_fraction=statistics.mean(row["truncated"] for row in rows),
        invalid_fraction=statistics.mean(row["prediction"] is None for row in rows),
        mean_completion_tokens=statistics.mean(
            row["completion_tokens"] for row in rows
        ),
        mean_reasoning_tokens=statistics.mean(reasoning) if available else None,
        median_reasoning_tokens=statistics.median(reasoning) if available else None,
        mean_seconds=statistics.mean(row["seconds"] for row in rows),
    )


def run(args, problems):
    url = args.url.rstrip("/")
    info = request(url + "/server_info")
    loop = info["training_free_loop"]
    if isinstance(loop, str):
        loop = json.loads(loop)
    if args.baseline and (not loop or loop.get("k", 2) <= 1):
        raise ValueError("Comparison requires a loop-enabled server")
    if not args.baseline and loop:
        raise ValueError("A baseline requires a server without --training-free-loop")
    params = dict(
        model=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        chat_template_kwargs={"thinking": True},
    )
    setup = dict(
        dataset=args.dataset,
        server={
            key: info.get(key)
            for key in (
                "model_path",
                "revision",
                "dtype",
                "quantization",
                "reasoning_parser",
                "tp_size",
                "pp_size",
                "enable_decoder_swa_bounded_replay",
                "enable_encoder_swa_bounded_replay",
                "dsv4_attn_backend",
            )
        },
        prompts_sha256=hashlib.sha256(
            json.dumps([MATH_INSTRUCTION, problems]).encode()
        ).hexdigest(),
        seeds=args.seeds,
        sampling=params,
    )
    if args.baseline:
        base = json.loads(args.baseline.read_text())
        if base["loop"] or base["setup"] != setup:
            raise ValueError("Expected a matching no-loop baseline")
    rows = []
    for problem in problems:
        messages = [dict(m) for m in problem["chat_input"]]
        messages[-1]["content"] += "\n" + MATH_INSTRUCTION
        for seed in args.seeds:
            start = time.monotonic()
            result = request(
                url + "/v1/chat/completions", dict(params, messages=messages, seed=seed)
            )
            seconds = time.monotonic() - start
            rows.append(
                dict(
                    problem=problem["row"],
                    seed=seed,
                    seconds=seconds,
                    **grade(result, problem["ground_truth"]),
                )
            )
    report = dict(setup=setup, loop=loop, summary=summarize(rows), rows=rows)
    if args.baseline:
        report["delta_vs_baseline"] = {
            key: value - base["summary"][key]
            for key, value in report["summary"].items()
            if key != "samples"
            and value is not None
            and base["summary"][key] is not None
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--dataset", choices=("aime24", "aime25", "aime26"), default="aime25"
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if not 1 <= args.limit <= 30 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use 1–30 problems and distinct seeds")
    if args.output.exists():
        parser.error("Choose a new output path")
    data = prepare_benchmark_data(args.dataset, output_dir=args.data_dir)
    problems = [
        json.loads(line) for line in data.read_text().splitlines() if line.strip()
    ]
    report = run(args, problems[: args.limit])
    with args.output.open("x") as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: v for k, v in report.items() if k != "rows"}, indent=2))


if __name__ == "__main__":
    main()
