# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License").

"""LiveCodeBench code generation for eval_gptoss.py: load, prompt, extract
the last fenced code block and grade it against the problem's tests.

Data comes from the per-release files of livecodebench/code_generation_lite
(test5.jsonl is v5's additions, test6.jsonl v6's), read as JSON lines, so no
dataset script runs. Private tests are base64(zlib(pickle(json))); the
unpickler accepts plain strings only.

Grading runs model-written code on this machine, one subprocess per stdin
test (or one per problem for LeetCode-style functional tests), with a
per-test timeout, an address-space limit and a minimal environment. It is
not a sandbox: the code can still reach the network and the filesystem, so
only run it where no credentials are stored.

Differences from the official LiveCodeBench grader: numeric tokens in stdin
outputs compare with a 1e-6 tolerance, and a problem stops at its first
failing test. Both arms grade the same way, so paired comparisons hold.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import math
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import threading
import zlib

REPO = "livecodebench/code_generation_lite"
DEFAULT_FILES = ("test5.jsonl", "test6.jsonl")

SYSTEM = (
    "You are an expert Python programmer. You will be given a question "
    "(problem specification) and will generate a correct Python program that "
    "matches the specification and passes all tests."
)
WITH_STARTER = (
    "You will use the following starter code to write the solution to the "
    "problem and enclose your code within delimiters."
)
WITHOUT_STARTER = (
    "Read the inputs from stdin solve the problem and write the answer to "
    "stdout (do not directly test on the sample inputs). Enclose your code "
    "within delimiters as follows. Ensure that when the python program runs, "
    "it reads the inputs, runs the algorithm and writes output to STDOUT."
)
TEMPLATE = "\n".join(("livecodebench", SYSTEM, WITH_STARTER, WITHOUT_STARTER))

# question id -> raw test strings, decoded when graded.
_TESTS = {}
_SLOTS = threading.BoundedSemaphore(int(os.environ.get("LCB_GRADE_WORKERS", "16")))
_MEMORY = 4 << 30
_FILE_SIZE = 64 << 20

# Sets limits, then runs the solution as __main__ (keeps __future__ imports).
_STDIN_RUNNER = """
import resource, runpy, sys
for limit, value in ((resource.RLIMIT_AS, {memory}), (resource.RLIMIT_FSIZE, {fsize}),
                     (resource.RLIMIT_CORE, 0)):
    try:
        resource.setrlimit(limit, (value, value))
    except (ValueError, OSError):
        pass
sys.argv = ["solution.py"]
runpy.run_path("solution.py", run_name="__main__")
"""

_FUNCTIONAL_RUNNER = """
import json, resource, signal, sys
for limit, value in ((resource.RLIMIT_AS, {memory}), (resource.RLIMIT_FSIZE, {fsize}),
                     (resource.RLIMIT_CORE, 0)):
    try:
        resource.setrlimit(limit, (value, value))
    except (ValueError, OSError):
        pass
tests = json.load(open("tests.json"))
result = open("result.txt", "w")
prelude = ("from typing import *\\nfrom collections import *\\n"
           "import math, heapq, bisect, itertools, functools, string, re\\n")
scope = {{"__name__": "__solution__"}}
try:
    exec(compile(prelude + open("solution.py").read(), "solution.py", "exec"), scope)
    cls = scope["Solution"]
except BaseException as exc:
    result.write("compile error: " + type(exc).__name__); sys.exit(0)

def norm(value):
    if isinstance(value, (list, tuple)):
        return [norm(v) for v in value]
    if isinstance(value, dict):
        return {{k: norm(v) for k, v in value.items()}}
    return value

class Timeout(BaseException):
    pass

def alarm(*_):
    raise Timeout()

signal.signal(signal.SIGALRM, alarm)
sys.stdout = open("/dev/null", "w")
for i, test in enumerate(tests):
    try:
        args = [json.loads(line) for line in test["input"].split("\\n")]
        expected = json.loads(test["output"])
        signal.setitimer(signal.ITIMER_REAL, {timeout})
        got = getattr(cls(), "{func}")(*args)
        signal.setitimer(signal.ITIMER_REAL, 0)
    except Timeout:
        result.write(f"timeout on test {{i}}"); sys.exit(0)
    except BaseException as exc:
        signal.setitimer(signal.ITIMER_REAL, 0)
        result.write(f"runtime error on test {{i}}: {{type(exc).__name__}}"); sys.exit(0)
    if norm(got) != norm(expected):
        result.write(f"wrong answer on test {{i}}"); sys.exit(0)
result.write("passed")
"""


class _StringsOnly(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refusing to load {module}.{name}")


def _decode(raw):
    if not raw:
        return []
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        payload = zlib.decompress(base64.b64decode(raw.encode()))
        return json.loads(_StringsOnly(io.BytesIO(payload)).load())


def load(files=DEFAULT_FILES, start=None, end=None):
    """Questions from the given release files, contest_date in [start, end)
    (YYYY-MM-DD strings, either may be None). A file name that is not a
    local path is fetched from the HF dataset repo (anonymous)."""

    questions = []
    for name in files:
        path = name
        if not os.path.exists(path):
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, name, repo_type="dataset")
        with open(path) as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                date = str(row["contest_date"])[:10]
                if (start and date < start) or (end and date >= end):
                    continue
                qid = f"lcb/{row['question_id']}"
                metadata = json.loads(row.get("metadata") or "{}")
                _TESTS[qid] = (
                    row["public_test_cases"],
                    row["private_test_cases"],
                    metadata.get("func_name"),
                )
                questions.append(
                    dict(
                        id=qid,
                        question=row["question_content"],
                        starter_code=row.get("starter_code") or "",
                        options=None,
                        gold=None,
                        category=row["difficulty"],
                        kind="code",
                        platform=row["platform"],
                        contest_date=date,
                    )
                )
    return questions


def prompt(question):
    text = f"{SYSTEM}\n\n### Question:\n{question['question']}\n\n"
    if question["starter_code"]:
        text += (
            f"### Format: {WITH_STARTER}\n"
            f"```python\n{question['starter_code']}\n```\n\n"
        )
    else:
        text += f"### Format: {WITHOUT_STARTER}\n```python\n# YOUR CODE HERE\n```\n\n"
    return text + "### Answer: (use the provided format with backticks)\n\n"


def extract_code(text):
    """The last fenced block, as LiveCodeBench extracts it; None if absent."""

    if not text:
        return None
    lines = text.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    if len(fences) < 2:
        return None
    code = "\n".join(lines[fences[-2] + 1 : fences[-1]])
    return code if code.strip() else None


def _same_output(got, expected):
    got_lines = [line.strip() for line in got.strip().splitlines()]
    want_lines = [line.strip() for line in expected.strip().splitlines()]
    if got_lines == want_lines:
        return True
    if len(got_lines) != len(want_lines):
        return False
    for got_line, want_line in zip(got_lines, want_lines):
        got_tokens, want_tokens = got_line.split(), want_line.split()
        if len(got_tokens) != len(want_tokens):
            return False
        for a, b in zip(got_tokens, want_tokens):
            if a == b:
                continue
            try:
                x, y = float(a), float(b)
            except ValueError:
                return False
            if not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-6):
                return False
    return True


def _run(cmd, cwd, stdin_text, timeout):
    """(returncode, stdout) or (None, "") on timeout; kills the whole group."""

    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "LANG": "C.UTF-8"}
    proc = subprocess.Popen(
        cmd,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        text=True,
    )
    try:
        out, _ = proc.communicate(stdin_text, timeout=timeout)
        return proc.returncode, out
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        return None, ""


def grade(qid, code, timeout=6.0):
    """(passed, detail) for one solution."""

    if code is None:
        return False, "no code"
    public, private, func_name = _TESTS[qid]
    tests = _decode(public) + _decode(private)
    if not tests:
        return False, "no tests"
    limits = dict(memory=_MEMORY, fsize=_FILE_SIZE)
    with _SLOTS, tempfile.TemporaryDirectory(prefix="lcb_") as tmp:
        with open(os.path.join(tmp, "solution.py"), "w") as handle:
            handle.write(code)
        if tests[0].get("testtype") == "functional":
            if not func_name:
                return False, "functional test without func_name"
            with open(os.path.join(tmp, "tests.json"), "w") as handle:
                json.dump(tests, handle)
            runner = _FUNCTIONAL_RUNNER.format(
                timeout=float(timeout), func=func_name, **limits
            )
            status, _ = _run(
                [sys.executable, "-I", "-c", runner],
                tmp,
                "",
                timeout * len(tests) + 10,
            )
            if status is None:
                return False, "timeout"
            path = os.path.join(tmp, "result.txt")
            detail = open(path).read() if os.path.exists(path) else "crashed"
            return detail == "passed", detail or "crashed"
        runner = _STDIN_RUNNER.format(**limits)
        for i, test in enumerate(tests):
            status, out = _run(
                [sys.executable, "-I", "-c", runner], tmp, test["input"], timeout
            )
            if status is None:
                return False, f"timeout on test {i}"
            if status != 0:
                return False, f"runtime error on test {i}"
            if not _same_output(out, test["output"]):
                return False, f"wrong answer on test {i}"
        return True, "passed"
