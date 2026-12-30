# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License").

"""Knights and Knaves logic puzzles for eval_gptoss.py: load, prompt, and
extract the knight / knave assignment of every inhabitant.

Data is the test config of K-and-K/knights-and-knaves: 100 puzzles per split,
2ppl ... 8ppl (inhabitants per puzzle). The split is the category. An answer
is correct only when every inhabitant is labelled and all labels match.
"""

from __future__ import annotations

import ast
import re

REPO = "K-and-K/knights-and-knaves"
CONFIG = "test"
SPLITS = ("2ppl", "3ppl", "4ppl", "5ppl", "6ppl", "7ppl", "8ppl")

TEMPLATE = (
    "Solve the following logic puzzle. Decide for every inhabitant whether "
    "they are a knight or a knave. The last line of your response should be "
    "of the following format: 'Answer: NAME is a knight, NAME is a knave, ...' "
    "(without quotes), listing every inhabitant. Think step by step before "
    "answering.\n\n{question}"
)

_ANSWER_RE = re.compile(r"(?i)answer\W{0,4}[:：]")


def _value(raw):
    return ast.literal_eval(raw) if isinstance(raw, str) else raw


def canonical(names, labels):
    return ", ".join(f"{name}={label}" for name, label in zip(names, labels))


def load(splits=SPLITS):
    from datasets import load_dataset

    questions = []
    for split in splits:
        for index, row in enumerate(load_dataset(REPO, CONFIG, split=split)):
            names = [str(n) for n in _value(row["names"])]
            solution = _value(row["solution"])
            if len(names) != len(solution):
                raise SystemExit(f"{REPO} {split}/{index}: names and solution differ")
            questions.append(
                dict(
                    id=f"knk/{split}/{row.get('index', index)}",
                    question=str(row["quiz"]).strip(),
                    options=None,
                    gold=canonical(names, ["knight" if s else "knave" for s in solution]),
                    category=split,
                    kind="knk",
                    names=names,
                )
            )
    return questions


def prompt(question):
    return TEMPLATE.format(question=question["question"])


def extractor(names):
    """``extract(text)`` -> canonical assignment, or None unless the text after
    the last ``Answer:`` labels every name."""

    patterns = [
        re.compile(
            r"(?i)(?<![A-Za-z])" + re.escape(name) + r"(?![A-Za-z])[\s\*]*"
            r"(?:is\s+(?:a|an)\s+|[:=\-–—]\s*)[\s\*]*(knight|knave)"
        )
        for name in names
    ]

    def extract(text):
        if not text:
            return None
        found = list(_ANSWER_RE.finditer(text))
        if not found:
            return None
        tail = text[found[-1].end():]
        labels = []
        for pattern in patterns:
            matches = pattern.findall(tail)
            if not matches:
                return None
            labels.append(matches[-1].lower())
        return canonical(names, labels)

    return extract
