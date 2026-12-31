# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License").

"""BIG-Bench Extra Hard (BBEH) for eval_gptoss.py: load, prompt, extract and
grade with the official rules.

Data is bbeh_data.json from the BBEH/bbeh dataset: 23 tasks, 200 questions
each (disambiguation qa has 120). The task, with spaces as underscores, is the
category; LOGIC_TASKS is the default subset (deduction and state tracking with
little arithmetic). extract_answer / fuzzy_match follow bbeh/evaluate.py in
google-deepmind/bbeh (Apache 2.0), except that a response without an answer
prefix counts as an extraction failure instead of being matched whole, and
the answer is stripped once more after the markdown bold is removed.
"""

from __future__ import annotations

import json

REPO = "BBEH/bbeh"
FILENAME = "bbeh_data.json"
LOGIC_TASKS = (
    "boolean_expressions",
    "web_of_lies",
    "zebra_puzzles",
    "boardgame_qa",
    "dyck_languages",
    "shuffled_objects",
)

# The answer instruction of the BBEH paper; extract_answer looks for these
# prefixes.
TEMPLATE = (
    "{question}\n\nThink step by step, and when you provide the final answer, "
    'please use the prefix "The answer is:" without any modification, and '
    "provide the answer directly, with no formatting, no bolding, and no "
    'markup. For instance: "The answer is: 42" or "The answer is: yes". If the '
    "question is multiple choice with a single correct answer, the final answer "
    'must only be the letter corresponding to the correct answer. For example, '
    '"The answer is: (a)"'
)

_PREFIXES = (
    "The answer is:",
    "The final answer is ",
    "The final answer is: ",
    "The answer is ",
)


def load(tasks=LOGIC_TASKS):
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(REPO, FILENAME, repo_type="dataset")
    rows = json.loads(open(path, encoding="utf-8").read())
    found = sorted({row["task"].replace(" ", "_") for row in rows})
    missing = sorted(set(tasks) - set(found))
    if missing:
        raise SystemExit(f"bbeh tasks {missing} not in {found}")
    questions, seen = [], {}
    for row in rows:
        task = row["task"].replace(" ", "_")
        index = seen[task] = seen.get(task, -1) + 1
        if task not in tasks:
            continue
        questions.append(
            dict(
                id=f"bbeh/{task}/{index}",
                question=str(row["input"]).strip(),
                options=None,
                gold=str(row["target"]).strip(),
                category=task,
                kind="bbeh",
            )
        )
    return questions


def prompt(question):
    return TEMPLATE.format(question=question["question"])


def _strip_latex(response):
    if response.startswith("$") and response.endswith("$"):
        response = response[1:-1]
    for command in ("boxed{", "text{", "texttt{"):
        if command in response and response.endswith("}"):
            response = response[0:-1].split(command)[1]
    return response


def extract(text):
    """The official answer extraction and preprocessing, or None when the
    text has no answer prefix."""

    if not text:
        return None
    answer = text.strip()
    if not any(prefix in answer for prefix in _PREFIXES):
        return None
    for prefix in _PREFIXES:
        if prefix in answer:
            answer = answer.split(prefix)[-1].strip()
    if answer.endswith("."):
        answer = answer[:-1]
    answer = _strip_latex(answer).lower()
    answer = answer.replace(", ", ",").replace("**", "")
    # strip(): ours, so "**The answer is:** (a)" is not lost to a space.
    answer = answer.split("\n")[0].strip()
    return answer[0:-1] if answer.endswith(".") else answer


def correct(predicted, gold):
    """bbeh/evaluate.py fuzzy_match on the preprocessed answer and target."""

    if predicted is None:
        return False
    prediction = predicted
    reference = gold.strip().lower().replace(", ", ",")
    if prediction == reference:
        return True
    if len(prediction) == 3 and prediction[0] == "(" and prediction[-1] == ")":
        return prediction[1] == reference
    if len(reference) == 3 and reference[0] == "(" and reference[-1] == ")":
        return reference[1] == prediction
    try:
        if float(prediction) == float(reference):
            return True
    except ValueError:
        pass
    if prediction.replace("'", "") == reference.replace("'", ""):
        return True
    if f"[{reference}]" == prediction or f"[{prediction}]" == reference:
        return True
    return prediction.endswith("?") and prediction[:-1] == reference
