# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License").

"""OlympiadBench physics (English, text-only, open-ended competition problems)
for eval_gptoss.py: load, prompt, extract and grade.

Data is OE_TO_physics_en_COMP from Hothan/OlympiadBench, kept to problems with
a single numerical or expression answer (199 of 236). The subfield is the
category. The prompt is OlympiadBench's own (evaluator.py make_prompt), with
the shared physical constants (context) before the question.

Grading follows OlympiadBench's AutoScoringJudge where it matters:
numerical answers are correct within the problem's absolute error (x1.01,
also accepting the answer x100 or /100 for percentages); expressions compare
the right-hand side of any ``=`` symbolically, here with math-verify's
parse / verify instead of sympy's parse_latex. math-verify lowercases symbol
names, so R and r compare equal; both arms are graded the same way.
"""

from __future__ import annotations

import re

REPO = "Hothan/OlympiadBench"
DATA_FILE = "OlympiadBench/OE_TO_physics_en_COMP/OE_TO_physics_en_COMP.parquet"
ANSWER_TYPES = ("Numerical", "Expression")

_TYPE_TEXT = {"Numerical": "a numerical value", "Expression": "an expression"}

_NUMBER_RE = re.compile(
    r"^([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
    r"(?:\s*\*\s*10\s*\^\s*\{?\s*([-+]?\d+)\s*\}?)?$"
)


def load():
    from datasets import load_dataset

    dataset = load_dataset(
        "parquet",
        data_files=f"hf://datasets/{REPO}/{DATA_FILE}",
        split="train",
    )
    questions = []
    for row in dataset:
        if row["is_multiple_answer"] or row["answer_type"] not in ANSWER_TYPES:
            continue
        if row["modality"] != "Text-only" or len(row["final_answer"]) != 1:
            continue
        error = row.get("error")
        if row["answer_type"] == "Numerical" and not error:
            raise SystemExit(f"olympiad_physics/{row['id']}: numerical answer without error")
        unit = row.get("unit") or ""
        questions.append(
            dict(
                id=f"olympiad_physics/{row['id']}",
                question=str(row["question"]).strip(),
                context=str(row.get("context") or "").strip(),
                options=None,
                gold=str(row["final_answer"][0]).strip(),
                category=row["subfield"],
                kind="olympiad",
                answer_type=row["answer_type"],
                error=float(error) if error else None,
                unit=unit,
            )
        )
    return questions


def prompt(question):
    boxed = "\\boxed{answer}"
    unit_text = ""
    if question["unit"]:
        boxed += "(unit)"
        unit_text = ", note that the unit of the answer should not be included in \\boxed{}"
    instruction = (
        "The following is an open-ended problem from an International Physics "
        f"competition. The answer of The problem should be "
        f"{_TYPE_TEXT[question['answer_type']]}. Please calculate the answer "
        "according to the given requirements and the information provided. "
        "Please use LaTeX format to represent the variables and formulas used in "
        "the solution process and results. Please end your solution with "
        f'"So the final answer is {boxed}." and give the result explicitly'
        f"{unit_text}."
    )
    body = question["question"]
    if question["context"]:
        body = question["context"] + "\n" + body
    return instruction + "\n" + body


def _clean(text):
    text = str(text).strip().strip("$").strip()
    for old, new in (("\\left", ""), ("\\right", ""), ("\\approx", "="),
                     ("\\simeq", "="), ("\\sim", "="), ("\\dfrac", "\\frac"),
                     ("\\tfrac", "\\frac"), ("^\\circ", ""), ("^{\\circ}", ""),
                     ("\\%", ""), ("%", ""), ("$", "")):
        text = text.replace(old, new)
    if "=" in text:
        text = text.split("=")[-1]
    # Notation variants the reference answers mix freely.
    text = re.sub(r"\^\s*\{\s*\\prime\s*\}|\^\s*\\prime|'", "_{prime}", text)
    text = re.sub(r"\\ln\b", r"\\log", text)
    text = re.sub(r"k_\{?\s*(?:B|\\mathrm\{B\}|\\text\{B\})\s*\}?", "k", text)
    text = re.sub(r"\\(?:mathbf|vec|boldsymbol)\s*\{([^{}]*)\}", r"\1", text)
    return text.strip().strip(".,;").strip()


def _plain_number(text):
    """A plain decimal, optionally times a power of ten, as a float."""

    text = re.sub(r"\\(?:mathrm|text|mathbf)\s*\{[^{}]*\}", "", text)
    text = re.sub(r"\\[,;:!]|~|\{,\}", "", text)
    text = text.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*")
    text = re.sub(r"\s+", " ", text).strip()
    match = _NUMBER_RE.match(text)
    if not match:
        return None
    value = float(match.group(1))
    return value * 10 ** int(match.group(2)) if match.group(2) else value


def _to_float(text, grader):
    value = _plain_number(text)
    if value is not None:
        return value
    try:
        for parsed in grader.parse("$" + text + "$"):
            if getattr(parsed, "is_number", False):
                return float(parsed.evalf())
    except Exception:  # noqa: BLE001 - unparsable answers are just wrong
        return None
    return None


def correct(predicted, question, grader):
    """``grader`` is benchmark/uno/math_grader (math-verify)."""

    if predicted is None:
        return False
    pred, gold = _clean(predicted), _clean(question["gold"])
    if not pred:
        return False
    if question["answer_type"] == "Numerical":
        reference, value = _to_float(gold, grader), _to_float(pred, grader)
        if reference is None:
            raise ValueError(f"{question['id']}: gold {gold!r} is not a number")
        if value is None:
            return False
        tolerance = question["error"] * 1.01
        return any(abs(r - value) <= tolerance for r in (reference, reference / 100, reference * 100))
    if pred == gold:
        return True
    # math-verify directly: the uno answer comparison is built for numeric
    # answers and rejects symbolic ones with free variables.
    pred, gold = (t.replace("\\varepsilon", "\\epsilon") for t in (pred, gold))
    try:
        return bool(grader.verify(grader.parse("$" + gold + "$"), grader.parse("$" + pred + "$")))
    except Exception:  # noqa: BLE001 - unparsable answers are just wrong
        return False
