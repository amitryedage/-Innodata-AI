import re
from dataclasses import dataclass
from typing import Any

import numpy as np

from vtf.schemas import AnswerType, AnswerValue, ToleranceMode

FAMILY_ITEM_NOUNS: dict[str, tuple[str, str]] = {
    "bar_chart": ("bar", "bars"),
    "line_chart": ("point", "points"),
    "pie_chart": ("slice", "slices"),
    "grouped_bar": ("category", "categories"),
    "table": ("row", "rows"),
}

ARGMAX_TEMPLATES: tuple[str, ...] = (
    "Which {noun} has the largest value?",
    "Identify the {noun} with the highest value.",
    "Which {noun} reaches the maximum value shown?",
)

RANK_TEMPLATES: tuple[str, ...] = (
    "Which {noun} has the second-highest value?",
    "After the largest {noun}, which {noun} ranks second?",
    "Identify the {noun} with the 2nd largest value.",
)

READ_VALUE_TEMPLATES: tuple[str, ...] = (
    "What is the value for {target}?",
    "Read the exact value shown for {target}.",
    "What numeric value is shown at {target}?",
)

TABLE_READ_TEMPLATES: tuple[str, ...] = (
    "What is the value in row {row}, column {col}?",
    "Read the entry for row {row} under {col}.",
    "In the table, what number appears at row {row}, {col}?",
)

COMPARE_TEMPLATES: tuple[str, ...] = (
    "Which has a larger value, {item_a} or {item_b}?",
    "Between {item_a} and {item_b}, which one is higher?",
    "Compare {item_a} and {item_b}: which has the greater value?",
)

COUNT_TEMPLATES: tuple[str, ...] = (
    "How many {plural} have a value strictly greater than {threshold}?",
    "Count the {plural} whose value exceeds {threshold}.",
    "How many {plural} are above {threshold}?",
)

TABLE_COUNT_TEMPLATES: tuple[str, ...] = (
    "In column {col}, how many rows have a value strictly greater than {threshold}?",
    "Count the rows in {col} whose value exceeds {threshold}.",
    "How many entries in column {col} are above {threshold}?",
)

SUM_TEMPLATES: tuple[str, ...] = (
    "What is the sum of {item_a} and {item_b}?",
    "Add the values of {item_a} and {item_b}.",
    "What is {item_a} plus {item_b}?",
)

DIFF_TEMPLATES: tuple[str, ...] = (
    "What is the absolute difference between {item_a} and {item_b}?",
    "Subtract the smaller value from the larger value for {item_a} and {item_b}.",
    "How much do {item_a} and {item_b} differ in value?",
)

TREND_CHOICE_TEMPLATES: tuple[str, ...] = (
    "What is the overall trend from {start} to {end}: increasing or decreasing?",
    "From {start} to {end}, is the series overall increasing or decreasing?",
    "Describe the overall direction from {start} to {end}: increasing or decreasing?",
)

TREND_BOOL_TEMPLATES: tuple[str, ...] = (
    "Is the overall trend from {start} to {end} increasing?",
    "Does the series increase overall from {start} to {end}?",
    "From {start} to {end}, is the overall direction upward?",
)

LOCATE_TEMPLATES: tuple[str, ...] = (
    "Which row contains the value {target_val} in column {col}?",
    "In column {col}, which row has the entry {target_val}?",
    "Identify the row label where {col} equals {target_val}.",
)

GROUPED_LEGEND_TEMPLATES: tuple[str, ...] = (
    "According to the legend, which series has the larger value in category {category}?",
    "In category {category}, which series from the legend is higher?",
    "Looking at the legend, which series leads in category {category}?",
)

PIE_LEGEND_TEMPLATES: tuple[str, ...] = (
    "According to the legend, which category corresponds to the {mode} slice?",
    "Using the legend, identify the category with the {mode} share.",
    "Which legend category represents the {mode} slice in the chart?",
)


@dataclass(frozen=True)
class QuestionSpec:
    question: str
    answer_type: AnswerType
    choices: list[str] | None = None
    tolerance: float | None = None
    tolerance_mode: ToleranceMode | None = None
    unit_scale: float = 1.0


def check_answer_leakage(
    question: str,
    answer_type: AnswerType,
    correct_answer: AnswerValue,
    choices: list[str] | None = None,
) -> None:
    if answer_type in {"choice", "boolean"} or choices is not None:
        return
    if isinstance(correct_answer, float) and correct_answer.is_integer():
        candidates = [str(int(correct_answer)), str(correct_answer)]
    else:
        candidates = [str(correct_answer)]
    for cand in candidates:
        stripped = cand.strip()
        if not stripped:
            continue
        pattern = re.compile(
            rf"(?<![A-Za-z0-9]){re.escape(stripped)}(?![A-Za-z0-9])",
            re.IGNORECASE,
        )
        if pattern.search(question):
            raise ValueError(
                f"Answer leakage detected: {stripped!r} appears in question {question!r}"
            )


def build_question(
    family: str,
    skill: str,
    data: dict[str, Any],
    rng: np.random.Generator,
    *,
    legacy_bar_argmax: bool = False,
) -> QuestionSpec:
    noun, plural = FAMILY_ITEM_NOUNS.get(family, ("item", "items"))

    if skill == "argmax":
        if legacy_bar_argmax and family == "bar_chart":
            return QuestionSpec(question="Which bar is the tallest?", answer_type="label")
        if family == "bar_chart":
            templates = ("Which bar is the tallest?", *ARGMAX_TEMPLATES)
        else:
            templates = ARGMAX_TEMPLATES
        tpl = str(templates[int(rng.integers(0, len(templates)))])
        return QuestionSpec(question=tpl.format(noun=noun), answer_type="label")

    if skill == "rank":
        tpl = str(RANK_TEMPLATES[int(rng.integers(0, len(RANK_TEMPLATES)))])
        return QuestionSpec(question=tpl.format(noun=noun), answer_type="label")

    if skill == "read_value":
        if family == "table":
            tpl = str(TABLE_READ_TEMPLATES[int(rng.integers(0, len(TABLE_READ_TEMPLATES)))])
            q = tpl.format(row=data["target_row"], col=data["target_col"])
            return QuestionSpec(question=q, answer_type="number", tolerance=0.0)
        tpl = str(READ_VALUE_TEMPLATES[int(rng.integers(0, len(READ_VALUE_TEMPLATES)))])
        q = tpl.format(target=data["target_label"])
        return QuestionSpec(question=q, answer_type="number", tolerance=0.0)

    if skill == "compare":
        item_a = str(data["compare_a"])
        item_b = str(data["compare_b"])
        tpl = str(COMPARE_TEMPLATES[int(rng.integers(0, len(COMPARE_TEMPLATES)))])
        if family == "table":
            q = f"In column {data['target_col']}, {tpl.format(item_a=item_a, item_b=item_b)}"
        elif family == "grouped_bar":
            q = f"For {data['target_series']}, {tpl.format(item_a=item_a, item_b=item_b)}"
        else:
            q = tpl.format(item_a=item_a, item_b=item_b)
        return QuestionSpec(question=q, answer_type="choice", choices=[item_a, item_b])

    if skill == "count":
        threshold = int(round(float(data["threshold"])))
        if family == "table":
            tpl = str(TABLE_COUNT_TEMPLATES[int(rng.integers(0, len(TABLE_COUNT_TEMPLATES)))])
            q = tpl.format(col=data["target_col"], threshold=threshold)
        elif family == "grouped_bar":
            tpl = str(COUNT_TEMPLATES[int(rng.integers(0, len(COUNT_TEMPLATES)))])
            q = f"For {data['target_series']}, {tpl.format(plural=plural, threshold=threshold)}"
        else:
            tpl = str(COUNT_TEMPLATES[int(rng.integers(0, len(COUNT_TEMPLATES)))])
            q = tpl.format(plural=plural, threshold=threshold)
        return QuestionSpec(question=q, answer_type="number", tolerance=0.0)

    if skill == "sum_diff":
        item_a = str(data["item_a"])
        item_b = str(data["item_b"])
        op = str(data["op"])
        templates = SUM_TEMPLATES if op == "sum" else DIFF_TEMPLATES
        tpl = str(templates[int(rng.integers(0, len(templates)))])
        if family == "table":
            q = f"In column {data['target_col']}, {tpl.format(item_a=item_a, item_b=item_b)}"
        elif family == "grouped_bar":
            q = f"For {data['target_series']}, {tpl.format(item_a=item_a, item_b=item_b)}"
        else:
            q = tpl.format(item_a=item_a, item_b=item_b)
        return QuestionSpec(question=q, answer_type="number", tolerance=0.0)

    if skill == "find_trend":
        labels = [str(label) for label in data["labels"]]
        start, end = labels[0], labels[-1]
        if data.get("use_boolean"):
            tpl = str(TREND_BOOL_TEMPLATES[int(rng.integers(0, len(TREND_BOOL_TEMPLATES)))])
            return QuestionSpec(
                question=tpl.format(start=start, end=end),
                answer_type="boolean",
            )
        tpl = str(TREND_CHOICE_TEMPLATES[int(rng.integers(0, len(TREND_CHOICE_TEMPLATES)))])
        return QuestionSpec(
            question=tpl.format(start=start, end=end),
            answer_type="choice",
            choices=["increasing", "decreasing"],
        )

    if skill == "locate_position":
        tpl = str(LOCATE_TEMPLATES[int(rng.integers(0, len(LOCATE_TEMPLATES)))])
        val = int(round(float(data["target_value"])))
        q = tpl.format(target_val=val, col=data["target_col"])
        return QuestionSpec(question=q, answer_type="label")

    if skill == "read_legend":
        if family == "grouped_bar":
            tpl = str(GROUPED_LEGEND_TEMPLATES[int(rng.integers(0, len(GROUPED_LEGEND_TEMPLATES)))])
            q = tpl.format(category=data["target_category"])
            return QuestionSpec(question=q, answer_type="label")
        mode = str(data.get("legend_mode", "largest"))
        tpl = str(PIE_LEGEND_TEMPLATES[int(rng.integers(0, len(PIE_LEGEND_TEMPLATES)))])
        return QuestionSpec(question=tpl.format(mode=mode), answer_type="label")

    raise ValueError(f"Unsupported skill {skill!r} for family {family!r}")
