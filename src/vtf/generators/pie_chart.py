from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vtf.answers.solver import solve_task_data
from vtf.generators.common import (
    DEFAULT_COLORS,
    EPS,
    ITEM_LABELS,
    MAX_TIE_RETRIES,
    check_boxes_in_bounds,
    close_figure,
    finalize_figure_png,
    has_top_k_gap,
    select_clear_threshold,
    select_pair_with_gap,
)
from vtf.generators.difficulty import DifficultyKnobs
from vtf.questions.bank import build_question, check_answer_leakage
from vtf.schemas import GeneratedVisual, Task

GENERATOR_VERSION = "1.0"
PIE_CHART_SKILLS: tuple[str, ...] = (
    "argmax",
    "compare",
    "rank",
    "count",
    "read_legend",
)


def _has_bottom_gap(values: list[float], min_gap_pct: float) -> bool:
    if len(values) < 2:
        return True
    ordered = sorted(values)
    return (ordered[1] - ordered[0]) / max(abs(ordered[1]), EPS) >= (min_gap_pct / 100.0)


def _sample_pie_values(
    seed: int,
    knobs: DifficultyKnobs,
    skill: str,
    target_slot: int | None,
    legend_mode: str,
) -> tuple[list[str], list[float]]:
    rng = np.random.default_rng(seed)
    n_slices = min(knobs.n_items, 8)
    labels = list(ITEM_LABELS[:n_slices])
    k = 3 if skill == "rank" else 2

    for _ in range(MAX_TIE_RETRIES):
        raw = rng.integers(10, 95, size=n_slices)
        raw_vals = [float(v) for v in raw.tolist()]
        total = sum(raw_vals)
        values = [round((v / total) * 100.0, 1) for v in raw_vals]
        top_ok = has_top_k_gap(values, knobs.min_gap_pct, k=k)
        bot_ok = _has_bottom_gap(values, knobs.min_gap_pct) if legend_mode == "smallest" else True
        if top_ok and bot_ok:
            if target_slot is not None and skill in {"argmax", "rank", "read_legend"}:
                slot = target_slot % len(values)
                if skill == "rank":
                    idx = sorted(range(len(values)), key=lambda i: values[i], reverse=True)[1]
                elif skill == "read_legend" and legend_mode == "smallest":
                    idx = int(np.argmin(values))
                else:
                    idx = int(np.argmax(values))
                values[slot], values[idx] = values[idx], values[slot]
            return labels, values

    raise ValueError(
        f"Failed to satisfy pie min_gap_pct={knobs.min_gap_pct} after {MAX_TIE_RETRIES} attempts"
    )


def generate_pie_chart_visual(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    skill: str = "argmax",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> GeneratedVisual:
    if skill not in PIE_CHART_SKILLS:
        raise ValueError(f"Unsupported skill {skill!r} for pie_chart")

    cfg = knobs or DifficultyKnobs()
    rng = np.random.default_rng(seed ^ 0x33445566)
    legend_mode = "smallest" if (skill == "read_legend" and (seed % 2 == 1)) else "largest"
    labels, percentages = _sample_pie_values(seed, cfg, skill, target_slot, legend_mode)

    data: dict[str, Any] = {
        "labels": labels,
        "values": percentages,
        "legend_mode": legend_mode,
    }

    if skill == "compare":
        i, j = select_pair_with_gap(percentages, cfg.min_gap_pct, rng)
        win_idx, lose_idx = (i, j) if percentages[i] > percentages[j] else (j, i)
        if target_slot is not None and (target_slot % 2 == 1):
            data["compare_a"], data["compare_b"] = labels[lose_idx], labels[win_idx]
        else:
            data["compare_a"], data["compare_b"] = labels[win_idx], labels[lose_idx]
    elif skill == "count":
        data["threshold"] = select_clear_threshold(
            percentages,
            rng,
            candidates=[float(c) for c in range(10, 35, 3)],
            margin=2.0,
        )

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
    try:
        colors = [DEFAULT_COLORS[i % len(DEFAULT_COLORS)] for i in range(len(labels))]
        pie_out = ax.pie(
            percentages,
            labels=None,
            autopct="%1.1f%%",
            startangle=90,
            colors=colors,
            textprops={"fontsize": max(7, cfg.label_font_size - 1)},
        )
        wedges = pie_out[0]
        ax.set_title("Category Share", fontsize=cfg.label_font_size + 2)
        legend = ax.legend(
            wedges,
            labels,
            title="Categories",
            loc="center left",
            bbox_to_anchor=(1.0, 0.5),
            fontsize=max(7, cfg.label_font_size - 1),
        )
        fig.subplots_adjust(left=0.05, right=0.72, top=0.88, bottom=0.08)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        fig_bbox = fig.get_window_extent(renderer=renderer)
        check_boxes_in_bounds([legend, ax.title], renderer, fig_bbox, "pie legend/title")
        image_sha256, image_size = finalize_figure_png(fig, image_path, cfg, seed)
    finally:
        close_figure(fig)

    return GeneratedVisual(
        generator_version=GENERATOR_VERSION,
        task_id=task_id,
        family="pie_chart",
        skill=skill,
        difficulty=cfg.model_dump(),
        seed=seed,
        image_path=image_rel_path or image_path.as_posix(),
        image_sha256=image_sha256,
        image_size=image_size,
        data=data,
    )


def generate_pie_chart_task(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    skill: str = "argmax",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> Task:
    visual = generate_pie_chart_visual(
        task_id=task_id,
        seed=seed,
        image_path=image_path,
        image_rel_path=image_rel_path,
        skill=skill,
        knobs=knobs,
        target_slot=target_slot,
    )
    rng = np.random.default_rng(seed ^ 0x41526374)
    q_spec = build_question("pie_chart", skill, visual.data, rng)
    correct_answer = solve_task_data("pie_chart", skill, visual.data)
    check_answer_leakage(q_spec.question, q_spec.answer_type, correct_answer, q_spec.choices)

    return Task(
        generator_version=visual.generator_version,
        task_id=visual.task_id,
        family=visual.family,
        skill=visual.skill,
        difficulty=visual.difficulty,
        seed=visual.seed,
        image_path=visual.image_path,
        image_sha256=visual.image_sha256,
        image_size=visual.image_size,
        data=visual.data,
        question=q_spec.question,
        answer_type=q_spec.answer_type,
        choices=q_spec.choices,
        correct_answer=correct_answer,
        tolerance=q_spec.tolerance,
        tolerance_mode=q_spec.tolerance_mode,
        unit_scale=q_spec.unit_scale,
    )
