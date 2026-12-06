from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vtf.answers.solver import solve_task_data
from vtf.generators.common import (
    MAX_TIE_RETRIES,
    apply_clutter_and_distractors,
    check_axes_legibility,
    check_boxes_in_bounds,
    choose_sum_diff_op,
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
LINE_CHART_SKILLS: tuple[str, ...] = (
    "argmax",
    "read_value",
    "compare",
    "find_trend",
    "count",
    "sum_diff",
)


def _sample_trend_values(
    n_items: int,
    increasing: bool,
    rng: np.random.Generator,
) -> list[float]:
    start = float(rng.integers(15, 32)) if increasing else float(rng.integers(72, 95))
    end = float(rng.integers(72, 95)) if increasing else float(rng.integers(15, 32))
    base = np.linspace(start, end, n_items)
    jitter = rng.integers(-4, 5, size=n_items).astype(float)
    jitter[0] = 0.0
    jitter[-1] = 0.0
    return [float(round(max(5.0, min(100.0, v)))) for v in (base + jitter).tolist()]


def _sample_line_values(
    seed: int,
    knobs: DifficultyKnobs,
    skill: str,
    target_slot: int | None,
) -> tuple[list[str], list[float]]:
    rng = np.random.default_rng(seed)
    labels = [f"T{i + 1}" for i in range(knobs.n_items)]

    if skill == "find_trend":
        increasing = (target_slot % 2 == 0) if target_slot is not None else bool(rng.integers(0, 2))
        values = _sample_trend_values(knobs.n_items, increasing, rng)
        return labels, values

    for _ in range(MAX_TIE_RETRIES):
        values = [float(v) for v in rng.integers(12, 98, size=knobs.n_items).tolist()]
        if has_top_k_gap(values, knobs.min_gap_pct, k=2):
            if skill == "argmax" and target_slot is not None:
                slot = target_slot % len(values)
                max_idx = int(np.argmax(values))
                values[slot], values[max_idx] = values[max_idx], values[slot]
            return labels, values

    raise ValueError(
        f"Failed to satisfy min_gap_pct={knobs.min_gap_pct} after {MAX_TIE_RETRIES} attempts"
    )


def generate_line_chart_visual(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    skill: str = "find_trend",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> GeneratedVisual:
    if skill not in LINE_CHART_SKILLS:
        raise ValueError(f"Unsupported skill {skill!r} for line_chart")

    cfg = knobs or DifficultyKnobs()
    labels, values = _sample_line_values(seed, cfg, skill, target_slot)
    rng = np.random.default_rng(seed ^ 0x24681357)
    data: dict[str, Any] = {"labels": labels, "values": values}

    threshold: float | None = None
    annotate = skill in {"read_value", "sum_diff"}

    if skill == "read_value":
        idx = (target_slot % len(labels)) if target_slot is not None else int(
            rng.integers(0, len(labels))
        )
        data["target_label"] = labels[idx]
    elif skill == "compare":
        i, j = select_pair_with_gap(values, cfg.min_gap_pct, rng)
        win_idx, lose_idx = (i, j) if values[i] > values[j] else (j, i)
        if target_slot is not None and (target_slot % 2 == 1):
            data["compare_a"], data["compare_b"] = labels[lose_idx], labels[win_idx]
        else:
            data["compare_a"], data["compare_b"] = labels[win_idx], labels[lose_idx]
    elif skill == "count":
        threshold = select_clear_threshold(
            values,
            rng,
            candidates=[float(c) for c in range(25, 81, 5)],
            margin=6.0,
        )
        data["threshold"] = threshold
    elif skill == "sum_diff":
        i, j = 0, len(values) - 1
        data["item_a"] = labels[i]
        data["item_b"] = labels[j]
        data["op"] = choose_sum_diff_op(target_slot, rng)
    elif skill == "find_trend":
        data["use_boolean"] = True

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
    try:
        positions = np.arange(len(labels))
        ax.plot(positions, values, marker="o", linewidth=2.2, markersize=6, color="#2b6cb0")
        ax.set_xticks(positions)
        ax.set_xticklabels(
            labels,
            fontsize=cfg.label_font_size,
            rotation=cfg.rotation,
            ha="right" if cfg.rotation > 0 else "center",
        )
        ax.tick_params(axis="y", labelsize=cfg.label_font_size)
        ax.set_xlabel("Time Step", fontsize=cfg.label_font_size)
        ax.set_ylabel("Value", fontsize=cfg.label_font_size)
        ax.set_title("Series Trend", fontsize=cfg.label_font_size + 2)
        y_max = max(values) * 1.22
        ax.set_ylim(0, y_max)
        apply_clutter_and_distractors(ax, cfg, rng, y_max=y_max)

        if threshold is not None:
            ax.axhline(threshold, color="#c53030", linestyle="--", linewidth=1.2, alpha=0.8)

        text_artists: list[Any] = []
        if annotate:
            for x_pos, y_val in zip(positions, values, strict=True):
                artist = ax.text(
                    float(x_pos),
                    y_val + y_max * 0.025,
                    f"{int(round(y_val))}",
                    ha="center",
                    va="bottom",
                    fontsize=max(7, cfg.label_font_size - 1),
                )
                text_artists.append(artist)

        fig.tight_layout()
        check_axes_legibility(fig, ax)
        if text_artists:
            renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
            check_boxes_in_bounds(
                text_artists,
                renderer,
                fig.get_window_extent(renderer=renderer),
                "line value annotation",
            )
        image_sha256, image_size = finalize_figure_png(fig, image_path, cfg, seed)
    finally:
        close_figure(fig)

    return GeneratedVisual(
        generator_version=GENERATOR_VERSION,
        task_id=task_id,
        family="line_chart",
        skill=skill,
        difficulty=cfg.model_dump(),
        seed=seed,
        image_path=image_rel_path or image_path.as_posix(),
        image_sha256=image_sha256,
        image_size=image_size,
        data=data,
    )


def generate_line_chart_task(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    skill: str = "find_trend",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> Task:
    visual = generate_line_chart_visual(
        task_id=task_id,
        seed=seed,
        image_path=image_path,
        image_rel_path=image_rel_path,
        skill=skill,
        knobs=knobs,
        target_slot=target_slot,
    )
    rng = np.random.default_rng(seed ^ 0x41526374)
    q_spec = build_question("line_chart", skill, visual.data, rng)
    correct_answer = solve_task_data("line_chart", skill, visual.data)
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
