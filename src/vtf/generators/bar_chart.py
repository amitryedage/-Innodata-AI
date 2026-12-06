from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vtf.answers.bar_chart import solve_bar_chart
from vtf.answers.solver import solve_task_data
from vtf.generators.common import (
    DEFAULT_COLORS,
    ITEM_LABELS,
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

GENERATOR_VERSION = "1.1"
BAR_CHART_SKILLS: tuple[str, ...] = (
    "argmax",
    "read_value",
    "compare",
    "rank",
    "count",
    "sum_diff",
)


@dataclass(frozen=True)
class BarChartSpec:
    labels: list[str]
    values: list[float]
    seed: int
    n_bars: int
    min_gap_pct: float


def _place_target(
    values: list[float],
    target_slot: int | None,
    *,
    rank_pos: int = 0,
) -> list[float]:
    if target_slot is None:
        return values
    slot = target_slot % len(values)
    ordered = sorted(range(len(values)), key=lambda i: values[i], reverse=True)
    current_idx = ordered[rank_pos]
    updated = list(values)
    updated[slot], updated[current_idx] = updated[current_idx], updated[slot]
    return updated


def generate_bar_chart_spec(
    seed: int,
    *,
    n_bars: int = 6,
    min_gap_pct: float = 5.0,
    top_k: int = 2,
    target_slot: int | None = None,
    rank_pos: int = 0,
) -> BarChartSpec:
    if n_bars < 2 or n_bars > len(ITEM_LABELS):
        raise ValueError(f"n_bars must be between 2 and {len(ITEM_LABELS)}, got {n_bars}")
    if min_gap_pct <= 0.0 or min_gap_pct >= 100.0:
        raise ValueError(f"min_gap_pct must be in (0, 100), got {min_gap_pct}")

    rng = np.random.default_rng(seed)
    labels = list(ITEM_LABELS[:n_bars])

    for _ in range(MAX_TIE_RETRIES):
        raw_values = rng.integers(12, 101, size=n_bars)
        values = [float(v) for v in raw_values.tolist()]
        if has_top_k_gap(values, min_gap_pct, k=top_k):
            placed = _place_target(values, target_slot, rank_pos=rank_pos)
            return BarChartSpec(
                labels=labels,
                values=placed,
                seed=seed,
                n_bars=n_bars,
                min_gap_pct=min_gap_pct,
            )

    raise ValueError(
        f"Failed to satisfy min_gap_pct={min_gap_pct} after {MAX_TIE_RETRIES} attempts"
    )


def render_bar_chart(
    spec: BarChartSpec,
    output_path: Path,
    *,
    knobs: DifficultyKnobs | None = None,
    annotate_values: bool = False,
    threshold: float | None = None,
) -> tuple[str, tuple[int, int]]:
    cfg = knobs or DifficultyKnobs(n_items=spec.n_bars, min_gap_pct=spec.min_gap_pct)
    rng = np.random.default_rng(spec.seed ^ 0xA5A5A5A5)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
    try:
        positions = np.arange(len(spec.labels))
        colors = [DEFAULT_COLORS[i % len(DEFAULT_COLORS)] for i in range(len(spec.labels))]
        bar_colors = colors if cfg.clutter > 0 else "#2b6cb0"
        bars = ax.bar(positions, spec.values, color=bar_colors, width=0.6)
        ax.set_xticks(positions)
        ax.set_xticklabels(
            spec.labels,
            fontsize=cfg.label_font_size,
            rotation=cfg.rotation,
            ha="right" if cfg.rotation > 0 else "center",
        )
        ax.tick_params(axis="y", labelsize=cfg.label_font_size)
        ax.set_xlabel("Category", fontsize=cfg.label_font_size)
        ax.set_ylabel("Value", fontsize=cfg.label_font_size)
        ax.set_title("Category Values", fontsize=cfg.label_font_size + 2)
        y_max = max(spec.values) * 1.2
        ax.set_ylim(0, y_max)
        apply_clutter_and_distractors(ax, cfg, rng, y_max=y_max)

        if threshold is not None:
            ax.axhline(threshold, color="#c53030", linestyle="--", linewidth=1.2, alpha=0.8)

        text_artists: list[Any] = []
        if annotate_values:
            for bar, val in zip(bars, spec.values, strict=True):
                artist = ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + y_max * 0.015,
                    f"{int(round(val))}",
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
                "bar value annotation",
            )
        return finalize_figure_png(fig, output_path, cfg, spec.seed)
    finally:
        close_figure(fig)


def generate_bar_chart_visual(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    n_bars: int = 6,
    min_gap_pct: float = 5.0,
    skill: str = "argmax",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> GeneratedVisual:
    if skill not in BAR_CHART_SKILLS:
        raise ValueError(f"Unsupported skill {skill!r} for bar_chart")

    cfg = knobs or DifficultyKnobs(n_items=n_bars, min_gap_pct=min_gap_pct)
    top_k = 3 if skill == "rank" else 2
    rank_pos = 1 if skill == "rank" else 0
    spec = generate_bar_chart_spec(
        seed,
        n_bars=cfg.n_items,
        min_gap_pct=cfg.min_gap_pct,
        top_k=top_k,
        target_slot=target_slot if skill in {"argmax", "rank"} else None,
        rank_pos=rank_pos,
    )
    rng = np.random.default_rng(seed ^ 0x13572468)
    data: dict[str, Any] = {"labels": spec.labels, "values": spec.values}

    annotate = skill in {"read_value", "sum_diff"}
    threshold: float | None = None

    if skill == "read_value":
        idx = (target_slot % len(spec.labels)) if target_slot is not None else int(
            rng.integers(0, len(spec.labels))
        )
        data["target_label"] = spec.labels[idx]
    elif skill == "compare":
        i, j = select_pair_with_gap(spec.values, cfg.min_gap_pct, rng)
        win_idx, lose_idx = (i, j) if spec.values[i] > spec.values[j] else (j, i)
        if target_slot is not None and (target_slot % 2 == 1):
            data["compare_a"], data["compare_b"] = spec.labels[lose_idx], spec.labels[win_idx]
        else:
            data["compare_a"], data["compare_b"] = spec.labels[win_idx], spec.labels[lose_idx]
    elif skill == "count":
        threshold = select_clear_threshold(
            spec.values,
            rng,
            candidates=[float(c) for c in range(25, 81, 5)],
            margin=6.0,
        )
        data["threshold"] = threshold
    elif skill == "sum_diff":
        i, j = select_pair_with_gap(spec.values, cfg.min_gap_pct, rng)
        data["item_a"] = spec.labels[i]
        data["item_b"] = spec.labels[j]
        data["op"] = choose_sum_diff_op(target_slot, rng)

    image_sha256, image_size = render_bar_chart(
        spec,
        image_path,
        knobs=cfg,
        annotate_values=annotate,
        threshold=threshold,
    )
    legacy_argmax = skill == "argmax" and knobs is None and target_slot is None
    return GeneratedVisual(
        generator_version=GENERATOR_VERSION,
        task_id=task_id,
        family="bar_chart",
        skill=skill,
        difficulty=cfg.model_dump(),
        seed=seed,
        image_path=image_rel_path or image_path.as_posix(),
        image_sha256=image_sha256,
        image_size=image_size,
        data=data,
        legacy_bar_argmax=legacy_argmax,
    )


def generate_bar_chart_task(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    n_bars: int = 6,
    min_gap_pct: float = 5.0,
    skill: str = "argmax",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> Task:
    visual = generate_bar_chart_visual(
        task_id=task_id,
        seed=seed,
        image_path=image_path,
        image_rel_path=image_rel_path,
        n_bars=n_bars,
        min_gap_pct=min_gap_pct,
        skill=skill,
        knobs=knobs,
        target_slot=target_slot,
    )
    rng = np.random.default_rng(seed ^ 0x41526374)
    q_spec = build_question(
        "bar_chart",
        skill,
        visual.data,
        rng,
        legacy_bar_argmax=visual.legacy_bar_argmax,
    )
    correct_answer = (
        solve_bar_chart(visual.data)
        if skill == "argmax"
        else solve_task_data("bar_chart", skill, visual.data)
    )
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
