from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vtf.answers.solver import solve_task_data
from vtf.generators.common import (
    EPS,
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

GENERATOR_VERSION = "1.0"
GROUPED_BAR_SKILLS: tuple[str, ...] = (
    "argmax",
    "compare",
    "count",
    "sum_diff",
    "read_legend",
)
SERIES_NAMES: tuple[str, str] = ("Series Alpha", "Series Beta")


def _sample_grouped_data(
    seed: int,
    knobs: DifficultyKnobs,
    skill: str,
    target_slot: int | None,
) -> tuple[list[str], list[float], list[float]]:
    rng = np.random.default_rng(seed)
    n_cats = min(knobs.n_items, 8)
    categories = list(ITEM_LABELS[:n_cats])

    for _ in range(MAX_TIE_RETRIES):
        alpha = [float(v) for v in rng.integers(15, 95, size=n_cats).tolist()]
        beta = [float(v) for v in rng.integers(15, 95, size=n_cats).tolist()]
        if skill == "argmax":
            if not has_top_k_gap(alpha, knobs.min_gap_pct, k=2):
                continue
            if not has_top_k_gap(beta, knobs.min_gap_pct, k=2):
                continue
            alpha_top = int(np.argmax(alpha))
            beta_top = int(np.argmax(beta))
            beta[alpha_top], beta[beta_top] = beta[beta_top], beta[alpha_top]
            totals = [a + b for a, b in zip(alpha, beta, strict=True)]
            if not has_top_k_gap(totals, knobs.min_gap_pct, k=2):
                continue
            if target_slot is not None:
                slot = target_slot % len(totals)
                alpha[slot], alpha[alpha_top] = alpha[alpha_top], alpha[slot]
                beta[slot], beta[alpha_top] = beta[alpha_top], beta[slot]
            return categories, alpha, beta

        if skill == "compare":
            hi, lo = max(alpha), min(alpha)
            if (hi - lo) / max(hi, EPS) < (knobs.min_gap_pct / 100.0):
                continue
            return categories, alpha, beta

        if skill == "read_legend":
            series_gaps_ok = all(
                abs(a - b) / max(a, b, EPS) >= (knobs.min_gap_pct / 100.0)
                for a, b in zip(alpha, beta, strict=True)
            )
            if not series_gaps_ok:
                continue
            return categories, alpha, beta

        return categories, alpha, beta

    raise ValueError(
        f"Failed to satisfy grouped_bar min_gap_pct={knobs.min_gap_pct} after {MAX_TIE_RETRIES}"
    )


def generate_grouped_bar_visual(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    skill: str = "read_legend",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> GeneratedVisual:
    if skill not in GROUPED_BAR_SKILLS:
        raise ValueError(f"Unsupported skill {skill!r} for grouped_bar")

    cfg = knobs or DifficultyKnobs()
    categories, alpha, beta = _sample_grouped_data(seed, cfg, skill, target_slot)
    rng = np.random.default_rng(seed ^ 0x778899AA)
    totals = [a + b for a, b in zip(alpha, beta, strict=True)]
    target_series = SERIES_NAMES[0]

    data: dict[str, Any] = {
        "labels": categories,
        "categories": categories,
        "values": totals if skill == "argmax" else alpha,
        "series_names": list(SERIES_NAMES),
        "series_values": {SERIES_NAMES[0]: alpha, SERIES_NAMES[1]: beta},
        "target_series": target_series,
    }

    if skill == "read_legend":
        data["candidate_labels"] = list(SERIES_NAMES)
        cat_idx = int(rng.integers(0, len(categories)))
        if target_slot is not None:
            want_alpha = target_slot % 2 == 0
            needs_swap = (want_alpha and alpha[cat_idx] < beta[cat_idx]) or (
                not want_alpha and beta[cat_idx] < alpha[cat_idx]
            )
            if needs_swap:
                alpha[cat_idx], beta[cat_idx] = beta[cat_idx], alpha[cat_idx]
        data["target_category"] = categories[cat_idx]
    elif skill == "compare":
        i, j = select_pair_with_gap(alpha, cfg.min_gap_pct, rng)
        win_idx, lose_idx = (i, j) if alpha[i] > alpha[j] else (j, i)
        if target_slot is not None and (target_slot % 2 == 1):
            data["compare_a"], data["compare_b"] = categories[lose_idx], categories[win_idx]
        else:
            data["compare_a"], data["compare_b"] = categories[win_idx], categories[lose_idx]
    elif skill == "count":
        data["threshold"] = select_clear_threshold(
            alpha,
            rng,
            candidates=[float(c) for c in range(25, 85, 5)],
            margin=6.0,
        )
    elif skill == "sum_diff":
        data["item_a"] = categories[0]
        data["item_b"] = categories[1]
        data["op"] = choose_sum_diff_op(target_slot, rng)

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
    try:
        x_pos = np.arange(len(categories))
        width = 0.36
        bars_a = ax.bar(x_pos - width / 2, alpha, width, label=SERIES_NAMES[0], color="#2b6cb0")
        bars_b = ax.bar(x_pos + width / 2, beta, width, label=SERIES_NAMES[1], color="#dd6b20")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(
            categories,
            fontsize=cfg.label_font_size,
            rotation=cfg.rotation,
            ha="right" if cfg.rotation > 0 else "center",
        )
        ax.tick_params(axis="y", labelsize=cfg.label_font_size)
        ax.set_xlabel("Category", fontsize=cfg.label_font_size)
        ax.set_ylabel("Value", fontsize=cfg.label_font_size)
        ax.set_title("Grouped Series Comparison", fontsize=cfg.label_font_size + 2)
        y_max = max(*alpha, *beta) * 1.32
        ax.set_ylim(0, y_max)
        apply_clutter_and_distractors(ax, cfg, rng, y_max=y_max)

        text_artists: list[Any] = []
        if skill == "sum_diff":
            for bar, val in zip([*bars_a, *bars_b], [*alpha, *beta], strict=True):
                artist = ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + y_max * 0.012,
                    f"{int(round(val))}",
                    ha="center",
                    va="bottom",
                    fontsize=max(6, cfg.label_font_size - 2),
                )
                text_artists.append(artist)

        legend = ax.legend(
            loc="upper center",
            ncol=2,
            fontsize=max(7, cfg.label_font_size - 1),
        )
        fig.tight_layout()
        check_axes_legibility(fig, ax)
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        fig_bbox = fig.get_window_extent(renderer=renderer)
        legend_boxes = check_boxes_in_bounds([legend], renderer, fig_bbox, "grouped bar legend")
        if text_artists:
            text_boxes = check_boxes_in_bounds(
                text_artists,
                renderer,
                fig_bbox,
                "grouped bar value annotation",
            )
            for t_box in text_boxes:
                for l_box in legend_boxes:
                    if t_box.overlaps(l_box):
                        raise ValueError("Grouped bar value annotation overlaps legend")
        image_sha256, image_size = finalize_figure_png(fig, image_path, cfg, seed)
    finally:
        close_figure(fig)

    return GeneratedVisual(
        generator_version=GENERATOR_VERSION,
        task_id=task_id,
        family="grouped_bar",
        skill=skill,
        difficulty=cfg.model_dump(),
        seed=seed,
        image_path=image_rel_path or image_path.as_posix(),
        image_sha256=image_sha256,
        image_size=image_size,
        data=data,
    )


def generate_grouped_bar_task(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    skill: str = "read_legend",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> Task:
    visual = generate_grouped_bar_visual(
        task_id=task_id,
        seed=seed,
        image_path=image_path,
        image_rel_path=image_rel_path,
        skill=skill,
        knobs=knobs,
        target_slot=target_slot,
    )
    rng = np.random.default_rng(seed ^ 0x41526374)
    q_spec = build_question("grouped_bar", skill, visual.data, rng)
    correct_answer = solve_task_data("grouped_bar", skill, visual.data)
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
