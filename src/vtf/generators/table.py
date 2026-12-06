from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from vtf.answers.solver import solve_task_data
from vtf.generators.common import (
    MAX_TIE_RETRIES,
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
TABLE_SKILLS: tuple[str, ...] = (
    "read_value",
    "compare",
    "rank",
    "count",
    "sum_diff",
    "locate_position",
    "argmax",
)
TABLE_COLUMNS: tuple[str, ...] = ("Metric A", "Metric B", "Metric C")


def _sample_table_matrix(
    seed: int,
    knobs: DifficultyKnobs,
    skill: str,
    target_slot: int | None,
) -> tuple[list[str], list[str], list[list[float]], str]:
    rng = np.random.default_rng(seed)
    n_rows = min(knobs.n_items, 10)
    rows = [f"R{i + 1}" for i in range(n_rows)]
    cols = list(TABLE_COLUMNS)
    target_col = cols[int(rng.integers(0, len(cols)))]
    c_idx = cols.index(target_col)
    k = 3 if skill == "rank" else 2

    for _ in range(MAX_TIE_RETRIES):
        matrix: list[list[float]] = []
        for _r in range(n_rows):
            matrix.append([float(v) for v in rng.integers(12, 99, size=len(cols)).tolist()])
        col_vals = [row[c_idx] for row in matrix]
        if len(set(col_vals)) != len(col_vals):
            continue
        if not has_top_k_gap(col_vals, knobs.min_gap_pct, k=k):
            continue

        if target_slot is not None and skill in {"argmax", "rank"}:
            slot = target_slot % n_rows
            ordered = sorted(range(n_rows), key=lambda i: col_vals[i], reverse=True)
            chosen_idx = ordered[1 if skill == "rank" else 0]
            matrix[slot][c_idx], matrix[chosen_idx][c_idx] = (
                matrix[chosen_idx][c_idx],
                matrix[slot][c_idx],
            )
        return rows, cols, matrix, target_col

    raise ValueError(
        f"Failed to satisfy table constraints after {MAX_TIE_RETRIES} attempts"
    )


def generate_table_visual(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    skill: str = "read_value",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> GeneratedVisual:
    if skill not in TABLE_SKILLS:
        raise ValueError(f"Unsupported skill {skill!r} for table")

    cfg = knobs or DifficultyKnobs()
    rows, cols, matrix, target_col = _sample_table_matrix(seed, cfg, skill, target_slot)
    c_idx = cols.index(target_col)
    col_vals = [row[c_idx] for row in matrix]
    rng = np.random.default_rng(seed ^ 0x99AABBCC)

    data: dict[str, Any] = {
        "labels": rows,
        "rows": rows,
        "columns": cols,
        "matrix": matrix,
        "values": col_vals,
        "target_col": target_col,
    }

    if skill == "read_value":
        r_idx = (target_slot % len(rows)) if target_slot is not None else int(
            rng.integers(0, len(rows))
        )
        data["target_row"] = rows[r_idx]
    elif skill == "locate_position":
        r_idx = (target_slot % len(rows)) if target_slot is not None else int(
            rng.integers(0, len(rows))
        )
        data["target_value"] = col_vals[r_idx]
    elif skill == "compare":
        i, j = select_pair_with_gap(col_vals, cfg.min_gap_pct, rng)
        win_idx, lose_idx = (i, j) if col_vals[i] > col_vals[j] else (j, i)
        if target_slot is not None and (target_slot % 2 == 1):
            data["compare_a"], data["compare_b"] = rows[lose_idx], rows[win_idx]
        else:
            data["compare_a"], data["compare_b"] = rows[win_idx], rows[lose_idx]
    elif skill == "count":
        data["threshold"] = select_clear_threshold(
            col_vals,
            rng,
            candidates=[float(c) for c in range(25, 81, 5)],
            margin=4.0,
        )
    elif skill == "sum_diff":
        data["item_a"] = rows[0]
        data["item_b"] = rows[1]
        data["op"] = choose_sum_diff_op(target_slot, rng)

    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
    try:
        ax.axis("off")
        cell_text = [[str(int(round(v))) for v in row] for row in matrix]
        table = ax.table(
            cellText=cell_text,
            rowLabels=rows,
            colLabels=cols,
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(cfg.label_font_size)
        row_scale = 1.35 if len(rows) <= 6 else max(0.95, 9.0 / (len(rows) + 1))
        table.scale(1.0, row_scale)
        ax.set_title("Data Summary Table", fontsize=cfg.label_font_size + 2, pad=12)
        fig.tight_layout()
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
        fig_bbox = fig.get_window_extent(renderer=renderer)
        check_boxes_in_bounds([table, ax.title], renderer, fig_bbox, "table/title")
        image_sha256, image_size = finalize_figure_png(fig, image_path, cfg, seed)
    finally:
        close_figure(fig)

    return GeneratedVisual(
        generator_version=GENERATOR_VERSION,
        task_id=task_id,
        family="table",
        skill=skill,
        difficulty=cfg.model_dump(),
        seed=seed,
        image_path=image_rel_path or image_path.as_posix(),
        image_sha256=image_sha256,
        image_size=image_size,
        data=data,
    )


def generate_table_task(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    skill: str = "read_value",
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> Task:
    visual = generate_table_visual(
        task_id=task_id,
        seed=seed,
        image_path=image_path,
        image_rel_path=image_rel_path,
        skill=skill,
        knobs=knobs,
        target_slot=target_slot,
    )
    rng = np.random.default_rng(seed ^ 0x41526374)
    q_spec = build_question("table", skill, visual.data, rng)
    correct_answer = solve_task_data("table", skill, visual.data)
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
