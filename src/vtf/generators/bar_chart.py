import hashlib
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from vtf.answers.bar_chart import solve_bar_chart
from vtf.questions.bar_chart import build_bar_chart_question
from vtf.schemas import Task

GENERATOR_VERSION = "1.0"
LABEL_POOL: tuple[str, ...] = (
    "A",
    "B",
    "C",
    "D",
    "E",
    "F",
    "G",
    "H",
    "I",
    "J",
    "K",
    "L",
)
MAX_TIE_RETRIES = 100
EPS = 1e-9


@dataclass(frozen=True)
class BarChartSpec:
    labels: list[str]
    values: list[float]
    seed: int
    n_bars: int
    min_gap_pct: float


def _has_clear_top_gap(values: list[float], min_gap_pct: float) -> bool:
    if len(values) < 2:
        return len(values) == 1
    ordered = sorted(values, reverse=True)
    v_first, v_second = ordered[0], ordered[1]
    gap_ratio = (v_first - v_second) / max(abs(v_first), EPS)
    return gap_ratio >= (min_gap_pct / 100.0)


def generate_bar_chart_spec(
    seed: int,
    *,
    n_bars: int = 6,
    min_gap_pct: float = 5.0,
) -> BarChartSpec:
    if n_bars < 2 or n_bars > len(LABEL_POOL):
        raise ValueError(f"n_bars must be between 2 and {len(LABEL_POOL)}, got {n_bars}")
    if min_gap_pct <= 0.0 or min_gap_pct >= 100.0:
        raise ValueError(f"min_gap_pct must be in (0, 100), got {min_gap_pct}")

    rng = np.random.default_rng(seed)
    labels = list(LABEL_POOL[:n_bars])

    for _ in range(MAX_TIE_RETRIES):
        raw_values = rng.integers(10, 101, size=n_bars)
        values = [float(v) for v in raw_values.tolist()]
        if _has_clear_top_gap(values, min_gap_pct):
            return BarChartSpec(
                labels=labels,
                values=values,
                seed=seed,
                n_bars=n_bars,
                min_gap_pct=min_gap_pct,
            )

    raise ValueError(
        f"Failed to satisfy min_gap_pct={min_gap_pct} after {MAX_TIE_RETRIES} attempts"
    )


def _check_boxes_in_bounds(
    artists: list[Any],
    renderer: Any,
    fig_bbox: Any,
    kind: str,
) -> list[Any]:
    boxes: list[Any] = []
    for artist in artists:
        if hasattr(artist, "get_visible") and not artist.get_visible():
            continue
        if hasattr(artist, "get_text") and not str(artist.get_text()).strip():
            continue
        bbox = artist.get_window_extent(renderer=renderer)
        if bbox.width <= 0 or bbox.height <= 0:
            continue
        if bbox.x0 < fig_bbox.x0 or bbox.x1 > fig_bbox.x1:
            raise ValueError(f"Chart {kind} clipped horizontally outside canvas bounds")
        if bbox.y0 < fig_bbox.y0 or bbox.y1 > fig_bbox.y1:
            raise ValueError(f"Chart {kind} clipped vertically outside canvas bounds")
        boxes.append(bbox)
    return boxes


def _assert_no_pairwise_overlap(boxes: list[Any], kind: str) -> None:
    for idx, box_a in enumerate(boxes):
        for box_b in boxes[idx + 1 :]:
            if box_a.overlaps(box_b):
                raise ValueError(f"Chart {kind} overlap")


def _check_layout_legibility(fig: Figure, ax: Any) -> None:
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()  # type: ignore[attr-defined]
    fig_bbox = fig.get_window_extent(renderer=renderer)

    x_min, x_max = ax.get_xlim()
    y_min, y_max = ax.get_ylim()
    visible_xticks = [
        t for t in ax.get_xticklabels()
        if x_min - EPS <= float(t.get_position()[0]) <= x_max + EPS
    ]
    visible_yticks = [
        t for t in ax.get_yticklabels()
        if y_min - EPS <= float(t.get_position()[1]) <= y_max + EPS
    ]

    x_boxes = _check_boxes_in_bounds(visible_xticks, renderer, fig_bbox, "x-tick")
    y_boxes = _check_boxes_in_bounds(visible_yticks, renderer, fig_bbox, "y-tick")
    _assert_no_pairwise_overlap(x_boxes, "x-tick labels")
    _assert_no_pairwise_overlap(y_boxes, "y-tick labels")

    xlabel_boxes = _check_boxes_in_bounds([ax.xaxis.label], renderer, fig_bbox, "x-axis label")
    ylabel_boxes = _check_boxes_in_bounds([ax.yaxis.label], renderer, fig_bbox, "y-axis label")
    _check_boxes_in_bounds([ax.title], renderer, fig_bbox, "title")

    for tick_box in x_boxes:
        for label_box in xlabel_boxes:
            if tick_box.overlaps(label_box):
                raise ValueError("Chart x-tick labels overlap x-axis label")
    for tick_box in y_boxes:
        for label_box in ylabel_boxes:
            if tick_box.overlaps(label_box):
                raise ValueError("Chart y-tick labels overlap y-axis label")


def render_bar_chart(spec: BarChartSpec, output_path: Path) -> tuple[str, tuple[int, int]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=120)
    try:
        positions = np.arange(len(spec.labels))
        ax.bar(positions, spec.values, color="#2b6cb0", width=0.6)
        ax.set_xticks(positions)
        ax.set_xticklabels(spec.labels)
        ax.set_xlabel("Category")
        ax.set_ylabel("Value")
        ax.set_title("Category Values")
        ax.set_ylim(0, max(spec.values) * 1.15)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        fig.tight_layout()

        _check_layout_legibility(fig, ax)

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=120, metadata={"Software": None})
        png_bytes = buf.getvalue()
    finally:
        plt.close(fig)

    output_path.write_bytes(png_bytes)
    with Image.open(io.BytesIO(png_bytes)) as img:
        image_size = (img.width, img.height)
    sha256 = hashlib.sha256(png_bytes).hexdigest()
    return sha256, image_size


def generate_bar_chart_task(
    task_id: str,
    seed: int,
    image_path: Path,
    *,
    image_rel_path: str | None = None,
    n_bars: int = 6,
    min_gap_pct: float = 5.0,
) -> Task:
    spec = generate_bar_chart_spec(seed, n_bars=n_bars, min_gap_pct=min_gap_pct)
    image_sha256, image_size = render_bar_chart(spec, image_path)
    data: dict[str, Any] = {"labels": spec.labels, "values": spec.values}
    correct_answer = solve_bar_chart(data)
    return Task(
        generator_version=GENERATOR_VERSION,
        task_id=task_id,
        family="bar_chart",
        skill="argmax",
        difficulty={"n_bars": n_bars, "min_gap_pct": min_gap_pct},
        seed=seed,
        image_path=image_rel_path or image_path.as_posix(),
        image_sha256=image_sha256,
        image_size=image_size,
        data=data,
        question=build_bar_chart_question(),
        answer_type="label",
        correct_answer=correct_answer,
    )
