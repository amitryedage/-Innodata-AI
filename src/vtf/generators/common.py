import hashlib
import io
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from PIL.PngImagePlugin import PngInfo

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from vtf.generators.difficulty import DifficultyKnobs

EPS = 1e-9
MAX_TIE_RETRIES = 100

DEFAULT_COLORS: tuple[str, ...] = (
    "#2b6cb0",
    "#dd6b20",
    "#2f855a",
    "#805ad5",
    "#c53030",
    "#319795",
    "#d69e2e",
    "#718096",
    "#b83280",
    "#3182ce",
    "#38a169",
    "#e53e3e",
)

ITEM_LABELS: tuple[str, ...] = (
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


def has_top_k_gap(values: list[float], min_gap_pct: float, *, k: int = 2) -> bool:
    effective_k = min(k, len(values))
    if effective_k < 2:
        return True
    ordered = sorted(values, reverse=True)
    for idx in range(effective_k - 1):
        v_hi, v_lo = ordered[idx], ordered[idx + 1]
        gap_ratio = (v_hi - v_lo) / max(abs(v_hi), EPS)
        if gap_ratio < (min_gap_pct / 100.0):
            return False
    return True


def has_pairwise_gap(values: list[float], min_gap_pct: float) -> bool:
    if len(values) < 2:
        return True
    ordered = sorted(values, reverse=True)
    scale = max(abs(ordered[0]), EPS)
    for idx in range(len(ordered) - 1):
        if (ordered[idx] - ordered[idx + 1]) / scale < (min_gap_pct / 100.0):
            return False
    return True


def choose_sum_diff_op(target_slot: int | None, rng: np.random.Generator) -> str:
    slot = target_slot if target_slot is not None else int(rng.integers(0, 2))
    return "sum" if slot % 2 == 0 else "diff"


def select_pair_with_gap(
    values: list[float],
    min_gap_pct: float,
    rng: np.random.Generator,
) -> tuple[int, int]:
    candidates: list[tuple[int, int]] = []
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            hi = max(abs(values[i]), abs(values[j]), EPS)
            if abs(values[i] - values[j]) / hi >= (min_gap_pct / 100.0):
                candidates.append((i, j))
    if not candidates:
        raise ValueError("Unable to find pair satisfying min_gap_pct")
    return candidates[int(rng.integers(0, len(candidates)))]


def select_clear_threshold(
    values: list[float],
    rng: np.random.Generator,
    *,
    candidates: list[float],
    margin: float = 6.0,
) -> float:
    for candidate in rng.permutation(candidates).tolist():
        thresh = float(candidate)
        if all(abs(v - thresh) >= margin for v in values):
            return thresh

    ordered = sorted(set(values))
    if len(ordered) >= 2:
        best_mid = max(
            ((ordered[i] + ordered[i + 1]) / 2.0, ordered[i + 1] - ordered[i])
            for i in range(len(ordered) - 1)
        )
        if best_mid[1] > EPS:
            return round(best_mid[0], 1)
    raise ValueError("Unable to find unambiguous count threshold distinct from values")


def check_boxes_in_bounds(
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


def assert_no_pairwise_overlap(boxes: list[Any], kind: str) -> None:
    for idx, box_a in enumerate(boxes):
        for box_b in boxes[idx + 1 :]:
            if box_a.overlaps(box_b):
                raise ValueError(f"Chart {kind} overlap")


def check_axes_legibility(fig: Figure, ax: Any) -> None:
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

    x_boxes = check_boxes_in_bounds(visible_xticks, renderer, fig_bbox, "x-tick")
    y_boxes = check_boxes_in_bounds(visible_yticks, renderer, fig_bbox, "y-tick")
    assert_no_pairwise_overlap(x_boxes, "x-tick labels")
    assert_no_pairwise_overlap(y_boxes, "y-tick labels")

    xlabel_boxes = check_boxes_in_bounds([ax.xaxis.label], renderer, fig_bbox, "x-axis label")
    ylabel_boxes = check_boxes_in_bounds([ax.yaxis.label], renderer, fig_bbox, "y-axis label")
    check_boxes_in_bounds([ax.title], renderer, fig_bbox, "title")

    for tick_box in x_boxes:
        for label_box in xlabel_boxes:
            if tick_box.overlaps(label_box):
                raise ValueError("Chart x-tick labels overlap x-axis label")
    for tick_box in y_boxes:
        for label_box in ylabel_boxes:
            if tick_box.overlaps(label_box):
                raise ValueError("Chart y-tick labels overlap y-axis label")


def apply_clutter_and_distractors(
    ax: Any,
    knobs: DifficultyKnobs,
    rng: np.random.Generator,
    *,
    y_max: float,
) -> None:
    if knobs.clutter > 0.0:
        ax.minorticks_on()
        ax.grid(which="major", axis="both", linestyle="--", alpha=0.25 + 0.35 * knobs.clutter)
        ax.grid(which="minor", axis="both", linestyle=":", alpha=0.15 + 0.25 * knobs.clutter)
    else:
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    for idx in range(knobs.distractors):
        ref_y = float(rng.uniform(0.15 * y_max, 0.85 * y_max))
        ax.axhline(
            ref_y,
            color="#a0aec0",
            linestyle="-.",
            linewidth=1.0,
            alpha=0.6,
            label=f"_ref_{idx}",
        )


def finalize_figure_png(
    fig: Figure,
    output_path: Path,
    knobs: DifficultyKnobs,
    seed: int,
) -> tuple[str, tuple[int, int]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, metadata={"Software": None})
    png_bytes = buf.getvalue()

    needs_post = knobs.noise > 0.0 or knobs.blur > 0.0 or knobs.contrast < 1.0
    if needs_post:
        with Image.open(io.BytesIO(png_bytes)) as img:
            rgb = img.convert("RGB")
            if knobs.contrast < 1.0:
                rgb = ImageEnhance.Contrast(rgb).enhance(knobs.contrast)
            if knobs.blur > 0.0:
                rgb = rgb.filter(ImageFilter.GaussianBlur(radius=knobs.blur))
            if knobs.noise > 0.0:
                rng = np.random.default_rng(seed ^ 0x517CC1B7)
                arr = np.asarray(rgb, dtype=np.float32)
                sigma = knobs.noise * 255.0
                noisy = arr + rng.normal(0.0, sigma, size=arr.shape)
                rgb = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8), mode="RGB")
            out_buf = io.BytesIO()
            rgb.save(out_buf, format="PNG", pnginfo=PngInfo())
            png_bytes = out_buf.getvalue()

    output_path.write_bytes(png_bytes)
    with Image.open(io.BytesIO(png_bytes)) as final_img:
        image_size = (final_img.width, final_img.height)
    return hashlib.sha256(png_bytes).hexdigest(), image_size


def close_figure(fig: Figure) -> None:
    plt.close(fig)
