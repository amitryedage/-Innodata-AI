from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from vtf.generators.bar_chart import (
    BAR_CHART_SKILLS,
    generate_bar_chart_task,
    generate_bar_chart_visual,
)
from vtf.generators.difficulty import DifficultyKnobs, DifficultyPreset, knobs_for_preset
from vtf.generators.grouped_bar import (
    GROUPED_BAR_SKILLS,
    generate_grouped_bar_task,
    generate_grouped_bar_visual,
)
from vtf.generators.line_chart import (
    LINE_CHART_SKILLS,
    generate_line_chart_task,
    generate_line_chart_visual,
)
from vtf.generators.pie_chart import (
    PIE_CHART_SKILLS,
    generate_pie_chart_task,
    generate_pie_chart_visual,
)
from vtf.generators.table import TABLE_SKILLS, generate_table_task, generate_table_visual
from vtf.schemas import GeneratedVisual, Task

FAMILY_SKILLS: dict[str, tuple[str, ...]] = {
    "bar_chart": BAR_CHART_SKILLS,
    "line_chart": LINE_CHART_SKILLS,
    "pie_chart": PIE_CHART_SKILLS,
    "grouped_bar": GROUPED_BAR_SKILLS,
    "table": TABLE_SKILLS,
}

ALL_FAMILIES: tuple[str, ...] = tuple(FAMILY_SKILLS.keys())

BINARY_SKILLS: frozenset[str] = frozenset({"compare", "find_trend", "sum_diff"})


class _TaskBuilder(Protocol):
    def __call__(
        self,
        *,
        task_id: str,
        seed: int,
        image_path: Path,
        image_rel_path: str | None = None,
        skill: str = ...,
        knobs: DifficultyKnobs | None = None,
        target_slot: int | None = None,
    ) -> Task: ...


class _VisualBuilder(Protocol):
    def __call__(
        self,
        *,
        task_id: str,
        seed: int,
        image_path: Path,
        image_rel_path: str | None = None,
        skill: str = ...,
        knobs: DifficultyKnobs | None = None,
        target_slot: int | None = None,
    ) -> GeneratedVisual: ...


_TASK_BUILDERS: dict[str, _TaskBuilder] = {
    "bar_chart": generate_bar_chart_task,
    "line_chart": generate_line_chart_task,
    "pie_chart": generate_pie_chart_task,
    "grouped_bar": generate_grouped_bar_task,
    "table": generate_table_task,
}

_VISUAL_BUILDERS: dict[str, _VisualBuilder] = {
    "bar_chart": generate_bar_chart_visual,
    "line_chart": generate_line_chart_visual,
    "pie_chart": generate_pie_chart_visual,
    "grouped_bar": generate_grouped_bar_visual,
    "table": generate_table_visual,
}


@dataclass(frozen=True)
class TaskAssignment:
    task_id: str
    family: str
    skill: str
    seed: int
    image_rel_path: str
    target_slot: int


def _slot_cardinality(family: str, skill: str, n_items: int) -> int:
    if skill in BINARY_SKILLS:
        return 2
    if family == "grouped_bar" and skill == "read_legend":
        return 2
    if family == "pie_chart":
        return min(n_items, 8)
    if family == "grouped_bar":
        return min(n_items, 8)
    if family == "table":
        return min(n_items, 10)
    return n_items


def generate_single_task(
    *,
    task_id: str,
    family: str,
    skill: str,
    seed: int,
    image_path: Path,
    image_rel_path: str | None = None,
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> Task:
    builder = _TASK_BUILDERS.get(family)
    if builder is None:
        raise ValueError(f"Unknown task family: {family!r}")
    return builder(
        task_id=task_id,
        seed=seed,
        image_path=image_path,
        image_rel_path=image_rel_path,
        skill=skill,
        knobs=knobs,
        target_slot=target_slot,
    )


def generate_single_visual(
    *,
    task_id: str,
    family: str,
    skill: str,
    seed: int,
    image_path: Path,
    image_rel_path: str | None = None,
    knobs: DifficultyKnobs | None = None,
    target_slot: int | None = None,
) -> GeneratedVisual:
    builder = _VISUAL_BUILDERS.get(family)
    if builder is None:
        raise ValueError(f"Unknown task family: {family!r}")
    return builder(
        task_id=task_id,
        seed=seed,
        image_path=image_path,
        image_rel_path=image_rel_path,
        skill=skill,
        knobs=knobs,
        target_slot=target_slot,
    )


def resolve_family_skill_pairs(
    families: list[str] | None = None,
    skills: list[str] | None = None,
) -> list[tuple[str, str]]:
    if families is not None and not families:
        raise ValueError("families filter cannot be empty")
    if skills is not None and not skills:
        raise ValueError("skills filter cannot be empty")
    selected_families = list(families) if families is not None else list(ALL_FAMILIES)
    for fam in selected_families:
        if fam not in FAMILY_SKILLS:
            allowed = ", ".join(ALL_FAMILIES)
            raise ValueError(f"Unknown task family {fam!r}; expected one of: {allowed}")

    selected_skills = set(skills) if skills else None
    pairs: list[tuple[str, str]] = []
    if selected_skills is None:
        max_len = max(len(FAMILY_SKILLS[fam]) for fam in selected_families)
        for s_idx in range(max_len):
            for fam in selected_families:
                fam_skills = FAMILY_SKILLS[fam]
                if s_idx < len(fam_skills):
                    pairs.append((fam, fam_skills[s_idx]))
        return pairs

    for fam in selected_families:
        for sk in FAMILY_SKILLS[fam]:
            if sk in selected_skills:
                pairs.append((fam, sk))

    if not pairs:
        raise ValueError(
            f"No compatible (family, skill) pairs for families={selected_families}, skills={skills}"
        )
    return pairs


def plan_task_assignments(
    *,
    n: int,
    base_seed: int,
    families: list[str] | None = None,
    skills: list[str] | None = None,
    knobs: DifficultyKnobs | None = None,
    preset: DifficultyPreset | None = None,
) -> tuple[DifficultyKnobs, list[TaskAssignment]]:
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    cfg = knobs or (knobs_for_preset(preset) if preset is not None else DifficultyKnobs())
    pairs = resolve_family_skill_pairs(families, skills)

    rng = np.random.default_rng(base_seed ^ 0x55AA55AA)
    assignments: list[tuple[str, str]] = [pairs[idx % len(pairs)] for idx in range(n)]

    by_pair_indices: dict[tuple[str, str], list[int]] = {}
    for idx, pair in enumerate(assignments):
        by_pair_indices.setdefault(pair, []).append(idx)

    target_slots: dict[int, int] = {}
    for pair, indices in by_pair_indices.items():
        fam, sk = pair
        cardinality = _slot_cardinality(fam, sk, cfg.n_items)
        quotas = [i % cardinality for i in range(len(indices))]
        shuffled = rng.permutation(quotas).tolist()
        for task_idx, slot in zip(indices, shuffled, strict=True):
            target_slots[task_idx] = int(slot)

    planned: list[TaskAssignment] = []
    for idx, (fam, sk) in enumerate(assignments):
        prefix = "bar" if fam == "bar_chart" else fam
        task_id = f"{prefix}_{idx + 1:04d}"
        rel_path = f"images/{task_id}.png"
        planned.append(
            TaskAssignment(
                task_id=task_id,
                family=fam,
                skill=sk,
                seed=base_seed + idx,
                image_rel_path=rel_path,
                target_slot=target_slots[idx],
            )
        )
    return cfg, planned


def generate_task_batch(
    *,
    n: int,
    run_dir: Path,
    base_seed: int,
    families: list[str] | None = None,
    skills: list[str] | None = None,
    knobs: DifficultyKnobs | None = None,
    preset: DifficultyPreset | None = None,
) -> list[Task]:
    cfg, planned = plan_task_assignments(
        n=n,
        base_seed=base_seed,
        families=families,
        skills=skills,
        knobs=knobs,
        preset=preset,
    )
    return [
        generate_single_task(
            task_id=item.task_id,
            family=item.family,
            skill=item.skill,
            seed=item.seed,
            image_path=run_dir / item.image_rel_path,
            image_rel_path=item.image_rel_path,
            knobs=cfg,
            target_slot=item.target_slot,
        )
        for item in planned
    ]
