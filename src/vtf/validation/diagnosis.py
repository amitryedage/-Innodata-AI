import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from vtf.config import RunConfig
from vtf.generators.difficulty import DifficultyKnobs, DifficultyPreset, knobs_for_preset
from vtf.generators.registry import FAMILY_SKILLS, generate_single_task, resolve_family_skill_pairs
from vtf.providers.registry import AllowedHostsMap
from vtf.runner import evaluate_tasks
from vtf.schemas import Task, Verdict, write_jsonl
from vtf.secrets.redact import redact_structure
from vtf.secrets.resolver import SecretResolver
from vtf.stats import (
    MIN_CELL_SAMPLE_SIZE,
    AdaptiveRoundRecord,
    CellAllocationEntry,
    CellStat,
    DiagnosisReport,
    DifficultyCurve,
    KnobBinStat,
    ModelDiagnosis,
    build_cell_stat,
    classify_task_error,
    compare_all_models_mcnemar,
    compute_cell_stats,
    sample_status_for,
    wilson_confidence_interval,
)
from vtf.verifier import verify_task

DifficultyTier = Literal["easy", "medium", "hard"]
TIERS: tuple[DifficultyTier, ...] = ("easy", "medium", "hard")
TRACKED_KNOBS: tuple[str, ...] = (
    "min_gap_pct",
    "n_items",
    "clutter",
    "noise",
    "blur",
    "rotation",
    "contrast",
    "distractors",
)


def _families_for_skill(skill: str, allowed_families: list[str] | None) -> list[str]:
    fams = [
        fam
        for fam, skills in FAMILY_SKILLS.items()
        if skill in skills and (allowed_families is None or fam in allowed_families)
    ]
    return fams


def _escalated_knobs(base: DifficultyKnobs, *, saturation_level: int = 1) -> DifficultyKnobs:
    step = max(1, saturation_level)
    return DifficultyKnobs(
        n_items=min(12, base.n_items + step),
        min_gap_pct=max(1.5, round(base.min_gap_pct * (0.7**step), 3)),
        clutter=min(1.0, round(base.clutter + 0.1 * step, 3)),
        label_font_size=max(7, base.label_font_size - 1),
        noise=min(0.25, round(base.noise + 0.03 * step, 3)),
        blur=min(2.0, round(base.blur + 0.2 * step, 3)),
        rotation=min(45, base.rotation + 5 * step),
        contrast=max(0.35, round(base.contrast - 0.1 * step, 3)),
        distractors=min(3, base.distractors + 1),
    )


class AdaptiveTaskPlanner:
    def __init__(
        self,
        *,
        skills: list[str],
        families: list[str] | None = None,
        min_floor_fraction: float = 0.2,
        exploration_c: float = 0.35,
        saturation_threshold: float = 0.9,
        min_saturation_obs: int = 2,
    ) -> None:
        if not skills:
            raise ValueError("AdaptiveTaskPlanner requires at least one skill")
        self.skills = sorted(set(skills))
        self.families = families
        self.min_floor_fraction = max(0.05, min(0.5, min_floor_fraction))
        self.exploration_c = max(0.0, exploration_c)
        self.saturation_threshold = saturation_threshold
        self.min_saturation_obs = max(1, min_saturation_obs)

        self.cells: list[tuple[str, DifficultyTier]] = [
            (skill, tier) for skill in self.skills for tier in TIERS
        ]
        self._pulls: dict[tuple[str, DifficultyTier], int] = dict.fromkeys(self.cells, 0)
        self._failures: dict[tuple[str, DifficultyTier], float] = dict.fromkeys(self.cells, 0.0)
        self._skill_model_stats: dict[str, dict[str, tuple[int, int]]] = {
            s: {} for s in self.skills
        }
        self._saturated_skills: dict[str, int] = {}
        self._round_cursor = 0

    @property
    def saturated_skills(self) -> list[str]:
        return sorted(self._saturated_skills.keys())

    def _cell_failure_rate(self, cell: tuple[str, DifficultyTier]) -> float:
        pulls = self._pulls[cell]
        if pulls <= 0:
            return 0.5
        return self._failures[cell] / pulls

    def _bandit_score(self, cell: tuple[str, DifficultyTier], total_pulls: int) -> float:
        skill, tier = cell
        pulls = self._pulls[cell]
        fail_rate = self._cell_failure_rate(cell)
        explore = self.exploration_c * math.sqrt(
            math.log(max(2, total_pulls + 1)) / max(1, pulls)
        )
        score = fail_rate + explore
        if skill in self._saturated_skills:
            if tier == "hard":
                score *= 2.0
            elif tier == "medium":
                score *= 1.15
            else:
                score *= 0.4
        return round(max(0.01, score), 6)

    def plan_round(
        self,
        *,
        round_index: int,
        n_tasks: int,
        base_seed: int,
        run_dir: Path,
    ) -> tuple[list[Task], list[CellAllocationEntry], bool]:
        if n_tasks < 1:
            raise ValueError("n_tasks must be >= 1")
        round_id = f"diag_r{round_index}"
        total_pulls = sum(self._pulls.values())
        scores = {cell: self._bandit_score(cell, total_pulls) for cell in self.cells}

        counts: dict[tuple[str, DifficultyTier], int] = dict.fromkeys(self.cells, 0)
        floor_cells: set[tuple[str, DifficultyTier]] = set()
        remaining = n_tasks

        if total_pulls == 0:
            idx = 0
            while remaining > 0:
                cell = self.cells[idx % len(self.cells)]
                counts[cell] += 1
                if cell[1] == "easy":
                    floor_cells.add(cell)
                remaining -= 1
                idx += 1
        else:
            easy_cells = [c for c in self.cells if c[1] == "easy"]
            raw_floor = int(round(n_tasks * self.min_floor_fraction))
            floor_budget = max(1 if n_tasks >= 3 else 0, raw_floor)
            floor_budget = min(floor_budget, n_tasks)

            guaranteed_easy = min(len(easy_cells), max(1, floor_budget // 2)) if n_tasks >= 3 else 0
            for e_idx in range(guaranteed_easy):
                if remaining <= 0:
                    break
                cell = easy_cells[(self._round_cursor + e_idx) % len(easy_cells)]
                counts[cell] += 1
                floor_cells.add(cell)
                remaining -= 1

            other_floor = floor_budget - guaranteed_easy
            ranked_other = sorted(
                self.cells,
                key=lambda c: (scores[c], -self._pulls[c]),
            )
            for idx in range(max(0, other_floor)):
                if remaining <= 0:
                    break
                cell = ranked_other[idx % len(ranked_other)]
                counts[cell] += 1
                floor_cells.add(cell)
                remaining -= 1

            score_sum = sum(scores.values())
            while remaining > 0:
                if score_sum <= 0.0:
                    chosen = self.cells[remaining % len(self.cells)]
                else:
                    deficits = [
                        (scores[c] / score_sum) * n_tasks - counts[c]
                        for c in self.cells
                    ]
                    best_idx = max(range(len(self.cells)), key=lambda i: deficits[i])
                    chosen = self.cells[best_idx]
                counts[chosen] += 1
                remaining -= 1
            self._round_cursor += 1

        tasks: list[Task] = []
        allocations: list[CellAllocationEntry] = []
        any_escalated = False
        seq = 0
        for cell in self.cells:
            skill, tier = cell
            alloc_n = counts[cell]
            sat_level = self._saturated_skills.get(skill, 0)
            escalated = sat_level > 0 and tier == "hard"
            if escalated:
                any_escalated = True
            allocations.append(
                CellAllocationEntry(
                    skill=skill,
                    difficulty_tier=tier,
                    allocated_count=alloc_n,
                    allocation_share=round(alloc_n / n_tasks, 4),
                    observed_failure_rate=round(self._cell_failure_rate(cell), 4),
                    bandit_score=scores[cell],
                    min_floor_applied=(cell in floor_cells and alloc_n > 0),
                    saturated_escalated=escalated,
                )
            )
            if alloc_n <= 0:
                continue
            compat_fams = _families_for_skill(skill, self.families)
            base_knobs = knobs_for_preset(tier)
            active_knobs = (
                _escalated_knobs(base_knobs, saturation_level=sat_level)
                if sat_level > 0 and tier == "hard"
                else base_knobs
            )
            for item_i in range(alloc_n):
                fam = compat_fams[(seq + item_i) % len(compat_fams)]
                task_id = f"{round_id}_{seq:04d}"
                task_seed = base_seed + round_index * 10000 + seq
                rel_path = f"images/{task_id}.png"
                task = generate_single_task(
                    task_id=task_id,
                    family=fam,
                    skill=skill,
                    seed=task_seed,
                    image_path=run_dir / rel_path,
                    image_rel_path=rel_path,
                    knobs=active_knobs,
                    target_slot=seq + item_i,
                )
                task_diff = dict(task.difficulty)
                task_diff["adaptive_tier"] = tier
                task_diff["round_id"] = round_id
                task_diff["escalated"] = sat_level > 0 and tier == "hard"
                tasks.append(task.model_copy(update={"difficulty": task_diff}))
                seq += 1

        return tasks, allocations, any_escalated

    def update_from_round(
        self,
        *,
        tasks: list[Task],
        verdicts_by_model: dict[str, list[Verdict]],
    ) -> list[str]:
        task_by_id = {t.task_id: t for t in tasks}
        per_task_fails: dict[str, list[float]] = {t.task_id: [] for t in tasks}

        for model_spec, verdicts in verdicts_by_model.items():
            for v in verdicts:
                task = task_by_id.get(v.task_id)
                if task is None:
                    continue
                fail_val = 0.0 if v.correct else 1.0
                per_task_fails[task.task_id].append(fail_val)
                ok_prev, tot_prev = self._skill_model_stats[task.skill].get(model_spec, (0, 0))
                self._skill_model_stats[task.skill][model_spec] = (
                    ok_prev + (1 if v.correct else 0),
                    tot_prev + 1,
                )

        for task in tasks:
            tier_raw = str(task.difficulty.get("adaptive_tier", "medium"))
            tier: DifficultyTier = (
                "easy"
                if tier_raw == "easy"
                else "hard"
                if tier_raw == "hard"
                else "medium"
            )
            cell = (task.skill, tier)
            fails = per_task_fails.get(task.task_id, [])
            if fails and cell in self._pulls:
                self._pulls[cell] += 1
                self._failures[cell] += sum(fails) / len(fails)

        newly_saturated: list[str] = []
        for skill, by_model in self._skill_model_stats.items():
            if not by_model:
                continue
            model_accs = [
                ok / tot
                for ok, tot in by_model.values()
                if tot >= self.min_saturation_obs
            ]
            if len(model_accs) == len(by_model) and all(
                acc >= self.saturation_threshold for acc in model_accs
            ):
                if skill not in self._saturated_skills:
                    self._saturated_skills[skill] = 1
                    newly_saturated.append(skill)
                else:
                    self._saturated_skills[skill] += 1
        return sorted(newly_saturated)


def _compute_knob_curves_for_model(
    model_spec: str,
    tasks: list[Task],
    verdicts: list[Verdict],
    *,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> list[DifficultyCurve]:
    verdict_by_tid = {v.task_id: v for v in verdicts}
    curves: list[DifficultyCurve] = []
    for knob_name in TRACKED_KNOBS:
        points: list[tuple[float, bool]] = []
        for task in tasks:
            v = verdict_by_tid.get(task.task_id)
            raw_val = task.difficulty.get(knob_name)
            if v is not None and isinstance(raw_val, int | float) and not isinstance(raw_val, bool):
                points.append((float(raw_val), v.correct))
        if not points:
            continue
        distinct = sorted({pt[0] for pt in points})
        bins: list[KnobBinStat] = []
        if len(distinct) <= 4:
            for val in distinct:
                sub = [ok for kv, ok in points if kv == val]
                ok_c = sum(1 for ok in sub if ok)
                tot = len(sub)
                ci_lo, ci_hi = wilson_confidence_interval(ok_c, tot)
                bins.append(
                    KnobBinStat(
                        knob_name=knob_name,
                        bin_label=f"{val:g}",
                        low=val,
                        high=val,
                        correct=ok_c,
                        total=tot,
                        accuracy=round(ok_c / tot, 4) if tot else 0.0,
                        ci_low=ci_lo,
                        ci_high=ci_hi,
                        sample_status=sample_status_for(tot, min_sample_size),
                    )
                )
        else:
            n_bins = 3
            lo_min, hi_max = distinct[0], distinct[-1]
            width = (hi_max - lo_min) / n_bins
            for b_idx in range(n_bins):
                b_lo = lo_min + b_idx * width
                b_hi = hi_max if b_idx == n_bins - 1 else (lo_min + (b_idx + 1) * width)
                sub = [
                    ok
                    for kv, ok in points
                    if (b_lo <= kv <= b_hi if b_idx == n_bins - 1 else b_lo <= kv < b_hi)
                ]
                if not sub:
                    continue
                ok_c = sum(1 for ok in sub if ok)
                tot = len(sub)
                ci_lo, ci_hi = wilson_confidence_interval(ok_c, tot)
                bins.append(
                    KnobBinStat(
                        knob_name=knob_name,
                        bin_label=f"[{b_lo:.2g}, {b_hi:.2g}]",
                        low=round(b_lo, 4),
                        high=round(b_hi, 4),
                        correct=ok_c,
                        total=tot,
                        accuracy=round(ok_c / tot, 4),
                        ci_low=ci_lo,
                        ci_high=ci_hi,
                        sample_status=sample_status_for(tot, min_sample_size),
                    )
                )
        if bins:
            curves.append(DifficultyCurve(model_spec=model_spec, knob_name=knob_name, bins=bins))
    return curves


def diagnose_models(
    tasks: list[Task],
    verdicts_by_model: dict[str, list[Verdict]],
    *,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> list[ModelDiagnosis]:
    task_by_id = {t.task_id: t for t in tasks}
    diagnoses: list[ModelDiagnosis] = []
    for spec in sorted(verdicts_by_model.keys()):
        verdicts = verdicts_by_model[spec]
        total = len(verdicts)
        correct = sum(1 for v in verdicts if v.correct)
        overall_acc = round(correct / total, 4) if total else 0.0

        taxonomy: dict[str, int] = {}
        skill_counts: dict[str, tuple[int, int]] = {}
        for v in verdicts:
            task = task_by_id.get(v.task_id)
            if task is None:
                continue
            err_cat = classify_task_error(task, v)
            if err_cat is not None:
                taxonomy[err_cat] = taxonomy.get(err_cat, 0) + 1
            s_ok, s_tot = skill_counts.get(task.skill, (0, 0))
            skill_counts[task.skill] = (s_ok + (1 if v.correct else 0), s_tot + 1)

        skill_stats: list[CellStat] = [
            build_cell_stat(
                f"model_skill:{spec}:{skill}",
                "model_skill",
                skill,
                correct=ok,
                total=tot,
                min_sample_size=min_sample_size,
            )
            for skill, (ok, tot) in sorted(skill_counts.items())
        ]
        ordered_skills = sorted(skill_stats, key=lambda c: (-c.accuracy, -c.total, c.label))
        strongest = [c.label for c in ordered_skills[:2]]
        weakest = [c.label for c in reversed(ordered_skills[-2:])] if ordered_skills else []

        curves = _compute_knob_curves_for_model(
            spec,
            tasks,
            verdicts,
            min_sample_size=min_sample_size,
        )

        findings: list[str] = []
        for curve in curves:
            if len(curve.bins) >= 2:
                low_bin = min(curve.bins, key=lambda b: b.accuracy)
                high_bin = max(curve.bins, key=lambda b: b.accuracy)
                if low_bin.accuracy < 0.7 or (high_bin.accuracy - low_bin.accuracy) >= 0.15:
                    findings.append(
                        f"accuracy falls to {low_bin.accuracy:.1%} "
                        f"(vs {high_bin.accuracy:.1%} best) "
                        f"when {curve.knob_name} is in {low_bin.bin_label} (n={low_bin.total})"
                    )
        if weakest and skill_stats:
            weak_cell = next(c for c in skill_stats if c.label == weakest[0])
            top_err = (
                max(taxonomy.items(), key=lambda kv: kv[1]) if taxonomy else None
            )
            err_suffix = (
                f"; dominant error taxonomy: {top_err[0]} ({top_err[1]})"
                if top_err is not None
                else ""
            )
            findings.append(
                f"weakest skill is {weak_cell.label!r} at {weak_cell.accuracy:.1%} "
                f"(95% CI [{weak_cell.ci_low:.1%}, {weak_cell.ci_high:.1%}], n={weak_cell.total}, "
                f"{weak_cell.sample_status}){err_suffix}"
            )
        if not findings:
            findings.append(
                f"overall accuracy {overall_acc:.1%} across n={total} tasks "
                "with no severe regressions"
            )

        diagnoses.append(
            ModelDiagnosis(
                model_spec=spec,
                overall_accuracy=overall_acc,
                total_tasks=total,
                error_taxonomy=taxonomy,
                skill_stats=skill_stats,
                strongest_skills=strongest,
                weakest_skills=weakest,
                difficulty_curves=curves,
                actionable_findings=findings,
            )
        )
    return diagnoses


def run_diagnostic_evaluation(
    *,
    run_dir: Path,
    model_specs: list[str],
    core_n: int = 12,
    n_adaptive_rounds: int = 3,
    tasks_per_round: int = 8,
    seed: int = 42,
    families: list[str] | None = None,
    skills: list[str] | None = None,
    core_preset: DifficultyPreset = "medium",
    config: RunConfig | None = None,
    secrets: SecretResolver | None = None,
    allowed_hosts: AllowedHostsMap | None = None,
    use_cache: bool = False,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> DiagnosisReport:
    if not model_specs:
        raise ValueError("model_specs cannot be empty")
    if core_n < 1 or n_adaptive_rounds < 1 or tasks_per_round < 1:
        raise ValueError("core_n, n_adaptive_rounds, and tasks_per_round must be >= 1")

    cfg = config or RunConfig(runs_dir=run_dir.parent)
    resolver = secrets or SecretResolver(vault_path=cfg.vault_path, env_mode=cfg.env)
    run_id = run_dir.name
    run_dir.mkdir(parents=True, exist_ok=True)

    pairs = resolve_family_skill_pairs(families, skills)
    selected_skills = sorted({sk for _, sk in pairs})
    core_knobs = knobs_for_preset(core_preset)
    core_dir = run_dir / "fixed_core"
    core_dir.mkdir(parents=True, exist_ok=True)

    core_tasks: list[Task] = []
    for idx in range(core_n):
        fam, sk = pairs[idx % len(pairs)]
        tid = f"core_{idx:04d}"
        rel_img = f"images/{tid}.png"
        task = generate_single_task(
            task_id=tid,
            family=fam,
            skill=sk,
            seed=seed + idx,
            image_path=core_dir / rel_img,
            image_rel_path=rel_img,
            knobs=core_knobs,
            target_slot=idx,
        )
        t_diff = dict(task.difficulty)
        t_diff["phase"] = "fixed_core"
        core_tasks.append(task.model_copy(update={"difficulty": t_diff}))

    core_responses = evaluate_tasks(
        tasks=core_tasks,
        model_specs=model_specs,
        run_dir=core_dir,
        seed=seed,
        config=cfg,
        secrets=resolver,
        allowed_hosts=allowed_hosts,
        use_cache=use_cache,
    )
    core_verdicts = {
        spec: [verify_task(t, r) for t, r in zip(core_tasks, resps, strict=True)]
        for spec, resps in core_responses.items()
    }
    fixed_core_cells = compute_cell_stats(
        core_tasks,
        core_verdicts,
        min_sample_size=min_sample_size,
    )
    fixed_core_mcnemar = compare_all_models_mcnemar(
        core_tasks,
        core_verdicts,
        min_sample_size=min_sample_size,
    )

    planner = AdaptiveTaskPlanner(skills=selected_skills, families=families)

    adaptive_tasks_all: list[Task] = []
    adaptive_verdicts_all: dict[str, list[Verdict]] = {spec: [] for spec in model_specs}
    round_records: list[AdaptiveRoundRecord] = []

    for r_idx in range(1, n_adaptive_rounds + 1):
        round_id = f"diag_r{r_idx}"
        round_dir = run_dir / "adaptive_rounds" / round_id
        round_dir.mkdir(parents=True, exist_ok=True)
        r_tasks, allocs, escalated = planner.plan_round(
            round_index=r_idx,
            n_tasks=tasks_per_round,
            base_seed=seed,
            run_dir=round_dir,
        )
        r_responses = evaluate_tasks(
            tasks=r_tasks,
            model_specs=model_specs,
            run_dir=round_dir,
            seed=seed + r_idx,
            config=cfg,
            secrets=resolver,
            allowed_hosts=allowed_hosts,
            use_cache=use_cache,
        )
        r_verdicts = {
            spec: [verify_task(t, r) for t, r in zip(r_tasks, resps, strict=True)]
            for spec, resps in r_responses.items()
        }
        planner.update_from_round(tasks=r_tasks, verdicts_by_model=r_verdicts)

        per_model_acc = {
            spec: round(sum(1 for v in vs if v.correct) / len(vs), 4) if vs else 0.0
            for spec, vs in r_verdicts.items()
        }
        mean_acc = (
            round(sum(per_model_acc.values()) / len(per_model_acc), 4)
            if per_model_acc
            else 0.0
        )
        round_records.append(
            AdaptiveRoundRecord(
                round_id=round_id,
                round_index=r_idx,
                n_tasks=len(r_tasks),
                allocations=allocs,
                saturated_skills=planner.saturated_skills,
                per_model_accuracy=per_model_acc,
                mean_accuracy=mean_acc,
                difficulty_escalated=escalated,
            )
        )
        adaptive_tasks_all.extend(r_tasks)
        for spec in model_specs:
            adaptive_verdicts_all[spec].extend(r_verdicts[spec])

    adaptive_cells = compute_cell_stats(
        adaptive_tasks_all,
        adaptive_verdicts_all,
        min_sample_size=min_sample_size,
    )
    combined_tasks = core_tasks + adaptive_tasks_all
    combined_verdicts = {
        spec: core_verdicts[spec] + adaptive_verdicts_all[spec]
        for spec in model_specs
    }
    combined_mcnemar = compare_all_models_mcnemar(
        combined_tasks,
        combined_verdicts,
        min_sample_size=min_sample_size,
    )
    model_diagnoses = diagnose_models(
        combined_tasks,
        combined_verdicts,
        min_sample_size=min_sample_size,
    )

    coverage_floor_preserved = all(
        any(a.difficulty_tier == "easy" and a.allocated_count > 0 for a in rec.allocations)
        for rec in round_records
        if rec.n_tasks >= 3
    )
    allocation_shifted = False
    if len(round_records) >= 2:
        vec0 = [a.allocated_count for a in round_records[0].allocations]
        allocation_shifted = any(
            [a.allocated_count for a in rec.allocations] != vec0
            for rec in round_records[1:]
        )

    report = DiagnosisReport(
        run_id=run_id,
        fixed_core_tasks=len(core_tasks),
        adaptive_total_tasks=len(adaptive_tasks_all),
        fixed_core_cell_stats=fixed_core_cells,
        fixed_core_mcnemar=fixed_core_mcnemar,
        adaptive_rounds=round_records,
        adaptive_cell_stats=adaptive_cells,
        combined_mcnemar=combined_mcnemar,
        model_diagnoses=model_diagnoses,
        saturated_skills=planner.saturated_skills,
        coverage_floor_preserved=coverage_floor_preserved,
        allocation_shifted=allocation_shifted,
    )
    diag_path = run_dir / "diagnosis.json"
    diag_path.write_text(
        json.dumps(redact_structure(report.model_dump(mode="json")), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    from vtf.reporting import RunMeta, save_run_meta

    reportable_tasks = [
        t.model_copy(
            update={
                "image_path": (
                    f"fixed_core/{t.image_path}"
                    if t.difficulty.get("phase") == "fixed_core"
                    else f"adaptive_rounds/{t.difficulty.get('round_id', 'diag_r1')}/{t.image_path}"
                )
            }
        )
        for t in combined_tasks
    ]
    write_jsonl(run_dir / "tasks.jsonl", list(reportable_tasks))
    flat_verdicts = [v for spec in model_specs for v in combined_verdicts[spec]]
    write_jsonl(run_dir / "verdicts.jsonl", list(flat_verdicts))
    save_run_meta(
        run_dir,
        RunMeta(
            run_id=run_id,
            run_kind="diagnosis",
            created_at=datetime.now(UTC).isoformat(),
            seed=seed,
            n_tasks=len(reportable_tasks),
            models=list(model_specs),
            families=families,
            skills=skills,
            difficulty_preset=core_preset,
            knobs=core_knobs.model_dump(mode="json"),
            artifacts=["diagnosis.json", "tasks.jsonl", "verdicts.jsonl", "run_meta.json"],
        ),
    )
    return report
