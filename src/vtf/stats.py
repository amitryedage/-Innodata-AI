import math
from itertools import combinations
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from vtf.schemas import Task, Verdict
from vtf.verifier import normalize_label

MIN_CELL_SAMPLE_SIZE = 20
SampleStatus = Literal["sufficient", "insufficient sample"]
BaselineName = Literal["perfect", "random", "constant", "text_only"]
ErrorTaxonomyCategory = Literal[
    "wrong_item",
    "off_by_one",
    "near_miss",
    "misread_value",
    "refused",
    "format_error",
    "error",
]
ERROR_TAXONOMY_CATEGORIES: tuple[ErrorTaxonomyCategory, ...] = (
    "wrong_item",
    "off_by_one",
    "near_miss",
    "misread_value",
    "refused",
    "format_error",
    "error",
)


class CellStat(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    cell_id: str
    group: str
    label: str
    correct: int = Field(ge=0)
    total: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    ci_low: float = Field(ge=0.0, le=1.0)
    ci_high: float = Field(ge=0.0, le=1.0)
    min_sample_size: int = Field(ge=1, default=MIN_CELL_SAMPLE_SIZE)
    sample_status: SampleStatus


class McNemarResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model_a: str
    model_b: str
    scope: str = "overall"
    n_paired: int = Field(ge=0)
    both_correct: int = Field(ge=0)
    a_only_correct: int = Field(ge=0)
    b_only_correct: int = Field(ge=0)
    both_wrong: int = Field(ge=0)
    statistic: float = Field(ge=0.0)
    p_value: float = Field(ge=0.0, le=1.0)
    significant_at_05: bool
    favored_model: str | None = None
    sample_status: SampleStatus
    test_method: Literal["exact_binomial", "continuity_chi2"] = "exact_binomial"


class BaselineResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    baseline: BaselineName
    mode: Literal["code", "heuristic", "llm"]
    total: int = Field(ge=0)
    correct: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    ci_low: float = Field(ge=0.0, le=1.0)
    ci_high: float = Field(ge=0.0, le=1.0)
    expected_chance: float = Field(ge=0.0, le=1.0)
    p_value_vs_chance: float = Field(ge=0.0, le=1.0)
    sample_status: SampleStatus
    passed: bool
    failure_reason: str | None = None
    component_to_investigate: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class SanityCheckReport(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    valid: bool
    blocked_report: bool
    n_tasks: int = Field(ge=0)
    baselines: list[BaselineResult]
    cell_stats: list[CellStat] = Field(default_factory=list)
    mcnemar_comparisons: list[McNemarResult] = Field(default_factory=list)
    failing_components: list[str] = Field(default_factory=list)
    failure_messages: list[str] = Field(default_factory=list)
    spot_check_pack_path: str | None = None


class SanityValidationError(RuntimeError):
    def __init__(self, report: SanityCheckReport) -> None:
        self.report = report
        components = ", ".join(report.failing_components) or "unknown_component"
        details = "; ".join(report.failure_messages) or "sanity checks failed"
        super().__init__(f"Report blocked by sanity check failure ({components}): {details}")


class KnobBinStat(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    knob_name: str
    bin_label: str
    low: float
    high: float
    correct: int = Field(ge=0)
    total: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    ci_low: float = Field(ge=0.0, le=1.0)
    ci_high: float = Field(ge=0.0, le=1.0)
    sample_status: SampleStatus


class DifficultyCurve(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model_spec: str
    knob_name: str
    bins: list[KnobBinStat]


class ModelDiagnosis(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model_spec: str
    overall_accuracy: float = Field(ge=0.0, le=1.0)
    total_tasks: int = Field(ge=0)
    error_taxonomy: dict[str, int] = Field(default_factory=dict)
    skill_stats: list[CellStat] = Field(default_factory=list)
    strongest_skills: list[str] = Field(default_factory=list)
    weakest_skills: list[str] = Field(default_factory=list)
    difficulty_curves: list[DifficultyCurve] = Field(default_factory=list)
    actionable_findings: list[str] = Field(default_factory=list)


class CellAllocationEntry(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    skill: str
    difficulty_tier: Literal["easy", "medium", "hard"]
    allocated_count: int = Field(ge=0)
    allocation_share: float = Field(ge=0.0, le=1.0)
    observed_failure_rate: float = Field(ge=0.0, le=1.0)
    bandit_score: float = Field(ge=0.0)
    min_floor_applied: bool = False
    saturated_escalated: bool = False


class AdaptiveRoundRecord(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    round_id: str
    round_index: int = Field(ge=1)
    n_tasks: int = Field(ge=1)
    allocations: list[CellAllocationEntry]
    saturated_skills: list[str] = Field(default_factory=list)
    per_model_accuracy: dict[str, float] = Field(default_factory=dict)
    mean_accuracy: float = Field(ge=0.0, le=1.0)
    difficulty_escalated: bool = False


class DiagnosisReport(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    fixed_core_tasks: int = Field(ge=0)
    adaptive_total_tasks: int = Field(ge=0)
    fixed_core_cell_stats: list[CellStat] = Field(default_factory=list)
    fixed_core_mcnemar: list[McNemarResult] = Field(default_factory=list)
    adaptive_rounds: list[AdaptiveRoundRecord] = Field(default_factory=list)
    adaptive_cell_stats: list[CellStat] = Field(default_factory=list)
    combined_mcnemar: list[McNemarResult] = Field(default_factory=list)
    model_diagnoses: list[ModelDiagnosis] = Field(default_factory=list)
    saturated_skills: list[str] = Field(default_factory=list)
    coverage_floor_preserved: bool = True
    allocation_shifted: bool = False


def wilson_confidence_interval(
    correct: int,
    total: int,
    *,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    p_hat = correct / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4))


def sample_status_for(total: int, min_sample_size: int = MIN_CELL_SAMPLE_SIZE) -> SampleStatus:
    return "sufficient" if total >= min_sample_size else "insufficient sample"


def build_cell_stat(
    cell_id: str,
    group: str,
    label: str,
    *,
    correct: int,
    total: int,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> CellStat:
    acc = round(correct / total, 4) if total > 0 else 0.0
    ci_lo, ci_hi = wilson_confidence_interval(correct, total)
    return CellStat(
        cell_id=cell_id,
        group=group,
        label=label,
        correct=correct,
        total=total,
        accuracy=acc,
        ci_low=ci_lo,
        ci_high=ci_hi,
        min_sample_size=min_sample_size,
        sample_status=sample_status_for(total, min_sample_size),
    )


def _binomial_pmf(i: int, n: int, p: float) -> float:
    if i < 0 or i > n:
        return 0.0
    if p <= 0.0:
        return 1.0 if i == 0 else 0.0
    if p >= 1.0:
        return 1.0 if i == n else 0.0
    log_coeff = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
    log_prob = log_coeff + i * math.log(p) + (n - i) * math.log(1.0 - p)
    return math.exp(log_prob)


def exact_binomial_upper_tail_p(k: int, n: int, p: float) -> float:
    if n <= 0 or k <= 0:
        return 1.0
    if k > n:
        return 0.0
    if p <= 0.0:
        return 0.0
    if p >= 1.0:
        return 1.0
    return min(1.0, max(0.0, sum(_binomial_pmf(i, n, p) for i in range(k, n + 1))))


def exact_binomial_lower_tail_p(k: int, n: int, p: float) -> float:
    if n <= 0 or k >= n:
        return 1.0
    if k < 0:
        return 0.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    return min(1.0, max(0.0, sum(_binomial_pmf(i, n, p) for i in range(0, k + 1))))


def mcnemar_test(
    verdicts_a: list[Verdict],
    verdicts_b: list[Verdict],
    *,
    model_a: str | None = None,
    model_b: str | None = None,
    scope: str = "overall",
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> McNemarResult:
    name_a = model_a or (
        f"{verdicts_a[0].provider}:{verdicts_a[0].model_id}" if verdicts_a else "model_a"
    )
    name_b = model_b or (
        f"{verdicts_b[0].provider}:{verdicts_b[0].model_id}" if verdicts_b else "model_b"
    )
    map_a = {v.task_id: v.correct for v in verdicts_a}
    map_b = {v.task_id: v.correct for v in verdicts_b}
    shared_ids = sorted(set(map_a) & set(map_b))

    both_correct = 0
    a_only = 0
    b_only = 0
    both_wrong = 0
    for tid in shared_ids:
        ca = map_a[tid]
        cb = map_b[tid]
        if ca and cb:
            both_correct += 1
        elif ca and not cb:
            a_only += 1
        elif not ca and cb:
            b_only += 1
        else:
            both_wrong += 1

    discordant = a_only + b_only
    if discordant == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        diff = abs(a_only - b_only)
        statistic = round(((max(0, diff - 1)) ** 2) / discordant, 6)
        small = min(a_only, b_only)
        tail = sum(_binomial_pmf(i, discordant, 0.5) for i in range(0, small + 1))
        p_value = round(min(1.0, max(0.0, 2.0 * tail)), 6)

    favored: str | None = None
    if p_value < 0.05 and a_only != b_only:
        favored = name_a if a_only > b_only else name_b

    return McNemarResult(
        model_a=name_a,
        model_b=name_b,
        scope=scope,
        n_paired=len(shared_ids),
        both_correct=both_correct,
        a_only_correct=a_only,
        b_only_correct=b_only,
        both_wrong=both_wrong,
        statistic=statistic,
        p_value=p_value,
        significant_at_05=p_value < 0.05,
        favored_model=favored,
        sample_status=sample_status_for(len(shared_ids), min_sample_size),
        test_method="exact_binomial",
    )


def compare_all_models_mcnemar(
    tasks: list[Task],
    verdicts_by_model: dict[str, list[Verdict]],
    *,
    include_per_skill: bool = True,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> list[McNemarResult]:
    specs = sorted(verdicts_by_model.keys())
    if len(specs) < 2:
        return []
    skill_by_id = {t.task_id: t.skill for t in tasks}
    all_skills = sorted({t.skill for t in tasks})
    results: list[McNemarResult] = []
    for spec_a, spec_b in combinations(specs, 2):
        va = verdicts_by_model[spec_a]
        vb = verdicts_by_model[spec_b]
        results.append(
            mcnemar_test(
                va,
                vb,
                model_a=spec_a,
                model_b=spec_b,
                scope="overall",
                min_sample_size=min_sample_size,
            )
        )
        if include_per_skill:
            for skill in all_skills:
                va_s = [v for v in va if skill_by_id.get(v.task_id) == skill]
                vb_s = [v for v in vb if skill_by_id.get(v.task_id) == skill]
                if va_s and vb_s:
                    results.append(
                        mcnemar_test(
                            va_s,
                            vb_s,
                            model_a=spec_a,
                            model_b=spec_b,
                            scope=skill,
                            min_sample_size=min_sample_size,
                        )
                    )
    return results


def compute_cell_stats(
    tasks: list[Task],
    verdicts_by_model: dict[str, list[Verdict]],
    *,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> list[CellStat]:
    task_by_id = {t.task_id: t for t in tasks}
    cells: list[CellStat] = []
    family_agg: dict[str, tuple[int, int]] = {}
    skill_agg: dict[str, tuple[int, int]] = {}

    for spec in sorted(verdicts_by_model.keys()):
        verdicts = verdicts_by_model[spec]
        m_ok = sum(1 for v in verdicts if v.correct)
        cells.append(
            build_cell_stat(
                f"model:{spec}",
                "model",
                spec,
                correct=m_ok,
                total=len(verdicts),
                min_sample_size=min_sample_size,
            )
        )
        ms_counts: dict[str, tuple[int, int]] = {}
        for v in verdicts:
            task = task_by_id.get(v.task_id)
            if task is None:
                continue
            ok_flag = 1 if v.correct else 0
            f_ok, f_tot = family_agg.get(task.family, (0, 0))
            family_agg[task.family] = (f_ok + ok_flag, f_tot + 1)
            s_ok, s_tot = skill_agg.get(task.skill, (0, 0))
            skill_agg[task.skill] = (s_ok + ok_flag, s_tot + 1)
            ms_ok, ms_tot = ms_counts.get(task.skill, (0, 0))
            ms_counts[task.skill] = (ms_ok + ok_flag, ms_tot + 1)
        for skill, (ms_ok, ms_tot) in sorted(ms_counts.items()):
            cells.append(
                build_cell_stat(
                    f"model_skill:{spec}:{skill}",
                    "model_skill",
                    f"{spec} | {skill}",
                    correct=ms_ok,
                    total=ms_tot,
                    min_sample_size=min_sample_size,
                )
            )

    for fam, (f_ok, f_tot) in sorted(family_agg.items()):
        cells.append(
            build_cell_stat(
                f"family:{fam}",
                "family",
                fam,
                correct=f_ok,
                total=f_tot,
                min_sample_size=min_sample_size,
            )
        )
    for skill, (s_ok, s_tot) in sorted(skill_agg.items()):
        cells.append(
            build_cell_stat(
                f"skill:{skill}",
                "skill",
                skill,
                correct=s_ok,
                total=s_tot,
                min_sample_size=min_sample_size,
            )
        )
    return cells


def _candidate_set(task: Task) -> set[str]:
    out: set[str] = set()
    if task.choices:
        out.update(normalize_label(str(c)) for c in task.choices)
    for key in ("candidate_labels", "labels", "rows", "series_names"):
        raw = task.data.get(key)
        if isinstance(raw, list):
            out.update(normalize_label(str(item)) for item in raw)
    return {c for c in out if c}


def classify_task_error(task: Task, verdict: Verdict) -> ErrorTaxonomyCategory | None:
    if verdict.correct:
        return None
    if verdict.outcome == "refused":
        return "refused"
    if verdict.outcome == "error":
        return "error"
    if verdict.outcome == "unparseable" or verdict.parsed_answer is None:
        return "format_error"

    if task.answer_type in {"label", "choice"}:
        parsed_norm = normalize_label(str(verdict.parsed_answer))
        expected_norm = normalize_label(str(task.correct_answer))
        candidates = _candidate_set(task)
        if parsed_norm and parsed_norm in candidates and parsed_norm != expected_norm:
            return "wrong_item"
        return "misread_value" if parsed_norm else "format_error"

    if task.answer_type == "boolean":
        return "misread_value"

    try:
        parsed_num = float(verdict.parsed_answer)
        expected_num = float(task.correct_answer)
    except (TypeError, ValueError):
        return "format_error"

    diff = abs(parsed_num - expected_num)
    if (
        task.skill == "count" or (task.tolerance is None and expected_num.is_integer())
    ) and abs(diff - 1.0) <= 1e-6 and parsed_num.is_integer():
        return "off_by_one"

    if task.tolerance is not None and task.tolerance > 0.0:
        if task.tolerance_mode == "relative":
            base_tol = max(abs(expected_num) * (task.tolerance / 100.0), 1e-9)
        else:
            base_tol = float(task.tolerance)
        if diff <= 2.0 * base_tol + 1e-9:
            return "near_miss"

    return "misread_value"
