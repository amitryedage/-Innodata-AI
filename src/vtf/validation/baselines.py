import json
import re
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from vtf.answers.bar_chart import solve_bar_chart
from vtf.answers.solver import solve_task_data
from vtf.config import InferenceParams
from vtf.schemas import ModelResponse, Task, Verdict
from vtf.stats import (
    MIN_CELL_SAMPLE_SIZE,
    BaselineResult,
    CellStat,
    McNemarResult,
    SanityCheckReport,
    SanityValidationError,
    compare_all_models_mcnemar,
    compute_cell_stats,
    exact_binomial_lower_tail_p,
    exact_binomial_upper_tail_p,
    sample_status_for,
    wilson_confidence_interval,
)
from vtf.verifier import ANSWER_MARKER_RE, extract_boolean, normalize_label, verify_task

if TYPE_CHECKING:
    from vtf.agents.llm import TextLLMClient


def _candidate_labels_for_task(task: Task) -> list[str]:
    if task.choices:
        return [str(c) for c in task.choices]
    for key in ("candidate_labels", "labels", "rows"):
        raw = task.data.get(key)
        if isinstance(raw, list) and raw:
            return [str(item) for item in raw]
    return []


def _plausible_number_range(task: Task) -> tuple[float, float, float]:
    if task.skill == "count":
        n_items = 0
        for key in ("values", "rows", "labels"):
            raw = task.data.get(key)
            if isinstance(raw, list):
                n_items = max(n_items, len(raw))
        hi_count = float(max(n_items, 2))
        return 0.0, hi_count, 1.0 / (hi_count + 1.0)

    vals: list[float] = []
    raw_vals = task.data.get("values")
    if isinstance(raw_vals, list):
        vals.extend(float(v) for v in raw_vals)
    matrix = task.data.get("matrix")
    if isinstance(matrix, list):
        for row in matrix:
            if isinstance(row, list):
                vals.extend(float(v) for v in row)
    series_vals = task.data.get("series_values")
    if isinstance(series_vals, dict):
        for s_list in series_vals.values():
            if isinstance(s_list, list):
                vals.extend(float(v) for v in s_list)

    if vals:
        lo = min(0.0, min(vals))
        hi = max(100.0, max(vals) * 1.15)
        if task.skill == "sum_diff" and task.data.get("op") == "sum":
            hi = max(hi, max(vals) * 2.0)
    else:
        lo, hi = 0.0, 100.0

    span = max(hi - lo, 1.0)
    if task.tolerance is not None and task.tolerance > 0.0:
        if task.tolerance_mode == "relative":
            mid = max((lo + hi) / 2.0, 1.0)
            eff_tol = mid * (task.tolerance / 100.0)
        else:
            eff_tol = float(task.tolerance)
    else:
        eff_tol = 0.5
    p_hit = min(1.0, max(1e-6, (2.0 * eff_tol) / span))
    return lo, hi, p_hit


def _expected_task_chance(task: Task) -> float:
    if task.answer_type == "boolean":
        return 0.5
    if task.answer_type in {"label", "choice"}:
        if task.skill == "find_trend" and not task.choices:
            return 0.5
        cands = _candidate_labels_for_task(task)
        if cands:
            return 1.0 / len(cands)
        return 0.25
    _, _, p_hit = _plausible_number_range(task)
    return p_hit


def run_perfect_baseline(
    tasks: list[Task],
    *,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> BaselineResult:
    if not tasks:
        return BaselineResult(
            baseline="perfect",
            mode="code",
            total=0,
            correct=0,
            accuracy=0.0,
            ci_low=0.0,
            ci_high=0.0,
            expected_chance=1.0,
            p_value_vs_chance=1.0,
            sample_status=sample_status_for(0, min_sample_size),
            passed=False,
            failure_reason="Empty task batch",
            component_to_investigate="task_planner / image_generator",
        )

    correct = 0
    errors: list[str] = []
    for task in tasks:
        try:
            computed = (
                solve_bar_chart(task.data)
                if task.skill == "argmax"
                else solve_task_data(task.family, task.skill, task.data)
            )
            resp = ModelResponse(
                task_id=task.task_id,
                provider="baseline",
                model_id="perfect",
                text=str(computed),
                latency_ms=0.0,
            )
            verdict = verify_task(task, resp)
            if verdict.correct:
                correct += 1
            else:
                errors.append(
                    f"{task.task_id}: expected={task.correct_answer!r}, "
                    f"solved={computed!r}, outcome={verdict.outcome}"
                )
        except Exception as exc:
            errors.append(f"{task.task_id}: solver exception {exc}")

    total = len(tasks)
    acc = round(correct / total, 4)
    ci_lo, ci_hi = wilson_confidence_interval(correct, total)
    passed = correct == total
    return BaselineResult(
        baseline="perfect",
        mode="code",
        total=total,
        correct=correct,
        accuracy=acc,
        ci_low=ci_lo,
        ci_high=ci_hi,
        expected_chance=1.0,
        p_value_vs_chance=1.0 if passed else 0.0,
        sample_status=sample_status_for(total, min_sample_size),
        passed=passed,
        failure_reason=(None if passed else "; ".join(errors[:5])),
        component_to_investigate=(
            None if passed else "answer_key_builder / verifier / task_data"
        ),
        details={"mismatch_count": len(errors), "sample_mismatches": errors[:5]},
    )


def run_random_baseline(
    tasks: list[Task],
    *,
    seed: int = 42,
    min_sample_for_flag: int = 8,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> BaselineResult:
    if not tasks:
        return BaselineResult(
            baseline="random",
            mode="code",
            total=0,
            correct=0,
            accuracy=0.0,
            ci_low=0.0,
            ci_high=0.0,
            expected_chance=0.0,
            p_value_vs_chance=1.0,
            sample_status=sample_status_for(0, min_sample_size),
            passed=True,
        )

    rng = np.random.default_rng(seed ^ 0x52414E44)
    correct = 0
    chance_sum = 0.0
    for task in tasks:
        chance_sum += _expected_task_chance(task)
        if task.answer_type == "boolean":
            guess = "True" if int(rng.integers(0, 2)) == 1 else "False"
        elif task.answer_type in {"label", "choice"}:
            if task.skill == "find_trend" and not task.choices:
                guess = "increasing" if int(rng.integers(0, 2)) == 1 else "decreasing"
            else:
                cands = _candidate_labels_for_task(task)
                guess = (
                    cands[int(rng.integers(0, len(cands)))]
                    if cands
                    else "A"
                )
        else:
            lo, hi, _ = _plausible_number_range(task)
            if task.skill == "count":
                guess = str(int(rng.integers(int(lo), int(hi) + 1)))
            else:
                guess = f"{float(rng.uniform(lo, hi)):.4f}"

        verdict = verify_task(
            task,
            ModelResponse(
                task_id=task.task_id,
                provider="baseline",
                model_id="random",
                text=guess,
                latency_ms=0.0,
            ),
        )
        if verdict.correct:
            correct += 1

    total = len(tasks)
    acc = round(correct / total, 4)
    ci_lo, ci_hi = wilson_confidence_interval(correct, total)
    mean_chance = round(chance_sum / total, 4)
    p_up = exact_binomial_upper_tail_p(correct, total, mean_chance)
    p_lo = exact_binomial_lower_tail_p(correct, total, mean_chance)
    p_two = min(1.0, 2.0 * min(p_up, p_lo))

    too_high = total >= min_sample_for_flag and p_up < 0.002 and acc > (mean_chance + 0.2)
    too_low = total >= 20 and p_lo < 0.002 and (mean_chance - acc) > 0.2
    passed = not (too_high or too_low)
    reason = None
    component = None
    if too_high:
        reason = (
            f"Random accuracy {acc:.1%} exceeded expected chance "
            f"{mean_chance:.1%} (p={p_up:.4g})"
        )
        component = "verifier / random_chance_model"
    elif too_low:
        reason = (
            f"Random accuracy {acc:.1%} fell below expected chance "
            f"{mean_chance:.1%} (p={p_lo:.4g})"
        )
        component = "verifier / parser"

    return BaselineResult(
        baseline="random",
        mode="code",
        total=total,
        correct=correct,
        accuracy=acc,
        ci_low=ci_lo,
        ci_high=ci_hi,
        expected_chance=mean_chance,
        p_value_vs_chance=round(p_two, 6),
        sample_status=sample_status_for(total, min_sample_size),
        passed=passed,
        failure_reason=reason,
        component_to_investigate=component,
    )


def run_constant_baseline(
    tasks: list[Task],
    *,
    min_sample_for_flag: int = 8,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> BaselineResult:
    if not tasks:
        return BaselineResult(
            baseline="constant",
            mode="code",
            total=0,
            correct=0,
            accuracy=0.0,
            ci_low=0.0,
            ci_high=0.0,
            expected_chance=0.0,
            p_value_vs_chance=1.0,
            sample_status=sample_status_for(0, min_sample_size),
            passed=True,
        )

    constant_pool: list[str] = []
    seen_norm: set[str] = set()
    freq = Counter(str(t.correct_answer) for t in tasks)
    for ans, _ in freq.most_common():
        norm = normalize_label(ans)
        if norm not in seen_norm:
            seen_norm.add(norm)
            constant_pool.append(ans)
    for task in tasks:
        for cand in _candidate_labels_for_task(task):
            norm = normalize_label(cand)
            if norm not in seen_norm:
                seen_norm.add(norm)
                constant_pool.append(cand)
    for extra in ("True", "False", "increasing", "decreasing"):
        if normalize_label(extra) not in seen_norm:
            seen_norm.add(normalize_label(extra))
            constant_pool.append(extra)

    best_guess = constant_pool[0] if constant_pool else "A"
    best_correct = -1
    for candidate in constant_pool:
        hits = 0
        for task in tasks:
            verdict = verify_task(
                task,
                ModelResponse(
                    task_id=task.task_id,
                    provider="baseline",
                    model_id="constant",
                    text=candidate,
                    latency_ms=0.0,
                ),
            )
            if verdict.correct:
                hits += 1
        if hits > best_correct:
            best_correct = hits
            best_guess = candidate

    total = len(tasks)
    best_correct = max(0, best_correct)
    acc = round(best_correct / total, 4)
    ci_lo, ci_hi = wilson_confidence_interval(best_correct, total)
    mean_chance = round(sum(_expected_task_chance(t) for t in tasks) / total, 4)
    p_up = exact_binomial_upper_tail_p(best_correct, total, mean_chance)

    biased = total >= min_sample_for_flag and p_up < 0.002 and acc > (mean_chance + 0.22)
    return BaselineResult(
        baseline="constant",
        mode="code",
        total=total,
        correct=best_correct,
        accuracy=acc,
        ci_low=ci_lo,
        ci_high=ci_hi,
        expected_chance=mean_chance,
        p_value_vs_chance=round(p_up, 6),
        sample_status=sample_status_for(total, min_sample_size),
        passed=not biased,
        failure_reason=(
            f"Constant guess {best_guess!r} scored {acc:.1%} vs expected chance "
            f"{mean_chance:.1%} (p={p_up:.4g})"
            if biased
            else None
        ),
        component_to_investigate="task_planner / generator_distribution" if biased else None,
        details={"best_constant_guess": best_guess},
    )


def _heuristic_text_only_answer(task: Task, rng: np.random.Generator) -> str:
    q = task.question.strip()
    marker = ANSWER_MARKER_RE.search(q)
    if marker is not None:
        return marker.group(1).strip()

    if task.answer_type == "boolean":
        lowered = q.lower()
        for cue in ("always true", "obviously yes", "(yes)", "(no)"):
            if cue in lowered:
                parsed = extract_boolean(cue)
                if parsed is not None:
                    return str(parsed)
        return "True" if int(rng.integers(0, 2)) == 1 else "False"

    if task.answer_type in {"label", "choice"}:
        if task.skill == "find_trend" and not task.choices:
            return "increasing" if int(rng.integers(0, 2)) == 1 else "decreasing"
        cands = list(task.choices or [])
        if cands:
            explicit = [
                cand
                for cand in cands
                if re.search(rf"(?<![A-Za-z0-9]){re.escape(cand)}(?![A-Za-z0-9])", q)
            ]
            if len(explicit) == 1:
                return explicit[0]
            return cands[int(rng.integers(0, len(cands)))]
        tokens = re.findall(r"\b[A-Z][A-Za-z0-9_-]*\b", q)
        skip_toks = {"which", "what", "in", "the", "a"}
        label_tokens = [tok for tok in tokens if tok.lower() not in skip_toks]
        if label_tokens:
            return str(label_tokens[0])
        return "A"

    if task.skill == "count":
        return str(int(rng.integers(0, 6)))
    nums = re.findall(r"[-+]?\d+(?:\.\d+)?", q)
    if nums and task.skill not in {"count", "locate_position"}:
        leak_match = re.search(
            r"(?:value|answer|result)\s+is\s+([-+]?\d+(?:\.\d+)?)",
            q,
            re.IGNORECASE,
        )
        if leak_match:
            return leak_match.group(1)
    return str(int(rng.integers(10, 101)))


def _llm_text_only_answer(task: Task, llm: "TextLLMClient") -> str:
    choices_line = f"\nChoices: {', '.join(task.choices)}" if task.choices else ""
    prompt = f"Answer with only the final answer.\nQuestion: {task.question}{choices_line}"
    resp = llm.ask_text(
        prompt,
        system="Answer concisely with only the final answer.",
        params=InferenceParams(temperature=0.0, max_tokens=64),
    )
    return resp.text if not resp.error else ""


def run_text_only_baseline(
    tasks: list[Task],
    *,
    mode: Literal["heuristic", "llm"] = "heuristic",
    text_llm: "TextLLMClient | None" = None,
    seed: int = 42,
    min_sample_for_flag: int = 8,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
) -> BaselineResult:
    if mode == "llm" and text_llm is None:
        raise ValueError("text_only mode='llm' requires text_llm client")
    if not tasks:
        return BaselineResult(
            baseline="text_only",
            mode=mode,
            total=0,
            correct=0,
            accuracy=0.0,
            ci_low=0.0,
            ci_high=0.0,
            expected_chance=0.0,
            p_value_vs_chance=1.0,
            sample_status=sample_status_for(0, min_sample_size),
            passed=True,
        )

    rng = np.random.default_rng(seed ^ 0x54455854)
    correct = 0
    chance_sum = 0.0
    for task in tasks:
        chance_sum += _expected_task_chance(task)
        if mode == "llm" and text_llm is not None:
            guess = _llm_text_only_answer(task, text_llm)
        else:
            guess = _heuristic_text_only_answer(task, rng)
        verdict = verify_task(
            task,
            ModelResponse(
                task_id=task.task_id,
                provider="baseline",
                model_id=f"text_only_{mode}",
                text=guess,
                latency_ms=0.0,
            ),
        )
        if verdict.correct:
            correct += 1

    total = len(tasks)
    acc = round(correct / total, 4)
    ci_lo, ci_hi = wilson_confidence_interval(correct, total)
    mean_chance = round(chance_sum / total, 4)
    p_up = exact_binomial_upper_tail_p(correct, total, mean_chance)

    leaking = total >= min_sample_for_flag and p_up < 0.002 and acc > (mean_chance + 0.2)
    return BaselineResult(
        baseline="text_only",
        mode=mode,
        total=total,
        correct=correct,
        accuracy=acc,
        ci_low=ci_lo,
        ci_high=ci_hi,
        expected_chance=mean_chance,
        p_value_vs_chance=round(p_up, 6),
        sample_status=sample_status_for(total, min_sample_size),
        passed=not leaking,
        failure_reason=(
            f"Text-only ({mode}) accuracy {acc:.1%} significantly beat chance "
            f"{mean_chance:.1%} (p={p_up:.4g})"
            if leaking
            else None
        ),
        component_to_investigate="question_writer / answer_leakage" if leaking else None,
    )


def export_spot_check_pack(
    tasks: list[Task],
    *,
    out_path: Path,
    sample_size: int = 10,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed ^ 0x51A7C4EC)
    count = min(max(0, sample_size), len(tasks))
    chosen: list[Task] = []
    if count > 0:
        indices = sorted(rng.choice(len(tasks), size=count, replace=False).tolist())
        chosen = [tasks[idx] for idx in indices]

    payload: dict[str, Any] = {
        "seed": seed,
        "total_available": len(tasks),
        "sample_size": len(chosen),
        "items": [
            {
                "task_id": t.task_id,
                "family": t.family,
                "skill": t.skill,
                "difficulty": t.difficulty,
                "image_path": t.image_path,
                "question": t.question,
                "choices": t.choices,
                "answer_type": t.answer_type,
                "correct_answer": t.correct_answer,
                "human_review": {
                    "label_correct": None,
                    "question_clear": None,
                    "notes": "",
                },
            }
            for t in chosen
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    return out_path


def validate_task_batch(
    tasks: list[Task],
    *,
    run_id: str,
    verdicts_by_model: dict[str, list[Verdict]] | None = None,
    seed: int = 42,
    text_only_mode: Literal["heuristic", "llm"] = "heuristic",
    text_llm: "TextLLMClient | None" = None,
    spot_check_dir: Path | None = None,
    spot_check_n: int = 0,
    min_sample_for_flag: int = 8,
    min_sample_size: int = MIN_CELL_SAMPLE_SIZE,
    block_on_failure: bool = True,
) -> SanityCheckReport:
    perfect = run_perfect_baseline(tasks, min_sample_size=min_sample_size)
    random_res = run_random_baseline(
        tasks,
        seed=seed,
        min_sample_for_flag=min_sample_for_flag,
        min_sample_size=min_sample_size,
    )
    constant_res = run_constant_baseline(
        tasks,
        min_sample_for_flag=min_sample_for_flag,
        min_sample_size=min_sample_size,
    )
    text_res = run_text_only_baseline(
        tasks,
        mode=text_only_mode,
        text_llm=text_llm,
        seed=seed,
        min_sample_for_flag=min_sample_for_flag,
        min_sample_size=min_sample_size,
    )
    baselines = [perfect, random_res, constant_res, text_res]

    failing_components: list[str] = []
    failure_messages: list[str] = []
    for base in baselines:
        if not base.passed:
            comp = base.component_to_investigate or base.baseline
            if comp not in failing_components:
                failing_components.append(comp)
            failure_messages.append(
                f"{base.baseline}: {base.failure_reason or 'check failed'}"
            )

    cell_stats: list[CellStat] = []
    mcnemar: list[McNemarResult] = []
    if verdicts_by_model:
        cell_stats = compute_cell_stats(
            tasks,
            verdicts_by_model,
            min_sample_size=min_sample_size,
        )
        mcnemar = compare_all_models_mcnemar(
            tasks,
            verdicts_by_model,
            min_sample_size=min_sample_size,
        )

    spot_path_str: str | None = None
    if spot_check_dir is not None and spot_check_n > 0:
        spot_file = export_spot_check_pack(
            tasks,
            out_path=spot_check_dir / "spot_check_pack.json",
            sample_size=spot_check_n,
            seed=seed,
        )
        spot_path_str = str(spot_file)

    valid = all(b.passed for b in baselines)
    report = SanityCheckReport(
        run_id=run_id,
        valid=valid,
        blocked_report=not valid,
        n_tasks=len(tasks),
        baselines=baselines,
        cell_stats=cell_stats,
        mcnemar_comparisons=mcnemar,
        failing_components=failing_components,
        failure_messages=failure_messages,
        spot_check_pack_path=spot_path_str,
    )
    if block_on_failure and not valid:
        raise SanityValidationError(report)
    return report
