import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from vtf.agents.llm import TextLLMClient
from vtf.agents.messages import (
    AnalysisReport,
    AnswerKeyResult,
    DraftQuestion,
    EvalBatch,
    GeneratedVisual,
    ModelRunSummary,
    PlannedItem,
    PlanRequest,
    TaskPlan,
    VerifiedBatch,
)
from vtf.answers.bar_chart import solve_bar_chart
from vtf.answers.solver import solve_task_data
from vtf.cache import ResponseCache, build_cache_key
from vtf.config import InferenceParams, RunConfig
from vtf.generators.registry import generate_single_visual, plan_task_assignments
from vtf.providers.registry import AllowedHostsMap
from vtf.questions.bank import QuestionSpec, build_question, check_answer_leakage
from vtf.runner import evaluate_tasks
from vtf.schemas import ModelResponse, Task, Verdict
from vtf.secrets.redact import redact_text
from vtf.secrets.resolver import SecretResolver
from vtf.stats import (
    classify_task_error,
    compare_all_models_mcnemar,
    compute_cell_stats,
)
from vtf.stats import wilson_confidence_interval as wilson_confidence_interval
from vtf.verifier import is_refusal_response, verify_task

QUESTION_REWRITE_SYSTEM = (
    "You are rewriting a benchmark chart/table question for phrasing variety. "
    "Preserve EVERY category name, row/column label, numeric threshold, target value, "
    "comparison direction, and answer type exactly. Output ONLY the single rewritten question."
)

ANALYST_SYSTEM = (
    "You are a concise benchmark evaluation analyst. Summarize model performance, "
    "weakest chart families and skills, failure modes, and cost in 2-4 factual sentences."
)


def _difficulty_tag(difficulty: dict[str, Any]) -> str:
    canonical = json.dumps(difficulty, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


def _contains_token(candidate: str, token: str, *, numeric: bool = False) -> bool:
    if not token:
        return True
    if numeric:
        return re.search(rf"(?<![\d.]){re.escape(token)}(?!(?:\d|\.\d))", candidate) is not None
    return (
        re.search(
            rf"(?<![A-Za-z0-9]){re.escape(token)}(?![A-Za-z0-9])",
            candidate,
            re.IGNORECASE,
        )
        is not None
    )


def _contains_any_word(candidate: str, words: tuple[str, ...]) -> bool:
    lowered = candidate.lower()
    return any(re.search(rf"\b{re.escape(w)}\b", lowered) is not None for w in words)


def _validate_rewritten_question(visual: GeneratedVisual, candidate: str) -> str | None:
    cleaned = candidate.strip()
    if len(cleaned) < 8:
        return "empty_or_too_short"
    if len(cleaned) > 500:
        return "too_long"
    if "\n" in cleaned or "\r" in cleaned:
        return "multi_line_output"
    if re.search(r"\banswer\s*:", cleaned, re.IGNORECASE):
        return "answer_prefix"
    if "***REDACTED***" in cleaned:
        return "redacted_content"
    if is_refusal_response(
        ModelResponse(provider="agent", model_id="", text=cleaned, latency_ms=0.0)
    ):
        return "refusal"

    data = visual.data
    skill = visual.skill
    family = visual.family

    required_text_tokens: list[str] = []
    required_numeric_tokens: list[str] = []

    if family == "table" and skill in {"compare", "count", "sum_diff"}:
        required_text_tokens.append(str(data["target_col"]))
    if family == "grouped_bar" and skill in {"compare", "count", "sum_diff"}:
        required_text_tokens.append(str(data["target_series"]))

    if skill == "read_value":
        if family == "table":
            required_text_tokens.extend([str(data["target_row"]), str(data["target_col"])])
        else:
            required_text_tokens.append(str(data["target_label"]))
    elif skill == "compare":
        required_text_tokens.extend([str(data["compare_a"]), str(data["compare_b"])])
        if not _contains_any_word(cleaned, ("larger", "higher", "greater", "bigger", "more")):
            return "missing_compare_direction"
        if _contains_any_word(cleaned, ("smaller", "lower", "less", "least", "lowest", "not")):
            return "contradictory_compare_direction"
    elif skill == "count":
        required_numeric_tokens.append(str(int(round(float(data["threshold"])))))
        if not _contains_any_word(
            cleaned, ("greater", "exceed", "exceeds", "above", "more", "over")
        ):
            return "missing_count_comparator"
        if _contains_any_word(
            cleaned, ("below", "under", "less", "fewer", "smaller", "lower", "not")
        ):
            return "contradictory_count_comparator"
    elif skill == "sum_diff":
        required_text_tokens.extend([str(data["item_a"]), str(data["item_b"])])
        op = str(data["op"])
        if op == "sum":
            if not _contains_any_word(cleaned, ("sum", "add", "plus", "total", "combined")):
                return "missing_sum_operator"
            if _contains_any_word(cleaned, ("difference", "differ", "subtract", "minus")):
                return "contradictory_sum_operator"
        else:
            if not _contains_any_word(cleaned, ("difference", "differ", "subtract", "minus")):
                return "missing_diff_operator"
            if _contains_any_word(cleaned, ("sum", "add", "plus", "total", "combined")):
                return "contradictory_diff_operator"
    elif skill == "find_trend":
        labels = [str(label) for label in data["labels"]]
        required_text_tokens.extend([labels[0], labels[-1]])
        if data.get("use_boolean"):
            if not _contains_any_word(cleaned, ("increasing", "increase", "upward")):
                return "missing_trend_direction"
            if _contains_any_word(cleaned, ("decreasing", "decrease", "downward", "not")):
                return "contradictory_trend_direction"
        else:
            if not (
                _contains_any_word(cleaned, ("increasing",))
                and _contains_any_word(cleaned, ("decreasing",))
            ):
                return "missing_trend_choices"
            if _contains_any_word(cleaned, ("not",)):
                return "contradictory_trend_choices"
    elif skill == "locate_position":
        required_numeric_tokens.append(str(int(round(float(data["target_value"])))))
        required_text_tokens.append(str(data["target_col"]))
    elif skill == "read_legend":
        if family == "grouped_bar":
            required_text_tokens.append(str(data["target_category"]))
            if not _contains_any_word(cleaned, ("larger", "higher", "leads", "greater")):
                return "missing_legend_direction"
            if _contains_any_word(
                cleaned, ("smaller", "lower", "less", "least", "lowest", "not")
            ):
                return "contradictory_legend_direction"
        else:
            mode = str(data.get("legend_mode", "largest"))
            if mode == "largest":
                allowed = ("largest", "highest", "greatest")
                forbidden = ("smallest", "lowest", "least", "not")
            else:
                allowed = ("smallest", "lowest", "least")
                forbidden = ("largest", "highest", "greatest", "not")
            if not _contains_any_word(cleaned, allowed):
                return "missing_legend_mode"
            if _contains_any_word(cleaned, forbidden):
                return "contradictory_legend_mode"
    elif skill == "argmax":
        if not _contains_any_word(
            cleaned, ("largest", "highest", "tallest", "maximum", "greatest", "most")
        ):
            return "missing_argmax_intent"
        if _contains_any_word(
            cleaned, ("smallest", "lowest", "least", "minimum", "second", "2nd", "not")
        ):
            return "contradictory_argmax_intent"
    elif skill == "rank":
        if not _contains_any_word(cleaned, ("second", "2nd")):
            return "missing_rank_intent"
        if _contains_any_word(cleaned, ("smallest", "lowest", "least", "minimum", "not")):
            return "contradictory_rank_intent"

    for token in required_text_tokens:
        if not _contains_token(cleaned, token, numeric=False):
            return f"missing_entity:{token}"
    for token in required_numeric_tokens:
        if not _contains_token(cleaned, token, numeric=True):
            return f"missing_numeric:{token}"

    return None


class AgentBudget:
    def __init__(self, max_cost_usd: float | None = None) -> None:
        self.max_cost_usd = max_cost_usd
        self.agent_spent_usd = 0.0
        self.model_spent_usd = 0.0

    @property
    def total_spent_usd(self) -> float:
        return self.agent_spent_usd + self.model_spent_usd

    def remaining_usd(self) -> float | None:
        if self.max_cost_usd is None:
            return None
        return max(0.0, self.max_cost_usd - self.total_spent_usd)

    def exhausted(self) -> bool:
        return self.max_cost_usd is not None and self.total_spent_usd >= self.max_cost_usd

    def record_agent(self, cost_usd: float | None) -> None:
        if cost_usd is not None and cost_usd > 0.0:
            self.agent_spent_usd += cost_usd

    def record_model(self, cost_usd: float | None) -> None:
        if cost_usd is not None and cost_usd > 0.0:
            self.model_spent_usd += cost_usd


class CodeTaskPlanner:
    name = "task_planner"

    def plan(self, request: PlanRequest) -> TaskPlan:
        cfg, planned = plan_task_assignments(
            n=request.n_tasks,
            base_seed=request.base_seed,
            families=request.families,
            skills=request.skills,
            knobs=request.knobs,
            preset=request.preset,
        )
        items = [
            PlannedItem(
                task_id=item.task_id,
                family=item.family,
                skill=item.skill,
                seed=item.seed,
                image_rel_path=item.image_rel_path,
                target_slot=item.target_slot,
                difficulty_preset=request.preset,
            )
            for item in planned
        ]
        return TaskPlan(
            run_id=request.run_id,
            n_tasks=request.n_tasks,
            base_seed=request.base_seed,
            knobs=cfg,
            items=items,
            planner_mode="code",
        )


class CodeImageGenerator:
    name = "image_generator"

    def generate(self, plan: TaskPlan, *, run_dir: Path) -> list[GeneratedVisual]:
        visuals: list[GeneratedVisual] = []
        for item in plan.items:
            visual = generate_single_visual(
                task_id=item.task_id,
                family=item.family,
                skill=item.skill,
                seed=item.seed,
                image_path=run_dir / item.image_rel_path,
                image_rel_path=item.image_rel_path,
                knobs=plan.knobs,
                target_slot=item.target_slot,
            )
            visuals.append(visual)
        return visuals


class TemplateAndLLMQuestionWriter:
    name = "question_writer"

    def __init__(
        self,
        *,
        llm: TextLLMClient | None = None,
        cache_path: Path | None = None,
        use_cache: bool = True,
        params: InferenceParams | None = None,
        budget: AgentBudget | None = None,
    ) -> None:
        self._llm = llm
        self._use_cache = use_cache
        self._cache = ResponseCache(cache_path) if (use_cache and cache_path is not None) else None
        self._params = params or InferenceParams(temperature=0.0, max_tokens=256)
        self._budget = budget

    def _baseline(self, visual: GeneratedVisual) -> tuple[QuestionSpec, str, str]:
        rng = np.random.default_rng(visual.seed ^ 0x41526374)
        q_spec = build_question(
            visual.family,
            visual.skill,
            visual.data,
            rng,
            legacy_bar_argmax=visual.legacy_bar_argmax,
        )
        tpl_hash = hashlib.sha256(q_spec.question.encode("utf-8")).hexdigest()[:8]
        template_id = f"{visual.family}:{visual.skill}:{tpl_hash}"
        diff_tag = _difficulty_tag(visual.difficulty)
        return q_spec, template_id, diff_tag

    def write_template_only(
        self,
        visual: GeneratedVisual,
        *,
        fallback_reason: str | None = None,
    ) -> DraftQuestion:
        q_spec, template_id, diff_tag = self._baseline(visual)
        return DraftQuestion(
            task_id=visual.task_id,
            family=visual.family,
            skill=visual.skill,
            seed=visual.seed,
            template_id=template_id,
            difficulty_tag=diff_tag,
            question=q_spec.question,
            choices=q_spec.choices,
            answer_type=q_spec.answer_type,
            tolerance_mode=q_spec.tolerance_mode,
            tolerance=q_spec.tolerance,
            unit_scale=q_spec.unit_scale,
            question_mode="template",
            cache_hit=False,
            fallback_reason=fallback_reason,
            data=visual.data,
        )

    def write(self, visual: GeneratedVisual) -> DraftQuestion:
        q_spec, template_id, diff_tag = self._baseline(visual)
        if self._llm is None:
            return DraftQuestion(
                task_id=visual.task_id,
                family=visual.family,
                skill=visual.skill,
                seed=visual.seed,
                template_id=template_id,
                difficulty_tag=diff_tag,
                question=q_spec.question,
                choices=q_spec.choices,
                answer_type=q_spec.answer_type,
                tolerance_mode=q_spec.tolerance_mode,
                tolerance=q_spec.tolerance,
                unit_scale=q_spec.unit_scale,
                question_mode="template",
                cache_hit=False,
                fallback_reason=None,
                data=visual.data,
            )

        cache_key = build_cache_key(
            provider="agent_question_writer",
            model_id=self._llm.name,
            base_url=getattr(self._llm, "base_url", ""),
            image_sha256=f"{template_id}:{visual.seed}:{diff_tag}",
            system_prompt=QUESTION_REWRITE_SYSTEM,
            question=q_spec.question,
            params=self._params,
        )

        cache_hit = False
        candidate_resp: ModelResponse | None = None
        if self._cache is not None:
            cached = self._cache.get(cache_key)
            if cached is not None:
                cache_hit = True
                candidate_resp = cached

        if candidate_resp is None:
            if self._budget is not None and self._budget.exhausted():
                return self.write_template_only(
                    visual,
                    fallback_reason="max_cost_reached",
                )
            prompt = (
                f"TASK FAMILY: {visual.family}\n"
                f"SKILL: {visual.skill}\n"
                f"ANSWER TYPE: {q_spec.answer_type}\n"
                f"ORIGINAL QUESTION: {q_spec.question}\n"
                "Rewrite cleanly in 1 sentence preserving every exact entity and number."
            )
            candidate_resp = self._llm.ask_text(
                prompt,
                system=QUESTION_REWRITE_SYSTEM,
                params=self._params,
            )
            if self._budget is not None and not candidate_resp.cached:
                self._budget.record_agent(candidate_resp.cost_usd)

        if candidate_resp.error is not None:
            return DraftQuestion(
                task_id=visual.task_id,
                family=visual.family,
                skill=visual.skill,
                seed=visual.seed,
                template_id=template_id,
                difficulty_tag=diff_tag,
                question=q_spec.question,
                choices=q_spec.choices,
                answer_type=q_spec.answer_type,
                tolerance_mode=q_spec.tolerance_mode,
                tolerance=q_spec.tolerance,
                unit_scale=q_spec.unit_scale,
                question_mode="template",
                cache_hit=cache_hit,
                fallback_reason=f"llm_error:{candidate_resp.error}",
                data=visual.data,
            )

        rewritten = redact_text(candidate_resp.text).strip()
        if is_refusal_response(candidate_resp):
            validation_error: str | None = "refusal"
        else:
            validation_error = _validate_rewritten_question(visual, rewritten)
        if validation_error is not None:
            return DraftQuestion(
                task_id=visual.task_id,
                family=visual.family,
                skill=visual.skill,
                seed=visual.seed,
                template_id=template_id,
                difficulty_tag=diff_tag,
                question=q_spec.question,
                choices=q_spec.choices,
                answer_type=q_spec.answer_type,
                tolerance_mode=q_spec.tolerance_mode,
                tolerance=q_spec.tolerance,
                unit_scale=q_spec.unit_scale,
                question_mode="template",
                cache_hit=cache_hit,
                fallback_reason=validation_error,
                data=visual.data,
            )

        if self._cache is not None and not cache_hit:
            self._cache.put(cache_key, candidate_resp.model_copy(update={"text": rewritten}))

        return DraftQuestion(
            task_id=visual.task_id,
            family=visual.family,
            skill=visual.skill,
            seed=visual.seed,
            template_id=template_id,
            difficulty_tag=diff_tag,
            question=rewritten,
            choices=q_spec.choices,
            answer_type=q_spec.answer_type,
            tolerance_mode=q_spec.tolerance_mode,
            tolerance=q_spec.tolerance,
            unit_scale=q_spec.unit_scale,
            question_mode="llm",
            cache_hit=cache_hit,
            fallback_reason=None,
            data=visual.data,
        )


class CodeAnswerKeyBuilder:
    name = "answer_key_builder"

    def build(self, visual: GeneratedVisual, draft: DraftQuestion) -> AnswerKeyResult:
        correct_answer = (
            solve_bar_chart(visual.data)
            if visual.skill == "argmax"
            else solve_task_data(visual.family, visual.skill, visual.data)
        )
        check_answer_leakage(draft.question, draft.answer_type, correct_answer, draft.choices)
        task = Task(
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
            question=draft.question,
            answer_type=draft.answer_type,
            choices=draft.choices,
            correct_answer=correct_answer,
            tolerance=draft.tolerance,
            tolerance_mode=draft.tolerance_mode,
            unit_scale=draft.unit_scale,
        )
        return AnswerKeyResult(task=task, solver_mode="code")


class CodeModelRunner:
    name = "model_runner"

    def __init__(
        self,
        *,
        secrets: SecretResolver | None = None,
        allowed_hosts: AllowedHostsMap | None = None,
        cache_path: Path | None = None,
        seed: int | None = None,
    ) -> None:
        self._secrets = secrets
        self._allowed_hosts = allowed_hosts
        self._cache_path = cache_path
        self._seed = seed

    def evaluate(
        self,
        *,
        run_id: str,
        tasks: list[Task],
        model_specs: list[str],
        run_dir: Path,
        config: RunConfig,
        use_cache: bool = True,
        concurrency: int = 8,
        max_cost_usd: float | None = None,
    ) -> EvalBatch:
        active_seed = config.seed if self._seed is None else self._seed
        responses_by_model = evaluate_tasks(
            tasks=tasks,
            model_specs=model_specs,
            run_dir=run_dir,
            seed=active_seed,
            config=config,
            secrets=self._secrets,
            allowed_hosts=self._allowed_hosts,
            use_cache=use_cache,
            cache_path=self._cache_path or config.cache_path,
            concurrency=concurrency,
            max_cost_usd=max_cost_usd,
        )
        return EvalBatch(
            run_id=run_id,
            tasks=tasks,
            responses_by_model=responses_by_model,
        )


class CodeVerifier:
    name = "verifier"

    def verify(self, eval_batch: EvalBatch) -> VerifiedBatch:
        verdicts_by_model: dict[str, list[Verdict]] = {}
        summaries: list[ModelRunSummary] = []
        for spec, responses in eval_batch.responses_by_model.items():
            verdicts = [
                verify_task(task, resp)
                for task, resp in zip(eval_batch.tasks, responses, strict=True)
            ]
            verdicts_by_model[spec] = verdicts
            total = len(verdicts)
            correct = sum(1 for v in verdicts if v.outcome == "correct")
            incorrect = sum(1 for v in verdicts if v.outcome == "incorrect")
            refused = sum(1 for v in verdicts if v.outcome == "refused")
            unparseable = sum(1 for v in verdicts if v.outcome == "unparseable")
            error = sum(1 for v in verdicts if v.outcome == "error")
            total_cost = round(sum(r.cost_usd or 0.0 for r in responses if not r.cached), 6)
            avg_latency = (
                round(sum(r.latency_ms for r in responses) / len(responses), 3)
                if responses
                else 0.0
            )
            summaries.append(
                ModelRunSummary(
                    model_spec=spec,
                    total=total,
                    correct=correct,
                    incorrect=incorrect,
                    refused=refused,
                    unparseable=unparseable,
                    error=error,
                    accuracy=(correct / total) if total else 0.0,
                    total_cost_usd=total_cost,
                    avg_latency_ms=avg_latency,
                )
            )
        return VerifiedBatch(
            run_id=eval_batch.run_id,
            tasks=eval_batch.tasks,
            verdicts_by_model=verdicts_by_model,
            summaries=summaries,
            verifier_mode="code",
        )


def compute_group_breakdowns(
    tasks: list[Task],
    verdicts_by_model: dict[str, list[Verdict]],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], dict[str, int]]:
    task_by_id = {t.task_id: t for t in tasks}
    family_counts: dict[str, tuple[int, int]] = {}
    skill_counts: dict[str, tuple[int, int]] = {}
    failure_modes: dict[str, int] = {
        "incorrect": 0,
        "refused": 0,
        "unparseable": 0,
        "error": 0,
    }
    for verdicts in verdicts_by_model.values():
        for v in verdicts:
            task = task_by_id.get(v.task_id)
            if task is not None:
                f_ok, f_tot = family_counts.get(task.family, (0, 0))
                family_counts[task.family] = (f_ok + (1 if v.correct else 0), f_tot + 1)
                s_ok, s_tot = skill_counts.get(task.skill, (0, 0))
                skill_counts[task.skill] = (s_ok + (1 if v.correct else 0), s_tot + 1)
            if v.outcome in failure_modes:
                failure_modes[v.outcome] += 1
    family_breakdown = {
        fam: {"correct": float(ok), "total": float(tot), "accuracy": round(ok / tot, 4)}
        for fam, (ok, tot) in sorted(family_counts.items())
        if tot > 0
    }
    skill_breakdown = {
        sk: {"correct": float(ok), "total": float(tot), "accuracy": round(ok / tot, 4)}
        for sk, (ok, tot) in sorted(skill_counts.items())
        if tot > 0
    }
    return family_breakdown, skill_breakdown, failure_modes


class HybridAnalystReporter:
    name = "analyst_reporter"

    def __init__(
        self,
        *,
        llm: TextLLMClient | None = None,
        params: InferenceParams | None = None,
        budget: AgentBudget | None = None,
    ) -> None:
        self._llm = llm
        self._params = params or InferenceParams(temperature=0.0, max_tokens=256)
        self._budget = budget

    def analyze(
        self,
        verified: VerifiedBatch,
        *,
        agent_mode: str,
        agent_llm: str,
    ) -> AnalysisReport:
        family_breakdown, skill_breakdown, failure_modes = compute_group_breakdowns(
            verified.tasks,
            verified.verdicts_by_model,
        )
        cell_stats = compute_cell_stats(verified.tasks, verified.verdicts_by_model)
        mcnemar_comparisons = compare_all_models_mcnemar(
            verified.tasks,
            verified.verdicts_by_model,
        )
        task_by_id = {t.task_id: t for t in verified.tasks}
        error_taxonomy: dict[str, int] = {}
        for verdicts in verified.verdicts_by_model.values():
            for v in verdicts:
                task = task_by_id.get(v.task_id)
                if task is None:
                    continue
                cat = classify_task_error(task, v)
                if cat is not None:
                    error_taxonomy[cat] = error_taxonomy.get(cat, 0) + 1
        model_cost = round(sum(s.total_cost_usd for s in verified.summaries), 6)
        confidence_intervals: dict[str, tuple[float, float]] = {}
        sample_size_warnings: list[str] = []
        model_parts: list[str] = []
        for s in verified.summaries:
            ci_lo, ci_hi = wilson_confidence_interval(s.correct, s.total)
            confidence_intervals[s.model_spec] = (ci_lo, ci_hi)
            if s.total < 20:
                sample_size_warnings.append(
                    f"{s.model_spec}: small sample n={s.total} (<20); wide CI"
                )
            model_parts.append(
                f"{s.model_spec}={s.correct}/{s.total} "
                f"({s.accuracy:.1%}, 95% CI [{ci_lo:.1%}, {ci_hi:.1%}])"
            )

        narrative = (
            f"Evaluated {len(verified.tasks)} tasks across {len(verified.summaries)} model(s): "
            f"{', '.join(model_parts)}. Total cost ${model_cost:.4f}."
        )
        if sample_size_warnings:
            narrative += f" Note: {len(sample_size_warnings)} cell(s) have n<20."
        reporter_mode = "code"
        if self._llm is not None and not (self._budget is not None and self._budget.exhausted()):
            prompt = (
                f"Run {verified.run_id}, total_tasks={len(verified.tasks)}, "
                f"models={model_parts}, families={family_breakdown}, "
                f"skills={skill_breakdown}, failures={failure_modes}, "
                f"confidence_intervals={confidence_intervals}, cost=${model_cost:.4f}."
            )
            resp = self._llm.ask_text(prompt, system=ANALYST_SYSTEM, params=self._params)
            if self._budget is not None and not resp.cached:
                self._budget.record_agent(resp.cost_usd)
            if resp.error is None and resp.text.strip() and not is_refusal_response(resp):
                cleaned = redact_text(resp.text).strip()
                if "***REDACTED***" not in cleaned:
                    narrative = cleaned
                    reporter_mode = "llm"

        agent_cost = round(self._budget.agent_spent_usd, 6) if self._budget is not None else 0.0
        total_cost = round(model_cost + agent_cost, 6)

        resolved_mode: Any = "llm" if agent_mode == "llm" else "template"
        resolved_reporter: Any = "llm" if reporter_mode == "llm" else "code"
        return AnalysisReport(
            run_id=verified.run_id,
            agent_mode=resolved_mode,
            agent_llm=agent_llm,
            total_tasks=len(verified.tasks),
            total_cost_usd=total_cost,
            agent_cost_usd=agent_cost,
            summaries=verified.summaries,
            confidence_intervals=confidence_intervals,
            sample_size_warnings=sample_size_warnings,
            cell_stats=cell_stats,
            mcnemar_comparisons=mcnemar_comparisons,
            family_breakdown=family_breakdown,
            skill_breakdown=skill_breakdown,
            failure_modes=failure_modes,
            error_taxonomy=error_taxonomy,
            narrative=narrative,
            reporter_mode=resolved_reporter,
        )
