import json
from pathlib import Path

from vtf.agents import (
    DraftQuestion,
    EconomyComparisonMetrics,
    EconomyComparisonReport,
    EconomyConfig,
    EconomyEngine,
    GeneratedVisual,
    MainAgent,
    SupervisorAgent,
    SupervisorConfig,
    TemplateAndLLMQuestionWriter,
    verify_ledger_consistency,
)
from vtf.config import RunConfig
from vtf.secrets.redact import redact_structure


class _FlawedQuestionWriter:
    name = "question_writer"

    def __init__(self, *, flaw_rate_mod: int = 2) -> None:
        self._inner = TemplateAndLLMQuestionWriter(use_cache=False)
        self._flaw_rate_mod = max(1, flaw_rate_mod)
        self._counter = 0

    def write(self, visual: GeneratedVisual) -> DraftQuestion:
        base = self._inner.write(visual)
        self._counter += 1
        if (self._counter - 1) % self._flaw_rate_mod == 0:
            return base.model_copy(
                update={
                    "question": "Which item in this visual has a smaller or ambiguous value?",
                    "question_mode": "llm",
                }
            )
        return base


def _count_bad_tasks(
    tasks_and_visuals: list[tuple[GeneratedVisual, DraftQuestion]],
) -> int:
    auditor = SupervisorAgent(config=SupervisorConfig(spot_check_rate=0.0))
    bad = 0
    for visual, draft in tasks_and_visuals:
        sv = auditor.check_question_writer([visual], [draft])
        if not sv.approved:
            bad += 1
    return bad


def run_economy_comparison_experiment(
    *,
    work_dir: Path,
    economy_config_path: Path = Path("economy.toml"),
    n_rounds: int = 5,
    tasks_per_round: int = 4,
    seed: int = 42,
    flaw_rate_mod: int = 1,
) -> EconomyComparisonReport:
    if n_rounds < 1 or tasks_per_round < 1:
        raise ValueError("n_rounds and tasks_per_round must be >= 1")

    econ_cfg = EconomyConfig.from_file(economy_config_path)
    work_dir.mkdir(parents=True, exist_ok=True)

    without_dir = work_dir / "without_economy"
    without_cfg = RunConfig(runs_dir=without_dir, cache_path=work_dir / "without_cache.sqlite")
    without_writer = _FlawedQuestionWriter(flaw_rate_mod=flaw_rate_mod)

    without_bad = 0
    without_total = 0
    for r_idx in range(n_rounds):
        round_seed = seed + r_idx * 100
        res = MainAgent(question_writer=without_writer).run(
            n=tasks_per_round,
            models=["fake:perfect"],
            seed=round_seed,
            runs_dir=without_dir,
            config=without_cfg,
            agent_mode="template",
        )
        pairs = [
            (
                GeneratedVisual(
                    generator_version=t.generator_version,
                    task_id=t.task_id,
                    family=t.family,
                    skill=t.skill,
                    difficulty=t.difficulty,
                    seed=t.seed,
                    image_path=t.image_path,
                    image_sha256=t.image_sha256,
                    image_size=t.image_size,
                    data=t.data,
                ),
                DraftQuestion(
                    task_id=t.task_id,
                    family=t.family,
                    skill=t.skill,
                    seed=t.seed,
                    template_id=f"{t.family}:{t.skill}",
                    difficulty_tag="exp",
                    question=t.question,
                    choices=t.choices,
                    answer_type=t.answer_type,
                    tolerance_mode=t.tolerance_mode,
                    tolerance=t.tolerance,
                    unit_scale=t.unit_scale,
                    data=t.data,
                ),
            )
            for t in res.tasks
        ]
        without_bad += _count_bad_tasks(pairs)
        without_total += len(res.tasks)

    with_dir = work_dir / "with_economy"
    with_cfg = RunConfig(runs_dir=with_dir, cache_path=work_dir / "with_cache.sqlite")
    shared_ledger = with_dir / "ledger.jsonl"
    economy = EconomyEngine(econ_cfg, ledger_path=shared_ledger)
    supervisor = SupervisorAgent(config=SupervisorConfig(spot_check_rate=0.25, max_retries=3))
    with_writer = _FlawedQuestionWriter(flaw_rate_mod=flaw_rate_mod)

    with_bad = 0
    with_total = 0
    last_result = None
    for r_idx in range(n_rounds):
        round_seed = seed + r_idx * 100
        res = MainAgent(
            question_writer=with_writer,
            supervisor=supervisor,
            economy=economy,
        ).run(
            n=tasks_per_round,
            models=["fake:perfect"],
            seed=round_seed,
            runs_dir=with_dir,
            config=with_cfg,
            agent_mode="template",
        )
        last_result = res
        pairs = [
            (
                GeneratedVisual(
                    generator_version=t.generator_version,
                    task_id=t.task_id,
                    family=t.family,
                    skill=t.skill,
                    difficulty=t.difficulty,
                    seed=t.seed,
                    image_path=t.image_path,
                    image_sha256=t.image_sha256,
                    image_size=t.image_size,
                    data=t.data,
                ),
                DraftQuestion(
                    task_id=t.task_id,
                    family=t.family,
                    skill=t.skill,
                    seed=t.seed,
                    template_id=f"{t.family}:{t.skill}",
                    difficulty_tag="exp",
                    question=t.question,
                    choices=t.choices,
                    answer_type=t.answer_type,
                    tolerance_mode=t.tolerance_mode,
                    tolerance=t.tolerance,
                    unit_scale=t.unit_scale,
                    data=t.data,
                ),
            )
            for t in res.tasks
        ]
        with_bad += _count_bad_tasks(pairs)
        with_total += len(res.tasks)

    ledger_ok, _ = verify_ledger_consistency(shared_ledger)
    econ_stats = economy.stats
    without_rate = round(without_bad / without_total, 4) if without_total else 0.0
    with_rate = round(with_bad / with_total, 4) if with_total else 0.0

    report = EconomyComparisonReport(
        seed=seed,
        n_tasks=with_total,
        without_economy=EconomyComparisonMetrics(
            total_tasks=without_total,
            bad_items_reaching_models=without_bad,
            bad_item_rate=without_rate,
        ),
        with_economy=EconomyComparisonMetrics(
            total_tasks=with_total,
            bad_items_reaching_models=with_bad,
            bad_item_rate=with_rate,
            suspensions_triggered=econ_stats["suspensions_triggered"],
            takeovers_triggered=econ_stats["takeovers_triggered"],
            probations_entered=econ_stats["probations_entered"],
        ),
        bad_rate_reduction=round(without_rate - with_rate, 4),
        ledger_balanced=ledger_ok,
    )

    if last_result is not None:
        updated_analysis = last_result.analysis.model_copy(
            update={"economy_comparison": report}
        )
        safe_analysis = redact_structure(updated_analysis.model_dump(mode="json"))
        last_result.analysis_path.write_text(
            json.dumps(safe_analysis, indent=2, allow_nan=False),
            encoding="utf-8",
        )

    comp_path = work_dir / "economy_comparison.json"
    safe_comp = redact_structure(report.model_dump(mode="json"))
    comp_path.write_text(json.dumps(safe_comp, indent=2, allow_nan=False), encoding="utf-8")
    return report
