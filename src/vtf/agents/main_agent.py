import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vtf.agents.economy import (
    EconomyEngine,
    EconomyEscalationError,
)
from vtf.agents.events import EventLogger
from vtf.agents.llm import (
    TextLLMClient,
    build_text_llm,
    has_text_llm_key,
    validate_agent_llm_separation,
)
from vtf.agents.messages import (
    DETERMINISTIC_ONLY_ROLES,
    AgentAccountState,
    AgentMode,
    AnalysisReport,
    AnswerKeyResult,
    DraftQuestion,
    EvalBatch,
    GeneratedVisual,
    PlannedItem,
    PlanRequest,
    SupervisorVerdict,
    TaskPlan,
    VerifiedBatch,
)
from vtf.agents.protocols import (
    AnalystReporterAgent,
    AnswerKeyBuilderAgent,
    ImageGeneratorAgent,
    ModelRunnerAgent,
    QuestionWriterAgent,
    TaskPlannerAgent,
    VerifierAgent,
)
from vtf.agents.supervisor import SupervisorAgent, SupervisorConfig, SupervisorHaltError
from vtf.agents.workers import (
    AgentBudget,
    CodeAnswerKeyBuilder,
    CodeImageGenerator,
    CodeModelRunner,
    CodeTaskPlanner,
    CodeVerifier,
    HybridAnalystReporter,
    TemplateAndLLMQuestionWriter,
)
from vtf.config import RunConfig
from vtf.generators.difficulty import DifficultyKnobs, DifficultyPreset, knobs_for_preset
from vtf.providers.registry import AllowedHostsMap
from vtf.runner import _allocate_run_dir, _parse_csv_filter
from vtf.schemas import ModelResponse, Task, Verdict, write_jsonl
from vtf.secrets.redact import redact_structure
from vtf.secrets.resolver import SecretResolver
from vtf.stats import SanityCheckReport, SanityValidationError


def _align_model_items[TModelItem: (ModelResponse, Verdict)](
    *,
    by_model: dict[str, list[TModelItem]],
    model_specs: list[str],
    tasks: list[Task],
    stage_name: str,
    fill_missing_task_id: bool = False,
) -> dict[str, list[TModelItem]]:
    expected_ids = {t.task_id for t in tasks}
    aligned: dict[str, list[TModelItem]] = {}
    for spec in model_specs:
        if spec not in by_model:
            raise ValueError(f"{stage_name} omitted entries for {spec!r}")
        raw_list = by_model[spec]
        if len(raw_list) != len(tasks):
            raise ValueError(
                f"{stage_name} returned {len(raw_list)} items for {spec!r}, expected {len(tasks)}"
            )
        by_tid: dict[str, TModelItem] = {}
        for idx, item in enumerate(raw_list):
            tid = item.task_id
            if tid is None and fill_missing_task_id:
                tid = tasks[idx].task_id
                item = item.model_copy(update={"task_id": tid})
            if not tid:
                raise ValueError(f"{stage_name} item missing task_id for {spec!r}")
            if tid in by_tid:
                raise ValueError(f"Duplicate task_id {tid!r} in {stage_name} for {spec!r}")
            by_tid[tid] = item
        if set(by_tid) != expected_ids:
            raise ValueError(f"{stage_name} task_ids mismatch for {spec!r}")
        aligned[spec] = [by_tid[t.task_id] for t in tasks]
    return aligned


@dataclass(frozen=True)
class PipelineResult:
    run_id: str
    run_dir: Path
    agent_mode: str
    agent_llm: str
    plan: TaskPlan
    tasks: list[Task]
    eval_batch: EvalBatch
    verified_batch: VerifiedBatch
    analysis: AnalysisReport
    events_path: Path
    analysis_path: Path
    supervisor_verdicts: list[SupervisorVerdict] = field(default_factory=list)
    ledger_path: Path | None = None
    economy_accounts: dict[str, AgentAccountState] | None = None
    sanity_report: SanityCheckReport | None = None


class MainAgent:
    name = "main_agent"

    def __init__(
        self,
        *,
        planner: TaskPlannerAgent | None = None,
        image_generator: ImageGeneratorAgent | None = None,
        question_writer: QuestionWriterAgent | None = None,
        answer_key_builder: AnswerKeyBuilderAgent | None = None,
        model_runner: ModelRunnerAgent | None = None,
        verifier: VerifierAgent | None = None,
        analyst_reporter: AnalystReporterAgent | None = None,
        supervisor: SupervisorAgent | None = None,
        economy: EconomyEngine | None = None,
    ) -> None:
        self._planner = planner
        self._image_generator = image_generator
        self._question_writer = question_writer
        self._answer_key_builder = answer_key_builder
        self._model_runner = model_runner
        self._verifier = verifier
        self._analyst_reporter = analyst_reporter
        self._supervisor = supervisor
        self._economy = economy

    @staticmethod
    def assert_llm_takeover_allowed(role: str) -> None:
        if role in DETERMINISTIC_ONLY_ROLES:
            raise ValueError(
                f"Role {role!r} is deterministic code-only and cannot be taken over by an LLM"
            )

    def _resolve_agent_llm(
        self,
        *,
        agent_mode: AgentMode,
        agent_llm_spec: str,
        model_specs: list[str],
        config: RunConfig,
        secrets: SecretResolver,
        allowed_hosts: AllowedHostsMap | None,
    ) -> tuple[str, str, TextLLMClient | None, str | None]:
        spec = agent_llm_spec.strip()
        if agent_mode == "template":
            return "template", "", None, None

        if spec:
            validate_agent_llm_separation(spec, model_specs)

        if agent_mode == "llm":
            if not spec:
                raise ValueError("agent_mode='llm' requires agent_llm (or VTF_AGENT_LLM) to be set")
            if not has_text_llm_key(spec, config=config, secrets=secrets):
                raise ValueError(f"Missing API key for agent_llm={spec!r}")
            return "llm", spec, build_text_llm(
                spec,
                config=config,
                secrets=secrets,
                allowed_hosts=allowed_hosts,
            ), None

        if not spec:
            return "template", "", None, "agent_llm_unset"

        if not has_text_llm_key(spec, config=config, secrets=secrets):
            return "template", "", None, f"missing_key_for:{spec}"

        return "llm", spec, build_text_llm(
            spec,
            config=config,
            secrets=secrets,
            allowed_hosts=allowed_hosts,
        ), None

    def run(
        self,
        *,
        family: str = "all",
        skill: str = "all",
        difficulty: DifficultyPreset | None = None,
        knobs: DifficultyKnobs | None = None,
        n: int = 20,
        models: list[str] | None = None,
        seed: int | None = None,
        n_bars: int | None = None,
        min_gap_pct: float | None = None,
        runs_dir: Path | None = None,
        run_id: str | None = None,
        config: RunConfig | None = None,
        secrets: SecretResolver | None = None,
        allowed_hosts: AllowedHostsMap | None = None,
        use_cache: bool = True,
        cache_path: Path | None = None,
        concurrency: int | None = None,
        max_cost_usd: float | None = None,
        agent_mode: AgentMode = "auto",
        agent_llm: str | None = None,
        agent_takeover_writer: bool = True,
        agent_takeover_reporter: bool = True,
        supervisor: SupervisorAgent | None = None,
        economy: EconomyEngine | None = None,
        run_sanity_checks: bool = True,
        block_on_sanity_failure: bool = True,
        spot_check_n: int = 0,
    ) -> PipelineResult:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")

        cfg = config or RunConfig()
        model_specs = models if models is not None else cfg.model_specs()
        if not model_specs:
            raise ValueError("No models specified; pass --models or set VTF_MODELS")

        active_seed = cfg.seed if seed is None else seed
        effective_concurrency = max(1, cfg.concurrency if concurrency is None else concurrency)
        effective_max_cost = cfg.max_cost_usd if max_cost_usd is None else max_cost_usd
        effective_cache_path = cache_path or cfg.cache_path
        base_runs_dir = runs_dir or cfg.runs_dir
        effective_run_id, run_dir = _allocate_run_dir(base_runs_dir, run_id)
        (run_dir / "images").mkdir(parents=True, exist_ok=True)

        if knobs is not None:
            active_knobs = knobs
        else:
            base_knobs = (
                knobs_for_preset(difficulty) if difficulty is not None else DifficultyKnobs()
            )
            updates: dict[str, int | float] = {}
            if n_bars is not None:
                updates["n_items"] = n_bars
            if min_gap_pct is not None:
                updates["min_gap_pct"] = min_gap_pct
            active_knobs = base_knobs.model_copy(update=updates) if updates else base_knobs
            DifficultyKnobs.model_validate(active_knobs.model_dump())

        resolver = secrets or SecretResolver(vault_path=cfg.vault_path, env_mode=cfg.env)
        requested_llm = cfg.agent_llm if agent_llm is None else agent_llm
        resolved_mode, active_agent_llm, text_llm, mode_note = self._resolve_agent_llm(
            agent_mode=agent_mode,
            agent_llm_spec=requested_llm,
            model_specs=model_specs,
            config=cfg,
            secrets=resolver,
            allowed_hosts=allowed_hosts,
        )

        logger = EventLogger(run_dir / "events.jsonl", effective_run_id)
        budget = AgentBudget(effective_max_cost)
        raw_supervisor = supervisor if supervisor is not None else self._supervisor
        active_economy = economy if economy is not None else self._economy
        ledger_out_path = run_dir / "ledger.jsonl"

        active_roles_for_economy: list[str] = ["question_writer", "analyst_reporter"]
        if self._planner is not None or resolved_mode == "llm":
            active_roles_for_economy.append("task_planner")
        if raw_supervisor is not None:
            active_roles_for_economy.append("supervisor")

        if active_economy is not None:
            try:
                active_economy.start_round(
                    run_id=effective_run_id,
                    agents=active_roles_for_economy,
                )
            except EconomyEscalationError as exc:
                logger.log_handoff(
                    from_agent=self.name,
                    to_agent=self.name,
                    message_type="EconomyEscalation",
                    input_obj={"suspended": exc.suspended_agents},
                    output_obj={"error": str(exc)},
                    payload={"suspended": exc.suspended_agents},
                )
                active_economy.write_run_ledger(ledger_out_path)
                raise

        if raw_supervisor is not None and active_economy is not None:
            req_spot = active_economy.required_spot_check_rate(
                raw_supervisor._cfg.spot_check_rate
            )
            if req_spot > raw_supervisor._cfg.spot_check_rate:
                prob_cfg = SupervisorConfig(
                    max_retries=raw_supervisor._cfg.max_retries,
                    spot_check_rate=req_spot,
                    spot_check_min=raw_supervisor._cfg.spot_check_min,
                    max_error_rate=raw_supervisor._cfg.max_error_rate,
                    max_empty_rate=raw_supervisor._cfg.max_empty_rate,
                    max_unparseable_rate=raw_supervisor._cfg.max_unparseable_rate,
                    min_rate_sample=raw_supervisor._cfg.min_rate_sample,
                    max_parser_disagreement=raw_supervisor._cfg.max_parser_disagreement,
                    min_balance_sample=raw_supervisor._cfg.min_balance_sample,
                    max_balance_ratio=raw_supervisor._cfg.max_balance_ratio,
                    min_claim_sample=raw_supervisor._cfg.min_claim_sample,
                    verify_render_match=raw_supervisor._cfg.verify_render_match,
                    seed=raw_supervisor._cfg.seed,
                )
                active_supervisor: SupervisorAgent | None = SupervisorAgent(
                    config=prob_cfg,
                    llm=raw_supervisor._llm,
                    budget=raw_supervisor._budget,
                )
            else:
                active_supervisor = raw_supervisor
        else:
            active_supervisor = raw_supervisor

        supervisor_verdicts: list[SupervisorVerdict] = []

        def _log_supervisor_verdict(verdict: SupervisorVerdict, input_obj: Any) -> None:
            assert active_supervisor is not None
            supervisor_verdicts.append(verdict)
            logger.log_handoff(
                from_agent=active_supervisor.name,
                to_agent=self.name,
                message_type="SupervisorVerdict",
                input_obj=input_obj,
                output_obj=verdict,
                payload={
                    "stage": verdict.stage,
                    "action": verdict.action,
                    "approved": verdict.approved,
                    "reason": verdict.reason,
                    "blamed_agent": verdict.blamed_agent,
                    "finding_count": len(verdict.findings),
                    "spot_checked_task_ids": verdict.spot_checked_task_ids,
                },
            )

        def _persist_economy_on_halt() -> None:
            if active_economy is not None:
                active_economy.write_run_ledger(ledger_out_path)

        planner_suspended = active_economy is not None and active_economy.is_suspended(
            "task_planner"
        )
        writer_suspended = active_economy is not None and active_economy.is_suspended(
            "question_writer"
        )
        reporter_suspended = active_economy is not None and active_economy.is_suspended(
            "analyst_reporter"
        )

        if planner_suspended and active_economy is not None:
            active_economy.record_takeover(
                "task_planner",
                fallback_strategy="code_task_planner",
                run_id=effective_run_id,
            )
            planner: TaskPlannerAgent = CodeTaskPlanner()
        else:
            planner = self._planner or CodeTaskPlanner()

        image_generator: ImageGeneratorAgent = self._image_generator or CodeImageGenerator()
        writer_llm = text_llm if (resolved_mode == "llm" and agent_takeover_writer) else None
        reporter_llm = text_llm if (resolved_mode == "llm" and agent_takeover_reporter) else None

        template_fallback_writer = TemplateAndLLMQuestionWriter()
        if writer_suspended and active_economy is not None:
            active_economy.record_takeover(
                "question_writer",
                fallback_strategy="deterministic_template",
                run_id=effective_run_id,
            )
            question_writer: QuestionWriterAgent = template_fallback_writer
        else:
            question_writer = (
                self._question_writer
                or TemplateAndLLMQuestionWriter(
                    llm=writer_llm,
                    cache_path=effective_cache_path,
                    use_cache=use_cache,
                    budget=budget,
                )
            )
        answer_key_builder: AnswerKeyBuilderAgent = (
            self._answer_key_builder or CodeAnswerKeyBuilder()
        )
        model_runner: ModelRunnerAgent = self._model_runner or CodeModelRunner(
            secrets=resolver,
            allowed_hosts=allowed_hosts,
            cache_path=effective_cache_path,
            seed=active_seed,
        )
        verifier: VerifierAgent = self._verifier or CodeVerifier()
        if reporter_suspended and active_economy is not None:
            active_economy.record_takeover(
                "analyst_reporter",
                fallback_strategy="deterministic_ci_report",
                run_id=effective_run_id,
            )
            analyst_reporter: AnalystReporterAgent = HybridAnalystReporter(
                llm=None,
                budget=budget,
            )
        else:
            analyst_reporter = (
                self._analyst_reporter or HybridAnalystReporter(llm=reporter_llm, budget=budget)
            )

        plan_request = PlanRequest(
            run_id=effective_run_id,
            n_tasks=n,
            base_seed=active_seed,
            families=_parse_csv_filter(family),
            skills=_parse_csv_filter(skill),
            knobs=active_knobs,
            preset=difficulty,
            model_specs=model_specs,
            agent_mode=resolved_mode,  # type: ignore[arg-type]
            agent_llm=active_agent_llm,
        )
        if mode_note is not None:
            logger.log_handoff(
                from_agent=self.name,
                to_agent=self.name,
                message_type="AgentModeResolved",
                input_obj={"requested_mode": agent_mode, "requested_llm": requested_llm},
                output_obj={"resolved_mode": resolved_mode, "reason": mode_note},
                payload={"resolved_mode": resolved_mode, "reason": mode_note},
            )

        plan = planner.plan(plan_request)
        if not plan.items:
            raise ValueError("TaskPlanner returned an empty TaskPlan")
        item_by_id: dict[str, PlannedItem] = {}
        for item in plan.items:
            if item.task_id in item_by_id:
                raise ValueError(f"Duplicate task_id in TaskPlan: {item.task_id!r}")
            item_by_id[item.task_id] = item

        logger.log_handoff(
            from_agent=self.name,
            to_agent=planner.name,
            message_type="TaskPlan",
            input_obj=plan_request,
            output_obj=plan,
            payload={
                "n_tasks": len(plan.items),
                "planner_mode": plan.planner_mode,
                "knobs": plan.knobs.model_dump(mode="json"),
            },
        )
        for item in plan.items:
            logger.log_handoff(
                from_agent=self.name,
                to_agent=planner.name,
                message_type="PlannedItem",
                task_id=item.task_id,
                input_obj=plan_request,
                output_obj=item,
                payload={"item": item.model_dump(mode="json")},
            )

        if active_economy is not None and not planner_suspended:
            active_economy.reward_pass(
                "task_planner",
                run_id=effective_run_id,
                reason="valid_task_plan",
            )

        def _generate_and_verify_visuals() -> list[GeneratedVisual]:
            gen_attempt = 0
            while True:
                raw_visuals = image_generator.generate(plan, run_dir=run_dir)
                visual_by_id: dict[str, GeneratedVisual] = {}
                for v in raw_visuals:
                    if v.task_id in visual_by_id:
                        raise ValueError(f"Duplicate task_id in GeneratedVisuals: {v.task_id!r}")
                    visual_by_id[v.task_id] = v
                if set(visual_by_id) != set(item_by_id):
                    raise ValueError("ImageGenerator output task_ids do not match TaskPlan items")
                ordered_visuals = [visual_by_id[item.task_id] for item in plan.items]

                for vis in ordered_visuals:
                    src_item = item_by_id[vis.task_id]
                    logger.log_handoff(
                        from_agent=planner.name,
                        to_agent=image_generator.name,
                        message_type="GeneratedVisual",
                        task_id=vis.task_id,
                        input_obj=src_item,
                        output_obj=vis,
                        payload={
                            "image_path": vis.image_path,
                            "image_sha256": vis.image_sha256,
                            "family": vis.family,
                            "skill": vis.skill,
                            "seed": vis.seed,
                            "difficulty": vis.difficulty,
                        },
                    )
                if active_supervisor is None:
                    return ordered_visuals
                gen_sv = active_supervisor.check_generator(
                    plan,
                    ordered_visuals,
                    run_dir=run_dir,
                    retry_count=gen_attempt,
                )
                _log_supervisor_verdict(gen_sv, ordered_visuals)
                if gen_sv.approved:
                    return ordered_visuals
                if gen_sv.action in {"pause_pipeline", "escalate_to_human"}:
                    _persist_economy_on_halt()
                    raise SupervisorHaltError(gen_sv)
                gen_attempt += 1

        def _draft_questions_for_visuals(cur_visuals: list[GeneratedVisual]) -> list[DraftQuestion]:
            result_drafts: list[DraftQuestion] = []
            for vis in cur_visuals:
                active_writer = (
                    template_fallback_writer
                    if (
                        active_economy is not None
                        and active_economy.is_suspended("question_writer")
                    )
                    else question_writer
                )
                d_item = active_writer.write(vis)
                if (
                    active_economy is not None
                    and d_item.fallback_reason is not None
                    and resolved_mode == "llm"
                    and not active_economy.is_suspended("question_writer")
                ):
                    active_economy.penalize(
                        "question_writer",
                        severity="low",
                        reason=f"self_reported:{d_item.fallback_reason}",
                        run_id=effective_run_id,
                        task_id=vis.task_id,
                        self_reported=True,
                    )
                logger.log_handoff(
                    from_agent=image_generator.name,
                    to_agent=active_writer.name,
                    message_type="DraftQuestion",
                    task_id=vis.task_id,
                    input_obj=vis,
                    output_obj=d_item,
                    payload={
                        "template_id": d_item.template_id,
                        "question_mode": d_item.question_mode,
                        "cache_hit": d_item.cache_hit,
                        "fallback_reason": d_item.fallback_reason,
                        "question": d_item.question,
                    },
                )
                result_drafts.append(d_item)
            return result_drafts

        visuals = _generate_and_verify_visuals()
        drafts: list[DraftQuestion] = _draft_questions_for_visuals(visuals)

        if active_supervisor is not None:
            qw_attempt = 0
            upstream_rechecks = 0
            while True:
                qw_sv = active_supervisor.check_question_writer(
                    visuals,
                    drafts,
                    model_specs=model_specs,
                    retry_count=qw_attempt,
                    budget=budget,
                )
                _log_supervisor_verdict(qw_sv, drafts)
                if qw_sv.approved:
                    if active_economy is not None and not active_economy.is_suspended(
                        "question_writer"
                    ):
                        active_economy.reward_pass(
                            "question_writer",
                            run_id=effective_run_id,
                            reason="passed_supervisor_question_check",
                        )
                    break

                if qw_sv.blamed_agent == "image_generator":
                    if (
                        upstream_rechecks < active_supervisor._cfg.max_retries
                        and qw_sv.action == "reject_with_reason"
                    ):
                        upstream_rechecks += 1
                        logger.log_handoff(
                            from_agent=self.name,
                            to_agent=image_generator.name,
                            message_type="UpstreamRecheck",
                            input_obj={"reason": qw_sv.reason},
                            output_obj={"attempt": upstream_rechecks},
                            payload={"reason": qw_sv.reason, "attempt": upstream_rechecks},
                        )
                        visuals = _generate_and_verify_visuals()
                        drafts = _draft_questions_for_visuals(visuals)
                        continue
                    _persist_economy_on_halt()
                    raise SupervisorHaltError(qw_sv.model_copy(update={"action": "pause_pipeline"}))

                if active_economy is not None:
                    try:
                        for finding in qw_sv.findings:
                            active_economy.penalize(
                                finding.blamed_agent,
                                severity=finding.severity,
                                reason=finding.code,
                                run_id=effective_run_id,
                                task_id=finding.task_id,
                            )
                    except EconomyEscalationError as esc_exc:
                        logger.log_handoff(
                            from_agent=self.name,
                            to_agent=self.name,
                            message_type="EconomyEscalation",
                            input_obj={"suspended": esc_exc.suspended_agents},
                            output_obj={"error": str(esc_exc)},
                            payload={"suspended": esc_exc.suspended_agents},
                        )
                        _persist_economy_on_halt()
                        raise

                qw_suspended_now = (
                    active_economy is not None and active_economy.is_suspended("question_writer")
                )
                if qw_sv.action in {"pause_pipeline", "escalate_to_human"} and not qw_suspended_now:
                    _persist_economy_on_halt()
                    raise SupervisorHaltError(qw_sv)

                if qw_suspended_now and active_economy is not None:
                    active_economy.record_takeover(
                        "question_writer",
                        fallback_strategy="deterministic_template",
                        run_id=effective_run_id,
                    )

                bad_ids = {f.task_id for f in qw_sv.findings if f.task_id is not None}
                updated_drafts: list[DraftQuestion] = []
                for _idx, (visual, current_draft) in enumerate(zip(visuals, drafts, strict=True)):
                    if bad_ids and visual.task_id not in bad_ids:
                        updated_drafts.append(current_draft)
                        continue
                    if qw_suspended_now:
                        new_draft = template_fallback_writer.write_template_only(
                            visual,
                            fallback_reason=f"takeover:{qw_sv.reason}",
                        )
                    elif (
                        current_draft.question_mode == "llm"
                        and hasattr(question_writer, "write_template_only")
                    ):
                        new_draft = question_writer.write_template_only(
                            visual,
                            fallback_reason=qw_sv.reason,
                        )
                    else:
                        new_draft = question_writer.write(visual)
                    logger.log_handoff(
                        from_agent=self.name,
                        to_agent=question_writer.name,
                        message_type="DraftQuestion",
                        task_id=visual.task_id,
                        input_obj=visual,
                        output_obj=new_draft,
                        payload={
                            "template_id": new_draft.template_id,
                            "question_mode": new_draft.question_mode,
                            "cache_hit": new_draft.cache_hit,
                            "fallback_reason": new_draft.fallback_reason,
                            "question": new_draft.question,
                        },
                    )
                    updated_drafts.append(new_draft)
                drafts = updated_drafts
                qw_attempt += 1

        def _build_all_tasks(cur_drafts: list[DraftQuestion]) -> list[Task]:
            built: list[Task] = []
            for idx, (visual, draft) in enumerate(zip(visuals, cur_drafts, strict=True)):
                ak_result: AnswerKeyResult
                try:
                    ak_result = answer_key_builder.build(visual, draft)
                except ValueError as exc:
                    if draft.question_mode != "llm":
                        raise
                    logger.log_handoff(
                        from_agent=answer_key_builder.name,
                        to_agent=self.name,
                        message_type="ConflictDetected",
                        task_id=visual.task_id,
                        input_obj=draft,
                        output_obj={"error": str(exc), "resolution": "fallback_to_template"},
                        payload={"error": str(exc), "resolution": "fallback_to_template"},
                    )
                    draft = template_fallback_writer.write_template_only(
                        visual,
                        fallback_reason="answer_leakage",
                    )
                    cur_drafts[idx] = draft
                    logger.log_handoff(
                        from_agent=self.name,
                        to_agent=question_writer.name,
                        message_type="DraftQuestion",
                        task_id=visual.task_id,
                        input_obj=visual,
                        output_obj=draft,
                        payload={
                            "template_id": draft.template_id,
                            "question_mode": draft.question_mode,
                            "cache_hit": False,
                            "fallback_reason": draft.fallback_reason,
                            "question": draft.question,
                        },
                    )
                    ak_result = answer_key_builder.build(visual, draft)

                if ak_result.solver_mode != "code":
                    raise ValueError("AnswerKeyBuilder must run in deterministic code mode")

                logger.log_handoff(
                    from_agent=question_writer.name,
                    to_agent=answer_key_builder.name,
                    message_type="AnswerKeyResult",
                    task_id=visual.task_id,
                    input_obj=draft,
                    output_obj=ak_result,
                    payload={
                        "solver_mode": ak_result.solver_mode,
                        "answer_type": ak_result.task.answer_type,
                        "correct_answer": ak_result.task.correct_answer,
                    },
                )
                built.append(ak_result.task)
            return built

        ak_attempt = 0
        while True:
            tasks = _build_all_tasks(drafts)
            if active_supervisor is None:
                break
            ak_sv = active_supervisor.check_key_builder(
                visuals,
                drafts,
                tasks,
                retry_count=ak_attempt,
            )
            _log_supervisor_verdict(ak_sv, tasks)
            if ak_sv.approved:
                break
            if ak_sv.action in {"pause_pipeline", "escalate_to_human"}:
                if active_economy is not None and ak_sv.blamed_agent:
                    for finding in ak_sv.findings:
                        active_economy.penalize(
                            finding.blamed_agent,
                            severity=finding.severity,
                            reason=finding.code,
                            run_id=effective_run_id,
                            task_id=finding.task_id,
                        )
                _persist_economy_on_halt()
                raise SupervisorHaltError(ak_sv)
            if ak_sv.blamed_agent == "question_writer":
                if active_economy is not None:
                    for finding in ak_sv.findings:
                        active_economy.penalize(
                            "question_writer",
                            severity=finding.severity,
                            reason=finding.code,
                            run_id=effective_run_id,
                            task_id=finding.task_id,
                        )
                bad_q_ids = {f.task_id for f in ak_sv.findings if f.task_id is not None}
                for q_i, vis in enumerate(visuals):
                    if not bad_q_ids or vis.task_id in bad_q_ids:
                        drafts[q_i] = template_fallback_writer.write_template_only(
                            vis,
                            fallback_reason=ak_sv.reason,
                        )
            ak_attempt += 1

        if active_economy is not None and not writer_suspended:
            active_economy.reward_diversity(
                "question_writer",
                tasks=tasks,
                knobs=active_knobs,
                preset=difficulty,
                run_id=effective_run_id,
            )

        write_jsonl(run_dir / "tasks.jsonl", list(tasks))

        eval_batch = model_runner.evaluate(
            run_id=effective_run_id,
            tasks=tasks,
            model_specs=model_specs,
            run_dir=run_dir,
            config=cfg,
            use_cache=use_cache,
            concurrency=effective_concurrency,
            max_cost_usd=budget.remaining_usd(),
        )
        aligned_responses = _align_model_items(
            by_model=eval_batch.responses_by_model,
            model_specs=model_specs,
            tasks=tasks,
            stage_name="EvalBatch",
            fill_missing_task_id=True,
        )

        eval_batch = eval_batch.model_copy(update={"responses_by_model": aligned_responses})
        if active_supervisor is not None:
            uniform_settings = cfg.inference_params().model_dump()
            settings_by_model = {spec: uniform_settings for spec in model_specs}
            mr_sv = active_supervisor.check_model_runner(
                tasks,
                eval_batch,
                expected_models=model_specs,
                settings_by_model=settings_by_model,
            )
            _log_supervisor_verdict(mr_sv, eval_batch)
            if not mr_sv.approved:
                _persist_economy_on_halt()
                raise SupervisorHaltError(mr_sv)

        logger.log_handoff(
            from_agent=answer_key_builder.name,
            to_agent=model_runner.name,
            message_type="EvalBatch",
            input_obj=[t.task_id for t in tasks],
            output_obj=eval_batch,
            payload={"models": model_specs, "task_count": len(tasks)},
        )

        responses_flat: list[ModelResponse] = []
        for spec in model_specs:
            model_resps = aligned_responses[spec]
            responses_flat.extend(model_resps)
            for resp in model_resps:
                if not resp.cached:
                    budget.record_model(resp.cost_usd)
        write_jsonl(run_dir / "responses.jsonl", list(responses_flat))

        for t_idx, task in enumerate(tasks):
            per_task_resps = {
                spec: aligned_responses[spec][t_idx]
                for spec in model_specs
            }
            logger.log_handoff(
                from_agent=answer_key_builder.name,
                to_agent=model_runner.name,
                message_type="TaskResponses",
                task_id=task.task_id,
                input_obj=task,
                output_obj=per_task_resps,
                payload={
                    "models": {
                        spec: {
                            "text": resp.text,
                            "error": resp.error,
                            "cached": resp.cached,
                        }
                        for spec, resp in per_task_resps.items()
                    }
                },
            )

        ver_attempt = 0
        while True:
            verified_batch = verifier.verify(eval_batch)
            if verified_batch.verifier_mode != "code":
                raise ValueError("Verifier must run in deterministic code mode")

            aligned_verdicts = _align_model_items(
                by_model=verified_batch.verdicts_by_model,
                model_specs=model_specs,
                tasks=tasks,
                stage_name="VerifiedBatch",
            )
            verified_batch = verified_batch.model_copy(
                update={"verdicts_by_model": aligned_verdicts}
            )
            if active_supervisor is None:
                break
            ver_sv = active_supervisor.check_verifier(
                eval_batch,
                verified_batch,
                retry_count=ver_attempt,
            )
            _log_supervisor_verdict(ver_sv, verified_batch)
            if ver_sv.approved:
                break
            if ver_sv.action in {"pause_pipeline", "escalate_to_human"}:
                _persist_economy_on_halt()
                raise SupervisorHaltError(ver_sv)
            ver_attempt += 1

        verdicts_flat: list[Verdict] = []
        for spec in model_specs:
            verdicts_flat.extend(aligned_verdicts[spec])
        write_jsonl(run_dir / "verdicts.jsonl", list(verdicts_flat))

        for t_idx, task in enumerate(tasks):
            per_task_resps = {spec: aligned_responses[spec][t_idx] for spec in model_specs}
            per_task_verdicts = {spec: aligned_verdicts[spec][t_idx] for spec in model_specs}
            logger.log_handoff(
                from_agent=model_runner.name,
                to_agent=verifier.name,
                message_type="TaskVerdicts",
                task_id=task.task_id,
                input_obj=per_task_resps,
                output_obj=per_task_verdicts,
                payload={
                    "verifier_mode": verified_batch.verifier_mode,
                    "verdicts": {
                        spec: {"outcome": v.outcome, "correct": v.correct}
                        for spec, v in per_task_verdicts.items()
                    },
                },
            )

        logger.log_handoff(
            from_agent=model_runner.name,
            to_agent=verifier.name,
            message_type="VerifiedBatch",
            input_obj=eval_batch,
            output_obj=verified_batch,
            payload={
                "verifier_mode": verified_batch.verifier_mode,
                "summaries": [s.model_dump(mode="json") for s in verified_batch.summaries],
            },
        )

        an_attempt = 0
        while True:
            analysis = analyst_reporter.analyze(
                verified_batch,
                agent_mode=resolved_mode,
                agent_llm=active_agent_llm,
            )
            if active_supervisor is None:
                break
            an_sv = active_supervisor.check_analyst(
                verified_batch,
                analysis,
                retry_count=an_attempt,
            )
            _log_supervisor_verdict(an_sv, analysis)
            if an_sv.approved:
                if active_economy is not None and not reporter_suspended:
                    active_economy.reward_pass(
                        "analyst_reporter",
                        run_id=effective_run_id,
                        reason="passed_supervisor_analyst_check",
                    )
                break

            if active_economy is not None:
                try:
                    for finding in an_sv.findings:
                        active_economy.penalize(
                            finding.blamed_agent,
                            severity=finding.severity,
                            reason=finding.code,
                            run_id=effective_run_id,
                            task_id=finding.task_id,
                        )
                except EconomyEscalationError as esc_exc:
                    logger.log_handoff(
                        from_agent=self.name,
                        to_agent=self.name,
                        message_type="EconomyEscalation",
                        input_obj={"suspended": esc_exc.suspended_agents},
                        output_obj={"error": str(esc_exc)},
                        payload={"suspended": esc_exc.suspended_agents},
                    )
                    _persist_economy_on_halt()
                    raise

            rep_suspended_now = (
                active_economy is not None and active_economy.is_suspended("analyst_reporter")
            )
            if an_sv.action in {"pause_pipeline", "escalate_to_human"} and not rep_suspended_now:
                _persist_economy_on_halt()
                raise SupervisorHaltError(an_sv)

            if (analysis.reporter_mode == "llm" or rep_suspended_now) and isinstance(
                analyst_reporter, HybridAnalystReporter
            ):
                if rep_suspended_now and active_economy is not None:
                    active_economy.record_takeover(
                        "analyst_reporter",
                        fallback_strategy="deterministic_ci_report",
                        run_id=effective_run_id,
                    )
                analysis = HybridAnalystReporter(llm=None, budget=budget).analyze(
                    verified_batch,
                    agent_mode=resolved_mode,
                    agent_llm=active_agent_llm,
                )
                an_sv2 = active_supervisor.check_analyst(
                    verified_batch,
                    analysis,
                    retry_count=an_attempt + 1,
                )
                _log_supervisor_verdict(an_sv2, analysis)
                if an_sv2.approved:
                    break
                _persist_economy_on_halt()
                raise SupervisorHaltError(an_sv2)
            an_attempt += 1

        saved_ledger_path: Path | None = None
        final_accounts: dict[str, AgentAccountState] | None = None
        if active_economy is not None:
            active_economy.finish_round(run_id=effective_run_id)
            final_accounts = active_economy.snapshot_accounts()
            active_economy.write_run_ledger(ledger_out_path)
            saved_ledger_path = ledger_out_path
            analysis = analysis.model_copy(update={"economy_summary": final_accounts})

        from vtf.validation.diagnosis import diagnose_models

        model_diagnoses = diagnose_models(tasks, aligned_verdicts)
        analysis = analysis.model_copy(update={"model_diagnoses": model_diagnoses})

        sanity_report: SanityCheckReport | None = None
        if run_sanity_checks:
            from vtf.validation.baselines import validate_task_batch

            sanity_report = validate_task_batch(
                tasks,
                run_id=effective_run_id,
                verdicts_by_model=aligned_verdicts,
                seed=active_seed,
                spot_check_dir=run_dir if spot_check_n > 0 else None,
                spot_check_n=spot_check_n,
                block_on_failure=False,
            )
            sanity_path = run_dir / "sanity_report.json"
            sanity_path.write_text(
                json.dumps(
                    redact_structure(sanity_report.model_dump(mode="json")),
                    indent=2,
                    allow_nan=False,
                ),
                encoding="utf-8",
            )
            logger.log_handoff(
                from_agent=verifier.name,
                to_agent=self.name,
                message_type="SanityCheck",
                input_obj={"n_tasks": len(tasks)},
                output_obj=sanity_report,
                payload={
                    "valid": sanity_report.valid,
                    "blocked_report": sanity_report.blocked_report,
                    "failing_components": sanity_report.failing_components,
                },
            )
            analysis = analysis.model_copy(update={"sanity_report": sanity_report})
            if block_on_sanity_failure and not sanity_report.valid:
                _persist_economy_on_halt()
                raise SanityValidationError(sanity_report)

        logger.log_handoff(
            from_agent=verifier.name,
            to_agent=analyst_reporter.name,
            message_type="AnalysisReport",
            input_obj=verified_batch,
            output_obj=analysis,
            payload={
                "reporter_mode": analysis.reporter_mode,
                "total_cost_usd": analysis.total_cost_usd,
            },
        )
        final_summary: dict[str, Any] = {
            "run_id": effective_run_id,
            "tasks": len(tasks),
            "agent_mode": resolved_mode,
        }
        logger.log_handoff(
            from_agent=analyst_reporter.name,
            to_agent=self.name,
            message_type="PipelineComplete",
            input_obj=analysis,
            output_obj=final_summary,
            payload=final_summary,
        )

        analysis_path = run_dir / "analysis.json"
        safe_analysis = redact_structure(analysis.model_dump(mode="json"))
        analysis_path.write_text(
            json.dumps(safe_analysis, indent=2, allow_nan=False),
            encoding="utf-8",
        )

        from datetime import UTC, datetime

        from vtf.reporting import RunMeta, build_run_report, save_run_meta

        artifacts_list = [
            "tasks.jsonl",
            "responses.jsonl",
            "verdicts.jsonl",
            "events.jsonl",
            "analysis.json",
            "run_meta.json",
            "report.html",
        ]
        if sanity_report is not None:
            artifacts_list.append("sanity_report.json")
        if saved_ledger_path is not None:
            artifacts_list.append("ledger.jsonl")

        save_run_meta(
            run_dir,
            RunMeta(
                run_id=effective_run_id,
                run_kind="pipeline",
                created_at=datetime.now(UTC).isoformat(),
                seed=active_seed,
                n_tasks=len(tasks),
                models=list(model_specs),
                families=_parse_csv_filter(family),
                skills=_parse_csv_filter(skill),
                difficulty_preset=difficulty,
                knobs=active_knobs.model_dump(mode="json"),
                agent_mode=resolved_mode,
                economy_enabled=(active_economy is not None),
                artifacts=artifacts_list,
            ),
        )
        build_run_report(run_dir)

        return PipelineResult(
            run_id=effective_run_id,
            run_dir=run_dir,
            agent_mode=resolved_mode,
            agent_llm=active_agent_llm,
            plan=plan,
            tasks=tasks,
            eval_batch=eval_batch,
            verified_batch=verified_batch,
            analysis=analysis,
            events_path=logger.path,
            analysis_path=analysis_path,
            supervisor_verdicts=supervisor_verdicts,
            ledger_path=saved_ledger_path,
            economy_accounts=final_accounts,
            sanity_report=sanity_report,
        )
