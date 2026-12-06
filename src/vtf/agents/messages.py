from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from vtf.generators.difficulty import DifficultyKnobs, DifficultyPreset
from vtf.schemas import (
    AnswerType,
    GeneratedVisual,
    ModelResponse,
    Task,
    ToleranceMode,
    Verdict,
)
from vtf.stats import (
    CellStat,
    DiagnosisReport,
    McNemarResult,
    ModelDiagnosis,
    SanityCheckReport,
)

AgentMode = Literal["template", "llm", "auto"]
PipelineRole = Literal[
    "main_agent",
    "task_planner",
    "image_generator",
    "question_writer",
    "answer_key_builder",
    "model_runner",
    "verifier",
    "analyst_reporter",
]

DETERMINISTIC_ONLY_ROLES: frozenset[str] = frozenset({"answer_key_builder", "verifier"})


class PlanRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    n_tasks: int = Field(ge=1)
    base_seed: int
    families: list[str] | None = None
    skills: list[str] | None = None
    knobs: DifficultyKnobs | None = None
    preset: DifficultyPreset | None = None
    model_specs: list[str] = Field(min_length=1)
    agent_mode: AgentMode = "auto"
    agent_llm: str = ""


class PlannedItem(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    task_id: str
    family: str
    skill: str
    seed: int
    image_rel_path: str
    target_slot: int
    difficulty_preset: str | None = None


class TaskPlan(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    n_tasks: int = Field(ge=1)
    base_seed: int
    knobs: DifficultyKnobs
    items: list[PlannedItem]
    planner_mode: Literal["code", "llm"] = "code"


class VisualBatch(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    visuals: list[GeneratedVisual]


class DraftQuestion(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    task_id: str
    family: str
    skill: str
    seed: int
    template_id: str
    difficulty_tag: str
    question: str
    choices: list[str] | None = None
    answer_type: AnswerType
    tolerance_mode: ToleranceMode | None = None
    tolerance: float | None = None
    unit_scale: float = 1.0
    question_mode: Literal["template", "llm"] = "template"
    cache_hit: bool = False
    fallback_reason: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class AnswerKeyResult(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    task: Task
    solver_mode: Literal["code"] = "code"


class ModelRunSummary(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    model_spec: str
    total: int = Field(ge=0)
    correct: int = Field(ge=0)
    incorrect: int = Field(ge=0)
    refused: int = Field(ge=0)
    unparseable: int = Field(ge=0, default=0)
    error: int = Field(ge=0)
    accuracy: float = Field(ge=0.0, le=1.0)
    total_cost_usd: float = Field(ge=0.0)
    avg_latency_ms: float = Field(ge=0.0)


class EvalBatch(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    tasks: list[Task]
    responses_by_model: dict[str, list[ModelResponse]]


class VerifiedBatch(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    tasks: list[Task]
    verdicts_by_model: dict[str, list[Verdict]]
    summaries: list[ModelRunSummary]
    verifier_mode: Literal["code"] = "code"


AgentAccountStatus = Literal["active", "suspended", "probation", "escalated"]


class AgentAccountState(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    agent: str
    credits: float
    reputation: float = Field(ge=0.0, le=2.0)
    status: AgentAccountStatus = "active"
    cooldown_remaining: int = Field(ge=0, default=0)
    probation_remaining: int = Field(ge=0, default=0)
    rewards_earned: int = Field(ge=0, default=0)
    penalties_incurred: int = Field(ge=0, default=0)
    self_reports: int = Field(ge=0, default=0)
    suspensions_count: int = Field(ge=0, default=0)


class LedgerEntry(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    seq: int = Field(ge=1)
    timestamp: str
    run_id: str
    agent: str
    event_type: Literal[
        "init",
        "reward",
        "diversity_reward",
        "penalty",
        "self_report",
        "suspension",
        "takeover",
        "cooldown_tick",
        "probation_start",
        "probation_graduate",
        "supervisor_catch",
        "supervisor_missed",
        "supervisor_false_alarm",
        "escalate_human",
    ]
    delta_credits: float
    balance_after: float
    delta_reputation: float = 0.0
    reputation_after: float
    reason: str
    task_id: str | None = None
    severity: Literal["none", "low", "medium", "high", "critical"] = "none"
    self_reported: bool = False
    status_after: AgentAccountStatus = "active"


class EconomyComparisonMetrics(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    total_tasks: int = Field(ge=0)
    bad_items_reaching_models: int = Field(ge=0)
    bad_item_rate: float = Field(ge=0.0, le=1.0)
    suspensions_triggered: int = Field(ge=0, default=0)
    takeovers_triggered: int = Field(ge=0, default=0)
    probations_entered: int = Field(ge=0, default=0)


class EconomyComparisonReport(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    seed: int
    n_tasks: int = Field(ge=1)
    without_economy: EconomyComparisonMetrics
    with_economy: EconomyComparisonMetrics
    bad_rate_reduction: float
    ledger_balanced: bool


class AnalysisReport(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    run_id: str
    agent_mode: Literal["template", "llm"]
    agent_llm: str
    total_tasks: int = Field(ge=0)
    total_cost_usd: float = Field(ge=0.0)
    agent_cost_usd: float = Field(ge=0.0, default=0.0)
    summaries: list[ModelRunSummary]
    confidence_intervals: dict[str, tuple[float, float]] = Field(default_factory=dict)
    sample_size_warnings: list[str] = Field(default_factory=list)
    cell_stats: list[CellStat] = Field(default_factory=list)
    mcnemar_comparisons: list[McNemarResult] = Field(default_factory=list)
    family_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    skill_breakdown: dict[str, dict[str, float]] = Field(default_factory=dict)
    failure_modes: dict[str, int] = Field(default_factory=dict)
    error_taxonomy: dict[str, int] = Field(default_factory=dict)
    narrative: str
    reporter_mode: Literal["code", "llm"] = "code"
    economy_summary: dict[str, AgentAccountState] | None = None
    economy_comparison: EconomyComparisonReport | None = None
    sanity_report: SanityCheckReport | None = None
    model_diagnoses: list[ModelDiagnosis] = Field(default_factory=list)
    diagnosis_report: DiagnosisReport | None = None


class HandoffEvent(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    seq: int = Field(ge=1)
    timestamp: str
    run_id: str
    from_agent: str
    to_agent: str
    message_type: str
    task_id: str | None = None
    input_sha256: str
    output_sha256: str
    payload: dict[str, Any] = Field(default_factory=dict)


SupervisorAction = Literal["approve", "reject_with_reason", "pause_pipeline", "escalate_to_human"]
CheckpointStage = Literal[
    "generator",
    "question_writer",
    "key_builder",
    "model_runner",
    "verifier",
    "analyst",
]


class RejectionFinding(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    code: str
    blamed_agent: str
    severity: Literal["low", "medium", "high", "critical"]
    layer: Literal["hard_rules", "sanity", "spot_check", "llm_judgment"]
    task_id: str | None = None
    message: str


class SupervisorVerdict(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    stage: CheckpointStage
    action: SupervisorAction
    approved: bool
    findings: list[RejectionFinding] = Field(default_factory=list)
    reason: str | None = None
    blamed_agent: str | None = None
    spot_checked_task_ids: list[str] = Field(default_factory=list)
    layers_executed: list[str] = Field(default_factory=list)


__all__ = [
    "DETERMINISTIC_ONLY_ROLES",
    "AgentAccountState",
    "AgentAccountStatus",
    "AgentMode",
    "AnalysisReport",
    "AnswerKeyResult",
    "CellStat",
    "CheckpointStage",
    "DiagnosisReport",
    "DraftQuestion",
    "EconomyComparisonMetrics",
    "EconomyComparisonReport",
    "EvalBatch",
    "GeneratedVisual",
    "HandoffEvent",
    "LedgerEntry",
    "McNemarResult",
    "ModelDiagnosis",
    "ModelRunSummary",
    "PipelineRole",
    "PlanRequest",
    "PlannedItem",
    "RejectionFinding",
    "SanityCheckReport",
    "SupervisorAction",
    "SupervisorVerdict",
    "TaskPlan",
    "VerifiedBatch",
    "VisualBatch",
]
