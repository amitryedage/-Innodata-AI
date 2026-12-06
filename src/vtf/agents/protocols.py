from pathlib import Path
from typing import Protocol

from vtf.agents.messages import (
    AnalysisReport,
    AnswerKeyResult,
    DraftQuestion,
    EvalBatch,
    GeneratedVisual,
    PlanRequest,
    TaskPlan,
    VerifiedBatch,
)
from vtf.config import RunConfig
from vtf.schemas import Task


class TaskPlannerAgent(Protocol):
    name: str

    def plan(self, request: PlanRequest) -> TaskPlan: ...


class ImageGeneratorAgent(Protocol):
    name: str

    def generate(self, plan: TaskPlan, *, run_dir: Path) -> list[GeneratedVisual]: ...


class QuestionWriterAgent(Protocol):
    name: str

    def write(self, visual: GeneratedVisual) -> DraftQuestion: ...


class AnswerKeyBuilderAgent(Protocol):
    name: str

    def build(self, visual: GeneratedVisual, draft: DraftQuestion) -> AnswerKeyResult: ...


class ModelRunnerAgent(Protocol):
    name: str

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
    ) -> EvalBatch: ...


class VerifierAgent(Protocol):
    name: str

    def verify(self, eval_batch: EvalBatch) -> VerifiedBatch: ...


class AnalystReporterAgent(Protocol):
    name: str

    def analyze(
        self,
        verified: VerifiedBatch,
        *,
        agent_mode: str,
        agent_llm: str,
    ) -> AnalysisReport: ...
