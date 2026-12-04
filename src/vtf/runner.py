from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from vtf.config import RunConfig
from vtf.generators.bar_chart import generate_bar_chart_task
from vtf.providers.base import VisionProvider
from vtf.providers.fake import FakeProvider
from vtf.providers.registry import build
from vtf.schemas import ModelResponse, Task, Verdict, write_jsonl
from vtf.secrets.resolver import SecretResolver
from vtf.verifier import verify_task

SYSTEM_PROMPT = "Answer concisely with only the bar label."


@dataclass(frozen=True)
class ModelSummary:
    spec: str
    total: int
    correct: int
    incorrect: int
    unparseable: int
    errors: int
    accuracy: float


@dataclass(frozen=True)
class RunResult:
    run_id: str
    run_dir: Path
    tasks: list[Task]
    responses: list[ModelResponse]
    verdicts: list[Verdict]
    summaries: list[ModelSummary]


def _build_provider_for_tasks(
    spec: str,
    tasks: list[Task],
    run_dir: Path,
    *,
    config: RunConfig,
    secrets: SecretResolver,
    seed: int,
    allowed_hosts: frozenset[str] | None = None,
) -> VisionProvider:
    if spec == "fake:perfect":
        by_image = {
            (run_dir / task.image_path).resolve(): str(task.correct_answer)
            for task in tasks
        }
        return FakeProvider(
            "perfect",
            responder=lambda img_path, _q: by_image[img_path.resolve()],
        )
    if spec == "fake:random":
        rng = np.random.default_rng(seed ^ 0x9E3779B9)
        labels_by_image = {
            (run_dir / task.image_path).resolve(): [str(lbl) for lbl in task.data["labels"]]
            for task in tasks
        }

        def _random_answer(img_path: Path, _q: str) -> str:
            options = labels_by_image[img_path.resolve()]
            idx = int(rng.integers(0, len(options)))
            return options[idx]

        return FakeProvider("random", responder=_random_answer)
    return build(spec, config=config, secrets=secrets, allowed_hosts=allowed_hosts)


def _allocate_run_dir(base_runs_dir: Path, run_id: str | None) -> tuple[str, Path]:
    if run_id is not None:
        return run_id, base_runs_dir / run_id
    stem = datetime.now(UTC).strftime("run_%Y%m%d_%H%M%S_%f")
    candidate = stem
    suffix = 1
    while (base_runs_dir / candidate).exists():
        candidate = f"{stem}_{suffix}"
        suffix += 1
    return candidate, base_runs_dir / candidate


def run_benchmark(
    *,
    family: str = "bar_chart",
    n: int = 20,
    models: list[str] | None = None,
    seed: int | None = None,
    n_bars: int = 6,
    min_gap_pct: float = 5.0,
    runs_dir: Path | None = None,
    run_id: str | None = None,
    config: RunConfig | None = None,
    secrets: SecretResolver | None = None,
    allowed_hosts: frozenset[str] | None = None,
) -> RunResult:
    if family != "bar_chart":
        raise ValueError(f"Unsupported task family {family!r} in Level 1; expected 'bar_chart'")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    cfg = config or RunConfig()
    model_specs = models if models is not None else cfg.model_specs()
    if not model_specs:
        raise ValueError("No models specified; pass --models or set VTF_MODELS")

    active_seed = cfg.seed if seed is None else seed
    base_runs_dir = runs_dir or cfg.runs_dir
    effective_run_id, run_dir = _allocate_run_dir(base_runs_dir, run_id)
    images_dir = run_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[Task] = []
    for idx in range(n):
        task_id = f"bar_{idx + 1:04d}"
        rel_path = f"images/{task_id}.png"
        task = generate_bar_chart_task(
            task_id=task_id,
            seed=active_seed + idx,
            image_path=run_dir / rel_path,
            image_rel_path=rel_path,
            n_bars=n_bars,
            min_gap_pct=min_gap_pct,
        )
        tasks.append(task)

    write_jsonl(run_dir / "tasks.jsonl", list(tasks))

    resolver = secrets or SecretResolver(vault_path=cfg.vault_path, env_mode=cfg.env)
    params = cfg.inference_params()

    responses: list[ModelResponse] = []
    verdicts: list[Verdict] = []
    summaries: list[ModelSummary] = []

    for spec in model_specs:
        provider = _build_provider_for_tasks(
            spec,
            tasks,
            run_dir,
            config=cfg,
            secrets=resolver,
            seed=active_seed,
            allowed_hosts=allowed_hosts,
        )
        model_verdicts: list[Verdict] = []
        for task in tasks:
            response = provider.ask(
                run_dir / task.image_path,
                task.question,
                system=SYSTEM_PROMPT,
                params=params,
            )
            response_with_id = response.model_copy(update={"task_id": task.task_id})
            verdict = verify_task(task, response_with_id)
            responses.append(response_with_id)
            verdicts.append(verdict)
            model_verdicts.append(verdict)

        correct_count = sum(1 for v in model_verdicts if v.outcome == "correct")
        incorrect_count = sum(1 for v in model_verdicts if v.outcome == "incorrect")
        unparseable_count = sum(1 for v in model_verdicts if v.outcome == "unparseable")
        error_count = sum(1 for v in model_verdicts if v.outcome == "error")
        summaries.append(
            ModelSummary(
                spec=spec,
                total=len(model_verdicts),
                correct=correct_count,
                incorrect=incorrect_count,
                unparseable=unparseable_count,
                errors=error_count,
                accuracy=correct_count / len(model_verdicts),
            )
        )

    write_jsonl(run_dir / "responses.jsonl", list(responses))
    write_jsonl(run_dir / "verdicts.jsonl", list(verdicts))

    return RunResult(
        run_id=effective_run_id,
        run_dir=run_dir,
        tasks=tasks,
        responses=responses,
        verdicts=verdicts,
        summaries=summaries,
    )
