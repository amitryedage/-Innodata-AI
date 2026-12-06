import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from vtf.cache import ResponseCache, build_cache_key
from vtf.config import RunConfig
from vtf.generators.difficulty import DifficultyKnobs, DifficultyPreset, knobs_for_preset
from vtf.generators.registry import generate_task_batch
from vtf.providers.base import VisionProvider
from vtf.providers.fake import FakeProvider
from vtf.providers.registry import AllowedHostsMap, build
from vtf.schemas import ModelResponse, Task, Verdict, write_jsonl
from vtf.secrets.resolver import SecretResolver
from vtf.secrets.vault import VaultError
from vtf.verifier import verify_task

SYSTEM_PROMPT = "Answer concisely with only the final answer."


@dataclass(frozen=True)
class ModelSummary:
    spec: str
    total: int
    correct: int
    incorrect: int
    refused: int
    unparseable: int
    errors: int
    accuracy: float
    input_tokens: int
    output_tokens: int
    total_cost_usd: float
    cache_hits: int


@dataclass(frozen=True)
class RunResult:
    run_id: str
    run_dir: Path
    tasks: list[Task]
    responses: list[ModelResponse]
    verdicts: list[Verdict]
    summaries: list[ModelSummary]


def _split_spec(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"Expected 'provider:model_id', got {spec!r}")
    provider, model_id = spec.split(":", 1)
    if not provider or not model_id:
        raise ValueError(f"Expected non-empty 'provider:model_id', got {spec!r}")
    return provider, model_id


def _build_provider_for_tasks(
    spec: str,
    tasks: list[Task],
    run_dir: Path,
    *,
    config: RunConfig,
    secrets: SecretResolver,
    seed: int,
    allowed_hosts: AllowedHostsMap | None = None,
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
        rng_lock = threading.Lock()
        task_by_image = {(run_dir / task.image_path).resolve(): task for task in tasks}

        def _random_answer(img_path: Path, _q: str) -> str:
            task = task_by_image[img_path.resolve()]
            with rng_lock:
                if task.answer_type == "boolean":
                    return "True" if int(rng.integers(0, 2)) == 1 else "False"
                if task.choices:
                    return str(task.choices[int(rng.integers(0, len(task.choices)))])
                cand_labels = task.data.get("candidate_labels") or task.data.get("labels")
                if task.answer_type == "label" and isinstance(cand_labels, list) and cand_labels:
                    return str(cand_labels[int(rng.integers(0, len(cand_labels)))])
                if task.skill == "count":
                    return str(int(rng.integers(0, max(2, len(task.data.get("values", [])) + 1))))
                return str(int(rng.integers(10, 101)))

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


def _parse_csv_filter(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    norm = raw.strip()
    if not norm or norm.lower() == "all":
        return None
    parts = [part.strip() for part in norm.split(",") if part.strip()]
    if not parts:
        raise ValueError(f"Invalid empty filter: {raw!r}")
    return parts


def evaluate_tasks(
    *,
    tasks: list[Task],
    model_specs: list[str],
    run_dir: Path,
    seed: int,
    config: RunConfig | None = None,
    secrets: SecretResolver | None = None,
    allowed_hosts: AllowedHostsMap | None = None,
    use_cache: bool = True,
    cache_path: Path | None = None,
    concurrency: int | None = None,
    max_cost_usd: float | None = None,
) -> dict[str, list[ModelResponse]]:
    if not model_specs:
        raise ValueError("No models specified; pass --models or set VTF_MODELS")

    cfg = config or RunConfig()
    effective_concurrency = max(1, cfg.concurrency if concurrency is None else concurrency)
    effective_max_cost = cfg.max_cost_usd if max_cost_usd is None else max_cost_usd

    resolver = secrets or SecretResolver(vault_path=cfg.vault_path, env_mode=cfg.env)
    params = cfg.inference_params()
    cache = ResponseCache(cache_path or cfg.cache_path) if use_cache else None

    spend_lock = threading.Lock()
    budget_gate_lock = threading.Lock()
    cumulative_spend_usd = 0.0

    providers_by_spec: list[tuple[str, str, str, VisionProvider]] = []
    seen_real_providers: set[str] = set()
    for spec in model_specs:
        provider_name, model_id = _split_spec(spec)
        if provider_name != "fake" and provider_name not in seen_real_providers:
            seen_real_providers.add(provider_name)
            with suppress(PermissionError, VaultError):
                resolver.resolve(provider_name)
        provider = _build_provider_for_tasks(
            spec,
            tasks,
            run_dir,
            config=cfg,
            secrets=resolver,
            seed=seed,
            allowed_hosts=allowed_hosts,
        )
        providers_by_spec.append((spec, provider_name, model_id, provider))

    def _evaluate_one(
        provider_name: str,
        model_id: str,
        provider: VisionProvider,
        task: Task,
    ) -> ModelResponse:
        nonlocal cumulative_spend_usd
        is_fake = provider_name == "fake"
        endpoint_url = str(getattr(provider, "base_url", ""))
        cache_key = (
            build_cache_key(
                provider=provider_name,
                model_id=model_id,
                base_url=endpoint_url,
                image_sha256=task.image_sha256,
                system_prompt=SYSTEM_PROMPT,
                question=task.question,
                params=params,
            )
            if cache is not None and not is_fake
            else None
        )

        if cache is not None and cache_key is not None:
            cached_resp = cache.get(cache_key)
            if cached_resp is not None:
                return cached_resp.model_copy(update={"task_id": task.task_id})

        def _invoke_and_record() -> ModelResponse:
            nonlocal cumulative_spend_usd
            if effective_max_cost is not None and not is_fake:
                with spend_lock:
                    if cumulative_spend_usd >= effective_max_cost:
                        return ModelResponse(
                            task_id=task.task_id,
                            provider=provider_name,
                            model_id=model_id,
                            text="",
                            latency_ms=0.0,
                            error=f"Max cost limit ${effective_max_cost:.4f} reached",
                        )
            raw_resp = provider.ask(
                run_dir / task.image_path,
                task.question,
                system=SYSTEM_PROMPT,
                params=params,
            )
            resp = raw_resp.model_copy(update={"task_id": task.task_id})
            if resp.cost_usd is not None and not resp.cached:
                with spend_lock:
                    cumulative_spend_usd += resp.cost_usd
            return resp

        if effective_max_cost is not None and not is_fake:
            with budget_gate_lock:
                resp = _invoke_and_record()
        else:
            resp = _invoke_and_record()

        if cache is not None and cache_key is not None:
            cache.put(cache_key, resp)
        return resp

    work_items: list[tuple[int, int, str, str, str, VisionProvider, Task]] = []
    for m_idx, (spec, provider_name, model_id, provider) in enumerate(providers_by_spec):
        for t_idx, task in enumerate(tasks):
            work_items.append((m_idx, t_idx, spec, provider_name, model_id, provider, task))

    results_matrix: dict[tuple[int, int], ModelResponse] = {}
    if effective_concurrency == 1 or len(work_items) <= 1:
        for m_idx, t_idx, _spec, p_name, m_id, prov, task in work_items:
            results_matrix[(m_idx, t_idx)] = _evaluate_one(p_name, m_id, prov, task)
    else:
        with ThreadPoolExecutor(max_workers=effective_concurrency) as executor:
            futures = {
                (m_idx, t_idx): executor.submit(_evaluate_one, p_name, m_id, prov, task)
                for m_idx, t_idx, _spec, p_name, m_id, prov, task in work_items
            }
            for key, future in futures.items():
                results_matrix[key] = future.result()

    responses_by_model: dict[str, list[ModelResponse]] = {}
    for m_idx, (spec, _p_name, _m_id, _prov) in enumerate(providers_by_spec):
        responses_by_model[spec] = [results_matrix[(m_idx, t_idx)] for t_idx in range(len(tasks))]
    return responses_by_model


def summarize_model_results(
    spec: str,
    model_responses: list[ModelResponse],
    model_verdicts: list[Verdict],
) -> ModelSummary:
    correct_count = sum(1 for v in model_verdicts if v.outcome == "correct")
    incorrect_count = sum(1 for v in model_verdicts if v.outcome == "incorrect")
    refused_count = sum(1 for v in model_verdicts if v.outcome == "refused")
    unparseable_count = sum(1 for v in model_verdicts if v.outcome == "unparseable")
    error_count = sum(1 for v in model_verdicts if v.outcome == "error")
    in_tokens = sum(r.input_tokens or 0 for r in model_responses)
    out_tokens = sum(r.output_tokens or 0 for r in model_responses)
    total_cost = round(sum(r.cost_usd or 0.0 for r in model_responses if not r.cached), 6)
    cache_hits = sum(1 for r in model_responses if r.cached)
    total = len(model_verdicts)
    return ModelSummary(
        spec=spec,
        total=total,
        correct=correct_count,
        incorrect=incorrect_count,
        refused=refused_count,
        unparseable=unparseable_count,
        errors=error_count,
        accuracy=(correct_count / total) if total else 0.0,
        input_tokens=in_tokens,
        output_tokens=out_tokens,
        total_cost_usd=total_cost,
        cache_hits=cache_hits,
    )


def run_benchmark(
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
) -> RunResult:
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

    if knobs is not None:
        active_knobs = knobs
    else:
        base_knobs = knobs_for_preset(difficulty) if difficulty is not None else DifficultyKnobs()
        updates: dict[str, int | float] = {}
        if n_bars is not None:
            updates["n_items"] = n_bars
        if min_gap_pct is not None:
            updates["min_gap_pct"] = min_gap_pct
        active_knobs = base_knobs.model_copy(update=updates) if updates else base_knobs
        DifficultyKnobs.model_validate(active_knobs.model_dump())

    tasks = generate_task_batch(
        n=n,
        run_dir=run_dir,
        base_seed=active_seed,
        families=_parse_csv_filter(family),
        skills=_parse_csv_filter(skill),
        knobs=active_knobs,
    )

    write_jsonl(run_dir / "tasks.jsonl", list(tasks))

    responses_by_model = evaluate_tasks(
        tasks=tasks,
        model_specs=model_specs,
        run_dir=run_dir,
        seed=active_seed,
        config=cfg,
        secrets=secrets,
        allowed_hosts=allowed_hosts,
        use_cache=use_cache,
        cache_path=cache_path,
        concurrency=concurrency,
        max_cost_usd=max_cost_usd,
    )

    responses: list[ModelResponse] = []
    verdicts: list[Verdict] = []
    summaries: list[ModelSummary] = []

    for spec in model_specs:
        model_responses = responses_by_model[spec]
        model_verdicts = [
            verify_task(task, resp) for task, resp in zip(tasks, model_responses, strict=True)
        ]
        responses.extend(model_responses)
        verdicts.extend(model_verdicts)
        summaries.append(summarize_model_results(spec, model_responses, model_verdicts))

    write_jsonl(run_dir / "responses.jsonl", list(responses))
    write_jsonl(run_dir / "verdicts.jsonl", list(verdicts))

    from vtf.reporting import RunMeta, save_run_meta

    save_run_meta(
        run_dir,
        RunMeta(
            run_id=effective_run_id,
            run_kind="benchmark",
            created_at=datetime.now(UTC).isoformat(),
            seed=active_seed,
            n_tasks=len(tasks),
            models=list(model_specs),
            families=_parse_csv_filter(family),
            skills=_parse_csv_filter(skill),
            difficulty_preset=difficulty,
            knobs=active_knobs.model_dump(mode="json"),
            artifacts=["tasks.jsonl", "responses.jsonl", "verdicts.jsonl", "run_meta.json"],
        ),
    )

    return RunResult(
        run_id=effective_run_id,
        run_dir=run_dir,
        tasks=tasks,
        responses=responses,
        verdicts=verdicts,
        summaries=summaries,
    )
