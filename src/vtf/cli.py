import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from vtf.agents import (
    AgentMode,
    EconomyEngine,
    MainAgent,
    PipelineResult,
    build_supervisor,
    has_text_llm_key,
)
from vtf.config import RunConfig
from vtf.generators.difficulty import DifficultyPreset
from vtf.generators.registry import generate_task_batch
from vtf.runner import RunResult, _parse_csv_filter, run_benchmark
from vtf.schemas import Task, read_jsonl
from vtf.secrets.keychain import VAULT_PASSPHRASE_KEY, set_keychain_secret
from vtf.secrets.redact import install_redaction_filter, redact_structure
from vtf.secrets.resolver import PROVIDER_ENV_VARS, SecretResolver, audit_secrets
from vtf.secrets.vault import (
    VaultError,
    delete_vault_secret,
    init_vault,
    list_vault_providers,
    rotate_vault_secret,
    set_vault_secret,
)
from vtf.stats import SanityValidationError, sample_status_for, wilson_confidence_interval

app = typer.Typer(help="Visual Task Factory CLI", no_args_is_help=True)
secrets_app = typer.Typer(help="Manage encrypted API keys and audit logs", no_args_is_help=True)
app.add_typer(secrets_app, name="secrets")

console = Console()


def _validate_provider_name(provider: str) -> str:
    norm = provider.strip().lower()
    if norm not in PROVIDER_ENV_VARS:
        allowed = ", ".join(sorted(PROVIDER_ENV_VARS))
        raise typer.BadParameter(f"Unknown provider {provider!r}; expected one of: {allowed}")
    return norm


def _prompt_passphrase(*, confirm: bool = False) -> str:
    return str(
        typer.prompt(
            "Vault passphrase",
            hide_input=True,
            confirmation_prompt=confirm,
        )
    )


def _prompt_secret_value(provider: str) -> str:
    value = str(typer.prompt(f"API key for {provider}", hide_input=True)).strip()
    if not value:
        raise typer.BadParameter("API key cannot be empty")
    return value


def _require_vault(vault_path: Path) -> None:
    if not vault_path.exists():
        console.print(f"[red]Vault does not exist at {vault_path}; run 'vtf secrets init'[/red]")
        raise typer.Exit(code=1)


@app.callback()
def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    install_redaction_filter()


@app.command()
def providers() -> None:
    config = RunConfig()
    resolver = SecretResolver(vault_path=config.vault_path, env_mode=config.env)

    table = Table(title="Configured Providers")
    table.add_column("Provider")
    table.add_column("Status")
    table.add_column("Source")

    for name in sorted(PROVIDER_ENV_VARS):
        try:
            resolved = resolver.resolve(name)
        except (PermissionError, VaultError) as exc:
            table.add_row(name, "error", str(exc))
            continue
        if resolved is not None:
            table.add_row(name, "enabled", resolved.source)
        else:
            table.add_row(name, "disabled", "-")

    table.add_row("fake", "enabled", "built-in")
    console.print(table)


def _parse_allow_hosts(
    allow_host: list[str] | None,
    model_specs: list[str],
) -> dict[str, frozenset[str]] | None:
    if not allow_host:
        return None
    vendors = {spec.split(":", 1)[0].strip().lower() for spec in model_specs if ":" in spec}
    real_vendors = vendors - {"fake"}
    per_vendor: dict[str, set[str]] = {}
    for raw in allow_host:
        entry = raw.strip().lower()
        if not entry:
            continue
        if ":" in entry:
            vendor, host = entry.split(":", 1)
            if vendor not in PROVIDER_ENV_VARS or not host:
                raise ValueError(f"Expected 'provider:host' for --allow-host, got {raw!r}")
            per_vendor.setdefault(vendor, set()).add(host)
        else:
            if len(real_vendors) > 1:
                raise ValueError(
                    "Prefix --allow-host as 'provider:host' when running multiple providers"
                )
            target = next(iter(real_vendors)) if real_vendors else "openai"
            per_vendor.setdefault(target, set()).add(entry)
    return {vendor: frozenset(hosts) for vendor, hosts in per_vendor.items()}


def _parse_models_csv(models: str | None) -> list[str] | None:
    if models is None:
        return None
    return [m.strip() for m in models.split(",") if m.strip()]


def _print_run_result(result: RunResult) -> None:
    table = Table(title=f"Run {result.run_id}")
    table.add_column("Model", no_wrap=True)
    table.add_column("N", justify="right", no_wrap=True)
    table.add_column("OK", justify="right", no_wrap=True)
    table.add_column("Wrong", justify="right", no_wrap=True)
    table.add_column("Ref", justify="right", no_wrap=True)
    table.add_column("Unp", justify="right", no_wrap=True)
    table.add_column("Err", justify="right", no_wrap=True)
    table.add_column("Acc", justify="right", no_wrap=True)
    table.add_column("Tokens", justify="right", no_wrap=True)
    table.add_column("Cache", justify="right", no_wrap=True)
    table.add_column("Cost", justify="right", no_wrap=True)
    for s in result.summaries:
        table.add_row(
            s.spec,
            str(s.total),
            str(s.correct),
            str(s.incorrect),
            str(s.refused),
            str(s.unparseable),
            str(s.errors),
            f"{s.accuracy * 100:.1f}%",
            f"{s.input_tokens}/{s.output_tokens}",
            str(s.cache_hits),
            f"${s.total_cost_usd:.4f}",
        )
    console.print(table)
    console.print(f"Artifacts saved to {result.run_dir}")


def _print_pipeline_result(result: PipelineResult) -> None:
    table = Table(title=f"Pipeline {result.run_id} ({result.agent_mode})")
    table.add_column("Model", no_wrap=True)
    table.add_column("N", justify="right", no_wrap=True)
    table.add_column("OK", justify="right", no_wrap=True)
    table.add_column("Wrong", justify="right", no_wrap=True)
    table.add_column("Ref", justify="right", no_wrap=True)
    table.add_column("Unp", justify="right", no_wrap=True)
    table.add_column("Err", justify="right", no_wrap=True)
    table.add_column("Acc", justify="right", no_wrap=True)
    table.add_column("95% CI", justify="right", no_wrap=True)
    table.add_column("Status", no_wrap=True)
    table.add_column("Latency(ms)", justify="right", no_wrap=True)
    table.add_column("Cost", justify="right", no_wrap=True)
    for s in result.verified_batch.summaries:
        ci_lo, ci_hi = result.analysis.confidence_intervals.get(
            s.model_spec,
            wilson_confidence_interval(s.correct, s.total),
        )
        status_str = sample_status_for(s.total)
        table.add_row(
            s.model_spec,
            str(s.total),
            str(s.correct),
            str(s.incorrect),
            str(s.refused),
            str(s.unparseable),
            str(s.error),
            f"{s.accuracy * 100:.1f}%",
            f"[{ci_lo * 100:.1f}%, {ci_hi * 100:.1f}%]",
            status_str,
            f"{s.avg_latency_ms:.1f}",
            f"${s.total_cost_usd:.4f}",
        )
    console.print(table)
    if result.sanity_report is not None:
        sanity_tag = "VALID" if result.sanity_report.valid else "INVALID"
        console.print(f"Sanity status: {sanity_tag}")
    console.print(f"Analysis ({result.analysis.reporter_mode}): {result.analysis.narrative}")
    console.print(f"Artifacts saved to {result.run_dir}")


def _execute_pipeline_cli(
    *,
    family: str,
    skill: str,
    difficulty: DifficultyPreset | None,
    n: int,
    models: str | None,
    seed: int | None,
    n_bars: int | None,
    min_gap_pct: float | None,
    runs_dir: Path | None,
    run_id: str | None,
    allow_host: list[str] | None,
    no_cache: bool,
    concurrency: int | None,
    max_cost: float | None,
    agent_mode: AgentMode,
    agent_llm: str | None,
    enable_supervisor: bool = True,
    supervisor_llm: str | None = None,
    enable_economy: bool = False,
    economy_config: Path | None = None,
    spot_check_n: int = 0,
) -> PipelineResult:
    config = RunConfig()
    resolver = SecretResolver(vault_path=config.vault_path, env_mode=config.env)
    parsed_models = _parse_models_csv(models)
    active_specs = parsed_models if parsed_models is not None else config.model_specs()
    effective_agent_llm = (config.agent_llm if agent_llm is None else agent_llm).strip()
    specs_for_hosts = list(active_specs)
    include_agent = False
    if effective_agent_llm:
        if agent_mode == "llm":
            include_agent = True
        elif agent_mode == "auto":
            include_agent = has_text_llm_key(
                effective_agent_llm,
                config=config,
                secrets=resolver,
            )
    if include_agent:
        specs_for_hosts.append(effective_agent_llm)

    if supervisor_llm is not None:
        effective_sup_llm = supervisor_llm.strip()
    elif include_agent:
        effective_sup_llm = effective_agent_llm
    else:
        effective_sup_llm = ""

    if (
        enable_supervisor
        and effective_sup_llm
        and has_text_llm_key(effective_sup_llm, config=config, secrets=resolver)
    ):
        specs_for_hosts.append(effective_sup_llm)
    allowed = _parse_allow_hosts(allow_host, specs_for_hosts)
    sup = (
        build_supervisor(
            config=config,
            supervisor_llm_spec=effective_sup_llm or None,
            model_specs=active_specs,
            secrets=resolver,
            allowed_hosts=allowed,
        )
        if enable_supervisor
        else None
    )
    econ = (
        EconomyEngine.from_config_file(economy_config or config.economy_config_path)
        if enable_economy
        else None
    )
    return MainAgent(supervisor=sup, economy=econ).run(
        family=family,
        skill=skill,
        difficulty=difficulty,
        n=n,
        models=parsed_models,
        seed=seed,
        n_bars=n_bars,
        min_gap_pct=min_gap_pct,
        runs_dir=runs_dir,
        run_id=run_id,
        config=config,
        secrets=resolver,
        allowed_hosts=allowed,
        use_cache=not no_cache,
        concurrency=concurrency,
        max_cost_usd=max_cost,
        agent_mode=agent_mode,
        agent_llm=agent_llm,
        spot_check_n=spot_check_n,
    )


@app.command()
def run(
    family: Annotated[str, typer.Option("--family", help="Task family or 'all'")] = "all",
    skill: Annotated[str, typer.Option("--skill", help="Skill filter or 'all'")] = "all",
    difficulty: Annotated[
        DifficultyPreset | None,
        typer.Option("--difficulty", help="Difficulty preset: easy, medium, or hard"),
    ] = None,
    n: Annotated[int, typer.Option("--n", help="Number of tasks to generate")] = 20,
    models: Annotated[
        str | None,
        typer.Option("--models", help="Comma-separated provider:model_id specs"),
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Base RNG seed")] = None,
    n_bars: Annotated[
        int | None,
        typer.Option("--n-bars", help="Override number of items per chart"),
    ] = None,
    min_gap_pct: Annotated[
        float | None,
        typer.Option("--min-gap-pct", help="Override minimum percentage gap between values"),
    ] = None,
    runs_dir: Annotated[
        Path | None,
        typer.Option("--runs-dir", help="Output directory for run artifacts"),
    ] = None,
    run_id: Annotated[str | None, typer.Option("--run-id", help="Explicit run ID")] = None,
    allow_host: Annotated[
        list[str] | None,
        typer.Option("--allow-host", help="Explicitly allowlisted custom endpoint host"),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass response cache reads and writes"),
    ] = False,
    concurrency: Annotated[
        int | None,
        typer.Option("--concurrency", help="Max concurrent model requests"),
    ] = None,
    max_cost: Annotated[
        float | None,
        typer.Option("--max-cost", help="Abort uncached calls once spend reaches USD limit"),
    ] = None,
    agents: Annotated[
        bool,
        typer.Option("--agents", help="Execute through the multi-agent pipeline"),
    ] = False,
    agent_mode: Annotated[
        AgentMode,
        typer.Option("--agent-mode", help="Agent mode: auto, template, or llm"),
    ] = "auto",
    agent_llm: Annotated[
        str | None,
        typer.Option("--agent-llm", help="Override VTF_AGENT_LLM provider:model_id"),
    ] = None,
    supervisor: Annotated[
        bool,
        typer.Option("--supervisor/--no-supervisor", help="Enable Level 5 Supervisor checks"),
    ] = True,
    supervisor_llm: Annotated[
        str | None,
        typer.Option("--supervisor-llm", help="Optional LLM for linguistic ambiguity checks"),
    ] = None,
    economy: Annotated[
        bool,
        typer.Option("--economy/--no-economy", help="Enable Level 6 incentive economy"),
    ] = False,
    economy_config: Annotated[
        Path | None,
        typer.Option("--economy-config", help="Path to economy TOML config file"),
    ] = None,
) -> None:
    if agents:
        try:
            pipeline_res = _execute_pipeline_cli(
                family=family,
                skill=skill,
                difficulty=difficulty,
                n=n,
                models=models,
                seed=seed,
                n_bars=n_bars,
                min_gap_pct=min_gap_pct,
                runs_dir=runs_dir,
                run_id=run_id,
                allow_host=allow_host,
                no_cache=no_cache,
                concurrency=concurrency,
                max_cost=max_cost,
                agent_mode=agent_mode,
                agent_llm=agent_llm,
                enable_supervisor=supervisor,
                supervisor_llm=supervisor_llm,
                enable_economy=economy,
                economy_config=economy_config,
            )
        except (
            ValueError,
            NotImplementedError,
            VaultError,
            PermissionError,
            OSError,
            SanityValidationError,
        ) as exc:
            console.print(f"[red]{exc}[/red]")
            raise typer.Exit(code=1) from exc
        _print_pipeline_result(pipeline_res)
        return

    config = RunConfig()
    parsed_models = _parse_models_csv(models)
    active_specs = parsed_models if parsed_models is not None else config.model_specs()
    try:
        allowed = _parse_allow_hosts(allow_host, active_specs)
        result = run_benchmark(
            family=family,
            skill=skill,
            difficulty=difficulty,
            n=n,
            models=parsed_models,
            seed=seed,
            n_bars=n_bars,
            min_gap_pct=min_gap_pct,
            runs_dir=runs_dir,
            run_id=run_id,
            config=config,
            allowed_hosts=allowed,
            use_cache=not no_cache,
            concurrency=concurrency,
            max_cost_usd=max_cost,
        )
    except (ValueError, NotImplementedError, VaultError, PermissionError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    from vtf.reporting import build_run_report

    build_run_report(result.run_dir)
    _print_run_result(result)


@app.command()
def pipeline(
    family: Annotated[str, typer.Option("--family", help="Task family or 'all'")] = "all",
    skill: Annotated[str, typer.Option("--skill", help="Skill filter or 'all'")] = "all",
    difficulty: Annotated[
        DifficultyPreset | None,
        typer.Option("--difficulty", help="Difficulty preset: easy, medium, or hard"),
    ] = None,
    n: Annotated[int, typer.Option("--n", help="Number of tasks to generate")] = 20,
    models: Annotated[
        str | None,
        typer.Option("--models", help="Comma-separated provider:model_id specs"),
    ] = None,
    seed: Annotated[int | None, typer.Option("--seed", help="Base RNG seed")] = None,
    n_bars: Annotated[
        int | None,
        typer.Option("--n-bars", help="Override number of items per chart"),
    ] = None,
    min_gap_pct: Annotated[
        float | None,
        typer.Option("--min-gap-pct", help="Override minimum percentage gap between values"),
    ] = None,
    runs_dir: Annotated[
        Path | None,
        typer.Option("--runs-dir", help="Output directory for run artifacts"),
    ] = None,
    run_id: Annotated[str | None, typer.Option("--run-id", help="Explicit run ID")] = None,
    allow_host: Annotated[
        list[str] | None,
        typer.Option("--allow-host", help="Explicitly allowlisted custom endpoint host"),
    ] = None,
    no_cache: Annotated[
        bool,
        typer.Option("--no-cache", help="Bypass response cache reads and writes"),
    ] = False,
    concurrency: Annotated[
        int | None,
        typer.Option("--concurrency", help="Max concurrent model requests"),
    ] = None,
    max_cost: Annotated[
        float | None,
        typer.Option("--max-cost", help="Abort uncached calls once spend reaches USD limit"),
    ] = None,
    agent_mode: Annotated[
        AgentMode,
        typer.Option("--agent-mode", help="Agent mode: auto, template, or llm"),
    ] = "auto",
    agent_llm: Annotated[
        str | None,
        typer.Option("--agent-llm", help="Override VTF_AGENT_LLM provider:model_id"),
    ] = None,
    supervisor: Annotated[
        bool,
        typer.Option("--supervisor/--no-supervisor", help="Enable Level 5 Supervisor checks"),
    ] = True,
    supervisor_llm: Annotated[
        str | None,
        typer.Option("--supervisor-llm", help="Optional LLM for linguistic ambiguity checks"),
    ] = None,
    economy: Annotated[
        bool,
        typer.Option("--economy/--no-economy", help="Enable Level 6 incentive economy"),
    ] = False,
    economy_config: Annotated[
        Path | None,
        typer.Option("--economy-config", help="Path to economy TOML config file"),
    ] = None,
    spot_check: Annotated[
        int,
        typer.Option("--spot-check", help="Optional number of random tasks to export for review"),
    ] = 0,
) -> None:
    try:
        pipeline_res = _execute_pipeline_cli(
            family=family,
            skill=skill,
            difficulty=difficulty,
            n=n,
            models=models,
            seed=seed,
            n_bars=n_bars,
            min_gap_pct=min_gap_pct,
            runs_dir=runs_dir,
            run_id=run_id,
            allow_host=allow_host,
            no_cache=no_cache,
            concurrency=concurrency,
            max_cost=max_cost,
            agent_mode=agent_mode,
            agent_llm=agent_llm,
            enable_supervisor=supervisor,
            supervisor_llm=supervisor_llm,
            enable_economy=economy,
            economy_config=economy_config,
            spot_check_n=spot_check,
        )
    except (
        ValueError,
        NotImplementedError,
        VaultError,
        PermissionError,
        OSError,
        SanityValidationError,
    ) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    _print_pipeline_result(pipeline_res)


@app.command("economy-experiment")
def economy_experiment(
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", help="Output directory for comparison experiment"),
    ] = Path("runs/economy_experiment"),
    economy_config: Annotated[
        Path | None,
        typer.Option("--economy-config", help="Path to economy TOML config file"),
    ] = None,
    n_rounds: Annotated[int, typer.Option("--rounds", help="Number of rounds per arm")] = 5,
    tasks_per_round: Annotated[
        int,
        typer.Option("--tasks-per-round", help="Tasks generated per round"),
    ] = 4,
    seed: Annotated[int, typer.Option("--seed", help="Fixed base seed")] = 42,
) -> None:
    from vtf.validation import run_economy_comparison_experiment

    config = RunConfig()
    try:
        report = run_economy_comparison_experiment(
            work_dir=work_dir,
            economy_config_path=economy_config or config.economy_config_path,
            n_rounds=n_rounds,
            tasks_per_round=tasks_per_round,
            seed=seed,
        )
    except (ValueError, FileNotFoundError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    table = Table(title=f"Economy Comparison (seed={report.seed}, N={report.n_tasks})")
    table.add_column("Arm")
    table.add_column("Bad Items", justify="right")
    table.add_column("Bad Rate", justify="right")
    table.add_column("Suspensions", justify="right")
    table.add_column("Takeovers", justify="right")
    table.add_column("Probations", justify="right")
    table.add_row(
        "without_economy",
        str(report.without_economy.bad_items_reaching_models),
        f"{report.without_economy.bad_item_rate:.1%}",
        "0",
        "0",
        "0",
    )
    table.add_row(
        "with_economy",
        str(report.with_economy.bad_items_reaching_models),
        f"{report.with_economy.bad_item_rate:.1%}",
        str(report.with_economy.suspensions_triggered),
        str(report.with_economy.takeovers_triggered),
        str(report.with_economy.probations_entered),
    )
    console.print(table)
    console.print(
        f"Bad rate reduction: {report.bad_rate_reduction:.1%} | "
        f"Ledger balanced: {report.ledger_balanced}"
    )


@app.command()
def validate(
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", help="Directory for validation run and artifacts"),
    ] = Path("runs/validation"),
    run_dir: Annotated[
        Path | None,
        typer.Option("--run-dir", help="Validate existing run directory containing tasks.jsonl"),
    ] = None,
    family: Annotated[str, typer.Option("--family", help="Task family or 'all'")] = "all",
    skill: Annotated[str, typer.Option("--skill", help="Skill filter or 'all'")] = "all",
    difficulty: Annotated[
        DifficultyPreset | None,
        typer.Option("--difficulty", help="Difficulty preset: easy, medium, or hard"),
    ] = None,
    n: Annotated[int, typer.Option("--n", help="Number of tasks to validate")] = 30,
    seed: Annotated[int, typer.Option("--seed", help="Base RNG seed")] = 42,
    spot_check: Annotated[
        int,
        typer.Option("--spot-check", help="Number of tasks to export in spot-check pack"),
    ] = 10,
    planted_errors: Annotated[
        bool,
        typer.Option(
            "--planted-errors/--no-planted-errors",
            help="Also run planted-error corpus check",
        ),
    ] = False,
) -> None:
    import json

    from vtf.generators.difficulty import knobs_for_preset
    from vtf.validation import evaluate_supervisor_corpus, validate_task_batch

    target_dir = run_dir or work_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    tasks_file = target_dir / "tasks.jsonl"
    if run_dir is not None and tasks_file.exists():
        tasks = read_jsonl(tasks_file, Task)
    else:
        knobs = knobs_for_preset(difficulty) if difficulty is not None else None
        tasks = generate_task_batch(
            n=n,
            base_seed=seed,
            run_dir=target_dir,
            families=_parse_csv_filter(family),
            skills=_parse_csv_filter(skill),
            knobs=knobs,
        )

    report = validate_task_batch(
        tasks,
        run_id=target_dir.name,
        seed=seed,
        spot_check_dir=target_dir,
        spot_check_n=spot_check,
        block_on_failure=False,
    )
    sanity_path = target_dir / "sanity_report.json"
    sanity_path.write_text(
        json.dumps(redact_structure(report.model_dump(mode="json")), indent=2, allow_nan=False),
        encoding="utf-8",
    )

    table = Table(title=f"Validation Baselines ({target_dir.name}, N={report.n_tasks})")
    table.add_column("Baseline")
    table.add_column("Mode")
    table.add_column("N", justify="right")
    table.add_column("Acc", justify="right")
    table.add_column("95% CI", justify="right")
    table.add_column("Chance", justify="right")
    table.add_column("Sample Status")
    table.add_column("Result")
    for b in report.baselines:
        table.add_row(
            b.baseline,
            b.mode,
            str(b.total),
            f"{b.accuracy:.1%}",
            f"[{b.ci_low:.1%}, {b.ci_high:.1%}]",
            f"{b.expected_chance:.1%}",
            b.sample_status,
            "PASS" if b.passed else f"FAIL ({b.component_to_investigate})",
        )
    console.print(table)

    if planted_errors:
        corpus = evaluate_supervisor_corpus(work_dir=target_dir / "planted_corpus", seed=seed)
        planted_path = target_dir / "planted_report.json"
        planted_path.write_text(
            json.dumps(redact_structure(corpus.model_dump(mode="json")), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        console.print(
            f"Planted-error corpus: catch={corpus.catch_rate:.1%} "
            f"({corpus.caught}/{corpus.total_planted}), "
            f"false_alarm={corpus.false_alarm_rate:.1%}"
        )

    if report.spot_check_pack_path:
        console.print(f"Spot-check pack saved to {report.spot_check_pack_path}")

    if not report.valid:
        console.print(
            f"[red]Report blocked: investigate {', '.join(report.failing_components)}[/red]"
        )
        raise typer.Exit(code=1)


@app.command()
def diagnose(
    work_dir: Annotated[
        Path,
        typer.Option("--work-dir", help="Output directory for fixed-core + adaptive diagnosis"),
    ] = Path("runs/diagnosis"),
    models: Annotated[
        str | None,
        typer.Option("--models", help="Comma-separated provider:model_id specs"),
    ] = None,
    family: Annotated[str, typer.Option("--family", help="Task family or 'all'")] = "all",
    skill: Annotated[str, typer.Option("--skill", help="Skill filter or 'all'")] = "all",
    core_n: Annotated[int, typer.Option("--core-n", help="Fixed stratified core task count")] = 12,
    rounds: Annotated[int, typer.Option("--rounds", help="Adaptive diagnostic rounds")] = 3,
    tasks_per_round: Annotated[
        int,
        typer.Option("--tasks-per-round", help="Tasks generated per adaptive round"),
    ] = 8,
    seed: Annotated[int, typer.Option("--seed", help="Base RNG seed")] = 42,
    core_preset: Annotated[
        DifficultyPreset,
        typer.Option("--core-preset", help="Fixed core difficulty preset"),
    ] = "medium",
) -> None:
    from vtf.validation import run_diagnostic_evaluation

    config = RunConfig()
    parsed_models = _parse_models_csv(models)
    active_specs = parsed_models if parsed_models is not None else config.model_specs()
    try:
        report = run_diagnostic_evaluation(
            run_dir=work_dir,
            model_specs=active_specs,
            core_n=core_n,
            n_adaptive_rounds=rounds,
            tasks_per_round=tasks_per_round,
            seed=seed,
            families=_parse_csv_filter(family),
            skills=_parse_csv_filter(skill),
            core_preset=core_preset,
            config=config,
        )
    except (ValueError, NotImplementedError, VaultError, PermissionError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    core_table = Table(title=f"Fixed Core Suite ({report.run_id}, N={report.fixed_core_tasks})")
    core_table.add_column("Model")
    core_table.add_column("N", justify="right")
    core_table.add_column("Acc", justify="right")
    core_table.add_column("95% CI", justify="right")
    core_table.add_column("Sample Status")
    for cell in report.fixed_core_cell_stats:
        if cell.group != "model":
            continue
        core_table.add_row(
            cell.label,
            str(cell.total),
            f"{cell.accuracy:.1%}",
            f"[{cell.ci_low:.1%}, {cell.ci_high:.1%}]",
            cell.sample_status,
        )
    console.print(core_table)

    rounds_table = Table(title="Adaptive Diagnostic Rounds")
    rounds_table.add_column("Round")
    rounds_table.add_column("N", justify="right")
    rounds_table.add_column("Mean Acc", justify="right")
    rounds_table.add_column("Saturated Skills")
    rounds_table.add_column("Escalated")
    for rec in report.adaptive_rounds:
        rounds_table.add_row(
            rec.round_id,
            str(rec.n_tasks),
            f"{rec.mean_accuracy:.1%}",
            ", ".join(rec.saturated_skills) or "-",
            "yes" if rec.difficulty_escalated else "no",
        )
    console.print(rounds_table)

    for diag in report.model_diagnoses:
        console.print(f"[bold]{diag.model_spec}[/bold] actionable findings:")
        for finding in diag.actionable_findings:
            console.print(f"  - {finding}")
    console.print(f"Diagnosis artifacts saved to {work_dir / 'diagnosis.json'}")


@app.command()
def report(
    run_id: Annotated[str, typer.Argument(help="Run ID or path to a saved run directory")],
    runs_dir: Annotated[
        Path | None,
        typer.Option("--runs-dir", help="Base runs directory when passing a run_id"),
    ] = None,
    out: Annotated[
        Path | None,
        typer.Option("--out", help="Optional output path for report.html"),
    ] = None,
    embed_all: Annotated[
        bool,
        typer.Option("--embed-all/--no-embed-all", help="Embed all failure PNGs uncompressed"),
    ] = False,
    max_failures: Annotated[
        int,
        typer.Option(
            "--max-failures",
            help="Max compressed failure thumbnails when not --embed-all",
        ),
    ] = 10,
) -> None:
    from vtf.reporting import build_run_report

    try:
        artifacts = build_run_report(
            run_id,
            runs_dir=runs_dir,
            out_path=out,
            embed_all=embed_all,
            max_failures=max_failures,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc

    console.print(f"HTML report: {artifacts.report_html_path} ({artifacts.html_bytes} bytes)")
    console.print(f"CSV summary: {artifacts.summary_csv_path}")
    console.print(f"CSV tasks:   {artifacts.tasks_csv_path}")
    console.print(f"JSON bundle: {artifacts.bundle_json_path}")


@secrets_app.command("init")
def secrets_init(
    overwrite: Annotated[bool, typer.Option("--overwrite", help="Replace existing vault")] = False,
    store_in_keychain: Annotated[
        bool,
        typer.Option("--store-in-keychain", help="Store vault passphrase in the OS keychain"),
    ] = False,
) -> None:
    config = RunConfig()
    passphrase = _prompt_passphrase(confirm=True)
    try:
        init_vault(config.vault_path, passphrase, overwrite=overwrite)
    except VaultError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if store_in_keychain:
        stored = set_keychain_secret(VAULT_PASSPHRASE_KEY, passphrase)
        if not stored:
            console.print(
                "[yellow]Warning: OS keychain unavailable; passphrase not saved.[/yellow]"
            )
    console.print(f"Vault created at {config.vault_path}")


@secrets_app.command("set")
def secrets_set(
    provider: Annotated[str, typer.Argument(help="openai, anthropic, or gemini")],
) -> None:
    norm = _validate_provider_name(provider)
    config = RunConfig()
    _require_vault(config.vault_path)
    passphrase = _prompt_passphrase()
    secret_val = _prompt_secret_value(norm)
    try:
        set_vault_secret(config.vault_path, norm, secret_val, passphrase)
    except VaultError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"Stored key for {norm}")


@secrets_app.command("list")
def secrets_list() -> None:
    config = RunConfig()
    _require_vault(config.vault_path)
    passphrase = _prompt_passphrase()
    try:
        entries = list_vault_providers(config.vault_path, passphrase)
    except VaultError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if not entries:
        console.print("Vault is empty")
        return
    table = Table(title="Vault Keys")
    table.add_column("Provider")
    table.add_column("Key Tail")
    for name, masked in entries.items():
        table.add_row(name, masked)
    console.print(table)


@secrets_app.command("rotate")
def secrets_rotate(
    provider: Annotated[str, typer.Argument(help="openai, anthropic, or gemini")],
) -> None:
    norm = _validate_provider_name(provider)
    config = RunConfig()
    _require_vault(config.vault_path)
    passphrase = _prompt_passphrase()
    secret_val = _prompt_secret_value(norm)
    try:
        rotate_vault_secret(config.vault_path, norm, secret_val, passphrase)
    except VaultError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    console.print(f"Rotated key for {norm}")


@secrets_app.command("delete")
def secrets_delete(
    provider: Annotated[str, typer.Argument(help="openai, anthropic, or gemini")],
) -> None:
    norm = _validate_provider_name(provider)
    config = RunConfig()
    _require_vault(config.vault_path)
    passphrase = _prompt_passphrase()
    try:
        removed = delete_vault_secret(config.vault_path, norm, passphrase)
    except VaultError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc
    if removed:
        console.print(f"Deleted key for {norm}")
    else:
        console.print(f"No key stored for {norm}")


@secrets_app.command("audit")
def secrets_audit(
    root: Annotated[Path, typer.Option("--root", help="Repository root to scan")] = Path("."),
) -> None:
    config = RunConfig()
    findings = audit_secrets(root, vault_path=config.vault_path, runs_dir=config.runs_dir)
    if findings:
        for finding in findings:
            console.print(f"[red]{finding}[/red]")
        raise typer.Exit(code=1)
    console.print("Audit passed: no exposed keys or permission issues found")
