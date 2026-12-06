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
from vtf.runner import RunResult, run_benchmark
from vtf.secrets.keychain import VAULT_PASSPHRASE_KEY, set_keychain_secret
from vtf.secrets.redact import install_redaction_filter
from vtf.secrets.resolver import PROVIDER_ENV_VARS, SecretResolver, audit_secrets
from vtf.secrets.vault import (
    VaultError,
    delete_vault_secret,
    init_vault,
    list_vault_providers,
    rotate_vault_secret,
    set_vault_secret,
)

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
    table.add_column("Latency(ms)", justify="right", no_wrap=True)
    table.add_column("Cost", justify="right", no_wrap=True)
    for s in result.verified_batch.summaries:
        table.add_row(
            s.model_spec,
            str(s.total),
            str(s.correct),
            str(s.incorrect),
            str(s.refused),
            str(s.unparseable),
            str(s.error),
            f"{s.accuracy * 100:.1f}%",
            f"{s.avg_latency_ms:.1f}",
            f"${s.total_cost_usd:.4f}",
        )
    console.print(table)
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
        except (ValueError, NotImplementedError, VaultError, PermissionError, OSError) as exc:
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
        )
    except (ValueError, NotImplementedError, VaultError, PermissionError, OSError) as exc:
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
