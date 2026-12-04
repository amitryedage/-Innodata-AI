import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from vtf.config import RunConfig
from vtf.generators.difficulty import DifficultyPreset
from vtf.runner import run_benchmark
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
) -> None:
    config = RunConfig()
    parsed_models = (
        [m.strip() for m in models.split(",") if m.strip()]
        if models is not None
        else None
    )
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
