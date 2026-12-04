import getpass
import logging
import os
import re
import sys
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from dotenv import dotenv_values
from pydantic import SecretStr

from vtf.secrets.keychain import VAULT_PASSPHRASE_KEY, get_keychain_secret
from vtf.secrets.redact import KEY_PATTERNS, register_secret, snapshot_registered_secrets
from vtf.secrets.vault import VaultError, check_vault_permissions, load_vault

PROVIDER_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}

AUDIT_SKIP_DIRS: frozenset[str] = frozenset(
    {".git", ".venv", "__pycache__", ".mypy_cache", ".pytest_cache", ".ruff_cache"}
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ResolvedSecret:
    provider: str
    value: SecretStr
    source: str


class SecretResolver:
    def __init__(
        self,
        *,
        vault_path: Path = Path(".vtf/secrets.vault"),
        env_mode: str = "dev",
        dotenv_path: Path = Path(".env"),
        passphrase_provider: Callable[[], str] | None = None,
    ) -> None:
        self.vault_path = vault_path
        self.env_mode = env_mode
        self.dotenv_path = dotenv_path
        self._passphrase_provider = passphrase_provider
        self._lock = threading.Lock()
        self._vault_cache: dict[str, str] | None = None
        self._vault_error: VaultError | None = None
        self._vault_unlock_declined = False

    def _get_vault_passphrase(self) -> str | None:
        if self._passphrase_provider is not None:
            return self._passphrase_provider()
        keychain_pass = get_keychain_secret(VAULT_PASSPHRASE_KEY)
        if keychain_pass:
            return keychain_pass
        if sys.stdin.isatty():
            return getpass.getpass("Vault passphrase: ")
        return None

    def _read_from_vault(self, provider: str) -> str | None:
        with self._lock:
            if self._vault_error is not None:
                raise self._vault_error
            if not self.vault_path.exists() or self._vault_unlock_declined:
                return None
            if self._vault_cache is None:
                passphrase = self._get_vault_passphrase()
                if not passphrase:
                    self._vault_unlock_declined = True
                    return None
                try:
                    self._vault_cache = load_vault(self.vault_path, passphrase)
                except VaultError as exc:
                    self._vault_error = exc
                    raise
            return self._vault_cache.get(provider) or None

    def resolve(self, provider: str) -> ResolvedSecret | None:
        norm = provider.strip().lower()
        env_var = PROVIDER_ENV_VARS.get(norm)
        if env_var is None:
            return None

        keychain_val = get_keychain_secret(norm)
        if keychain_val:
            register_secret(keychain_val)
            return ResolvedSecret(provider=norm, value=SecretStr(keychain_val), source="keychain")

        vault_val = self._read_from_vault(norm)
        if vault_val:
            register_secret(vault_val)
            return ResolvedSecret(provider=norm, value=SecretStr(vault_val), source="vault")

        env_val = os.environ.get(env_var, "").strip()
        if env_val:
            register_secret(env_val)
            return ResolvedSecret(provider=norm, value=SecretStr(env_val), source="env")

        if self.dotenv_path.exists():
            dotenv_map = dotenv_values(self.dotenv_path)
            dotenv_val = (dotenv_map.get(env_var) or "").strip()
            if dotenv_val:
                if self.env_mode == "prod":
                    raise PermissionError(
                        f"Refusing plaintext .env secret for {norm!r} when VTF_ENV=prod"
                    )
                logger.warning(
                    "Loaded %s key from plaintext .env; prefer keychain or encrypted vault",
                    norm,
                )
                register_secret(dotenv_val)
                return ResolvedSecret(provider=norm, value=SecretStr(dotenv_val), source="dotenv")

        return None

    def resolve_key(self, provider: str) -> SecretStr | None:
        resolved = self.resolve(provider)
        return resolved.value if resolved else None


def audit_secrets(
    root: Path = Path("."),
    *,
    vault_path: Path | None = None,
    runs_dir: Path | None = None,
    extra_secrets: set[str] | None = None,
) -> list[str]:
    findings: list[str] = []
    target_vault = vault_path or (root / ".vtf" / "secrets.vault")
    findings.extend(check_vault_permissions(target_vault))

    known_secrets = snapshot_registered_secrets()
    if extra_secrets:
        known_secrets.update(s for s in extra_secrets if len(s) >= 4)

    resolved_runs = runs_dir.resolve() if runs_dir is not None else (root / "runs").resolve()
    scan_roots = [root]
    if runs_dir is not None and runs_dir.exists() and resolved_runs != root.resolve():
        scan_roots.append(runs_dir)

    seen_files: set[Path] = set()
    for scan_root in scan_roots:
        for dirpath, dirnames, filenames in os.walk(scan_root):
            dirnames[:] = [d for d in dirnames if d not in AUDIT_SKIP_DIRS]
            for filename in filenames:
                file_path = Path(dirpath) / filename
                resolved = file_path.resolve()
                if resolved in seen_files:
                    continue
                seen_files.add(resolved)
                if file_path.suffix in {".png", ".jpg", ".jpeg", ".vault", ".pyc"}:
                    continue
                if file_path.name == ".env" or (
                    file_path.name.startswith(".env.") and file_path.name != ".env.example"
                ):
                    findings.append(f"Plaintext env file present at {file_path}")
                    continue
                try:
                    content = file_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                in_runs = resolved == resolved_runs or resolved_runs in resolved.parents
                allow_pragma = file_path.suffix == ".md" and not in_runs
                for line_no, line in enumerate(content.splitlines(), start=1):
                    if allow_pragma and "pragma: allowlist secret" in line:
                        continue
                    matched = any(re.search(pattern, line) for pattern in KEY_PATTERNS)
                    if not matched and known_secrets:
                        matched = any(secret in line for secret in known_secrets)
                    if matched:
                        findings.append(
                            f"Potential secret pattern in {file_path}:{line_no}"
                        )
    return findings
