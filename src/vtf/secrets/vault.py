import base64
import getpass
import json
import os
import stat
import subprocess
import time
from pathlib import Path
from typing import Any

from argon2.low_level import Type, hash_secret_raw
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

VAULT_VERSION = 1
ARGON2_TIME_COST = 3
ARGON2_MEMORY_COST = 65536
ARGON2_PARALLELISM = 1
SALT_BYTES = 16
NONCE_BYTES = 12
KEY_BYTES = 32
MIN_PASSPHRASE_LEN = 10


class VaultError(Exception):
    pass


def validate_passphrase_strength(passphrase: str) -> None:
    if len(passphrase) < MIN_PASSPHRASE_LEN:
        raise VaultError(f"Passphrase must be at least {MIN_PASSPHRASE_LEN} characters long")
    classes = sum(
        [
            any(c.islower() for c in passphrase),
            any(c.isupper() for c in passphrase),
            any(c.isdigit() for c in passphrase),
            any(not c.isalnum() for c in passphrase),
        ]
    )
    if classes < 2:
        raise VaultError("Passphrase must include at least two character classes")


def _icacls_executable() -> str:
    system_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
    candidate = Path(system_root) / "System32" / "icacls.exe"
    return str(candidate) if candidate.exists() else "icacls"


def _restrict_permissions(path: Path, *, is_dir: bool) -> None:
    if os.name == "nt":
        user = getpass.getuser()
        perm = "(OI)(CI)F" if is_dir else "F"
        proc = subprocess.run(
            [_icacls_executable(), str(path), "/inheritance:r", "/grant:r", f"{user}:{perm}"],
            check=False,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).strip()
            raise VaultError(f"Failed to restrict permissions on {path}: {detail}")
        return
    os.chmod(path, 0o700 if is_dir else 0o600)


def check_vault_permissions(vault_path: Path) -> list[str]:
    issues: list[str] = []
    if not vault_path.exists():
        return issues
    if os.name == "nt":
        for label, target in (("file", vault_path), ("directory", vault_path.parent)):
            proc = subprocess.run(
                [_icacls_executable(), str(target)],
                check=False,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                issues.append(f"Unable to inspect Windows ACL for vault {label} {target}")
                continue
            output = proc.stdout.lower()
            for broad_principal in ("everyone", "builtin\\users", "authenticated users"):
                if broad_principal in output:
                    issues.append(f"Vault {label} ACL grants access to {broad_principal}")
        return issues
    file_mode = stat.S_IMODE(vault_path.stat().st_mode)
    if file_mode & 0o077:
        issues.append(f"Vault file mode {oct(file_mode)} is too permissive; expected 0o600")
    dir_mode = stat.S_IMODE(vault_path.parent.stat().st_mode)
    if dir_mode & 0o077:
        issues.append(f"Vault directory mode {oct(dir_mode)} is too permissive; expected 0o700")
    return issues


def _derive_key(passphrase: str, salt: bytes, params: dict[str, int]) -> bytes:
    return hash_secret_raw(
        secret=passphrase.encode("utf-8"),
        salt=salt,
        time_cost=params["time_cost"],
        memory_cost=params["memory_cost"],
        parallelism=params["parallelism"],
        hash_len=KEY_BYTES,
        type=Type.ID,
    )


def _canonical_aad(version: int, kdf: str, params: dict[str, int], salt_b64: str) -> bytes:
    header = {"v": version, "kdf": kdf, "params": params, "salt": salt_b64}
    return json.dumps(header, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _encrypt_payload(secrets_map: dict[str, str], passphrase: str) -> dict[str, Any]:
    salt = os.urandom(SALT_BYTES)
    nonce = os.urandom(NONCE_BYTES)  # AES-GCM breaks completely if a nonce repeats under one key
    params = {
        "time_cost": ARGON2_TIME_COST,
        "memory_cost": ARGON2_MEMORY_COST,
        "parallelism": ARGON2_PARALLELISM,
    }
    key = _derive_key(passphrase, salt, params)
    salt_b64 = base64.b64encode(salt).decode("ascii")
    aad = _canonical_aad(VAULT_VERSION, "argon2id", params, salt_b64)
    plaintext = json.dumps(secrets_map, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad)
    return {
        "v": VAULT_VERSION,
        "kdf": "argon2id",
        "params": params,
        "salt": salt_b64,
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ciphertext": base64.b64encode(ciphertext).decode("ascii"),
    }


def _decrypt_payload(envelope: dict[str, Any], passphrase: str) -> dict[str, str]:
    try:
        version = int(envelope["v"])
        kdf = str(envelope["kdf"])
        if version != VAULT_VERSION or kdf != "argon2id":
            raise VaultError("Unsupported vault format")
        raw_params = envelope["params"]
        params = {
            "time_cost": int(raw_params["time_cost"]),
            "memory_cost": int(raw_params["memory_cost"]),
            "parallelism": int(raw_params["parallelism"]),
        }
        salt_b64 = str(envelope["salt"])
        salt = base64.b64decode(salt_b64, validate=True)
        nonce = base64.b64decode(str(envelope["nonce"]), validate=True)
        ciphertext = base64.b64decode(str(envelope["ciphertext"]), validate=True)
        key = _derive_key(passphrase, salt, params)
        aad = _canonical_aad(version, kdf, params, salt_b64)
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, aad)
        loaded = json.loads(plaintext.decode("utf-8"))
        if not isinstance(loaded, dict):
            raise VaultError("Invalid vault payload")
        return {str(k): str(v) for k, v in loaded.items()}
    except (KeyError, TypeError, ValueError, InvalidTag, VaultError) as exc:
        time.sleep(0.15)
        raise VaultError("Unable to unlock vault: wrong passphrase or tampered file") from exc


def save_vault(vault_path: Path, secrets_map: dict[str, str], passphrase: str) -> None:
    vault_path.parent.mkdir(parents=True, exist_ok=True)
    _restrict_permissions(vault_path.parent, is_dir=True)
    envelope = _encrypt_payload(secrets_map, passphrase)
    temp_path = vault_path.with_suffix(".tmp")
    temp_path.write_text(json.dumps(envelope, indent=2) + "\n", encoding="utf-8")
    _restrict_permissions(temp_path, is_dir=False)
    temp_path.replace(vault_path)
    _restrict_permissions(vault_path, is_dir=False)


def init_vault(vault_path: Path, passphrase: str, *, overwrite: bool = False) -> None:
    if vault_path.exists() and not overwrite:
        raise VaultError(f"Vault already exists at {vault_path}")
    validate_passphrase_strength(passphrase)
    save_vault(vault_path, {}, passphrase)


def load_vault(vault_path: Path, passphrase: str) -> dict[str, str]:
    if not vault_path.exists():
        raise VaultError(f"Vault does not exist at {vault_path}")
    try:
        envelope = json.loads(vault_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        time.sleep(0.15)
        raise VaultError("Unable to unlock vault: wrong passphrase or tampered file") from exc
    if not isinstance(envelope, dict):
        time.sleep(0.15)
        raise VaultError("Unable to unlock vault: wrong passphrase or tampered file")
    return _decrypt_payload(envelope, passphrase)


def set_vault_secret(vault_path: Path, provider: str, value: str, passphrase: str) -> None:
    secrets_map = load_vault(vault_path, passphrase)
    secrets_map[provider] = value
    save_vault(vault_path, secrets_map, passphrase)


def rotate_vault_secret(vault_path: Path, provider: str, value: str, passphrase: str) -> None:
    secrets_map = load_vault(vault_path, passphrase)
    if provider not in secrets_map:
        raise VaultError(f"Provider {provider!r} is not stored in vault")
    secrets_map[provider] = value
    save_vault(vault_path, secrets_map, passphrase)


def delete_vault_secret(vault_path: Path, provider: str, passphrase: str) -> bool:
    secrets_map = load_vault(vault_path, passphrase)
    if provider not in secrets_map:
        return False
    del secrets_map[provider]
    save_vault(vault_path, secrets_map, passphrase)
    return True


def list_vault_providers(vault_path: Path, passphrase: str) -> dict[str, str]:
    secrets_map = load_vault(vault_path, passphrase)
    return {provider: mask_tail(value) for provider, value in sorted(secrets_map.items())}


def mask_tail(value: str) -> str:
    if len(value) <= 4:
        return "****"
    return f"...{value[-4:]}"
