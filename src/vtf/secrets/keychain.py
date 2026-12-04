import logging

import keyring
from keyring.errors import KeyringError

SERVICE_NAME = "visual-task-factory"
VAULT_PASSPHRASE_KEY = "__vault_passphrase__"

logger = logging.getLogger(__name__)


def get_keychain_secret(name: str) -> str | None:
    try:
        value = keyring.get_password(SERVICE_NAME, name)
    except KeyringError:
        logger.debug("OS keychain unavailable when reading %s", name)
        return None
    return value or None


def set_keychain_secret(name: str, value: str) -> bool:
    try:
        keyring.set_password(SERVICE_NAME, name, value)
    except KeyringError:
        logger.debug("OS keychain unavailable when writing %s", name)
        return False
    return True


def delete_keychain_secret(name: str) -> bool:
    try:
        keyring.delete_password(SERVICE_NAME, name)
    except KeyringError:
        return False
    return True
