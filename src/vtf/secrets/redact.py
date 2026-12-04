import base64
import logging
import re
import threading
import traceback
from typing import Any
from urllib.parse import parse_qsl, quote, urlparse, urlunparse

MASK = "***REDACTED***"

KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-ant-[A-Za-z0-9_-]{8,}"),
    re.compile(r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{8,}"),
)

SENSITIVE_HEADERS: frozenset[str] = frozenset(
    {"authorization", "x-api-key", "x-goog-api-key", "api-key", "x-auth-token"}
)
SENSITIVE_QUERY_PARAMS: frozenset[str] = frozenset(
    {"key", "api_key", "apikey", "token", "access_token"}
)

_SECRETS_LOCK = threading.Lock()
_REGISTERED_SECRETS: set[str] = set()


def register_secret(value: str) -> None:
    if len(value) >= 4:
        with _SECRETS_LOCK:
            _REGISTERED_SECRETS.add(value)


def clear_registered_secrets() -> None:
    with _SECRETS_LOCK:
        _REGISTERED_SECRETS.clear()


def snapshot_registered_secrets() -> set[str]:
    with _SECRETS_LOCK:
        return set(_REGISTERED_SECRETS)


def _secret_variants(secrets: set[str]) -> list[str]:
    variants: set[str] = set()
    for secret in secrets:
        if len(secret) < 4:
            continue
        variants.add(secret)
        variants.add(quote(secret, safe=""))
        encoded = base64.b64encode(secret.encode("utf-8")).decode("ascii")
        if len(encoded) >= 8:
            variants.add(encoded)
    return sorted(variants, key=len, reverse=True)


def redact_url(url: str) -> str:
    try:
        parsed = urlparse(url)
    except ValueError:
        if "?" in url:
            base, _ = url.split("?", 1)
            return f"{base}?{MASK}"
        return url
    if not parsed.query:
        return url
    pairs = parse_qsl(parsed.query, keep_blank_values=True)
    query = "&".join(
        f"{quote(k, safe='')}={MASK if k.lower() in SENSITIVE_QUERY_PARAMS else quote(v, safe='')}"
        for k, v in pairs
    )
    return urlunparse(parsed._replace(query=query))


def _redact_url_match(match: re.Match[str]) -> str:
    raw = match.group(0)
    stripped = raw.rstrip(",.;:)]}>")
    suffix = raw[len(stripped) :]
    return f"{redact_url(stripped)}{suffix}"


def redact_text(text: str, extra_secrets: set[str] | None = None) -> str:
    if not text:
        return text
    result = text
    combined = snapshot_registered_secrets()
    if extra_secrets:
        combined.update(extra_secrets)
    for variant in _secret_variants(combined):
        if variant in result:
            result = result.replace(variant, MASK)
    for pattern in KEY_PATTERNS:
        result = pattern.sub(MASK, result)
    if "http://" in result or "https://" in result:
        result = re.sub(r"https?://[^\s\"'<>]+", _redact_url_match, result)
    return result


def redact_structure(obj: Any, extra_secrets: set[str] | None = None) -> Any:
    if isinstance(obj, str):
        return redact_text(obj, extra_secrets=extra_secrets)
    if isinstance(obj, dict):
        sanitized: dict[Any, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in SENSITIVE_HEADERS:
                sanitized[k] = MASK
            else:
                sanitized[k] = redact_structure(v, extra_secrets=extra_secrets)
        return sanitized
    if isinstance(obj, list):
        return [redact_structure(item, extra_secrets=extra_secrets) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_structure(item, extra_secrets=extra_secrets) for item in obj)
    return obj


def format_safe_traceback(exc: BaseException, *, production: bool = False) -> str:
    if production:
        return redact_text(f"{type(exc).__name__}: {exc}")
    raw_trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return redact_text(raw_trace)


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if record.args:
            if isinstance(record.args, dict):
                record.args = {k: redact_structure(v) for k, v in record.args.items()}
            elif isinstance(record.args, tuple):
                record.args = tuple(redact_structure(arg) for arg in record.args)
            else:
                record.args = redact_structure(record.args)
        if record.exc_info and record.exc_info[1] is not None:
            record.exc_text = format_safe_traceback(record.exc_info[1])
            record.exc_info = None
        return True


def install_redaction_filter(logger: logging.Logger | None = None) -> RedactingFilter:
    target = logger or logging.getLogger()
    for existing in target.filters:
        if isinstance(existing, RedactingFilter):
            return existing
    filt = RedactingFilter()
    target.addFilter(filt)
    for handler in target.handlers:
        handler.addFilter(filt)
    return filt
