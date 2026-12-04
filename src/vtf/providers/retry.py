import random
import time
from collections.abc import Callable

RETRYABLE_CLASS_NAMES: frozenset[str] = frozenset(
    {
        "RateLimitError",
        "APITimeoutError",
        "APIConnectionError",
        "InternalServerError",
        "ServiceUnavailableError",
        "ResourceExhausted",
    }
)


def is_retryable_exception(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "code", None)
    if isinstance(status, int):
        if status == 429 or 500 <= status < 600:
            return True
        if 400 <= status < 500:
            return False
    if isinstance(exc, TimeoutError | ConnectionError):
        return True
    return type(exc).__name__ in RETRYABLE_CLASS_NAMES


def call_with_retry[TResult](
    fn: Callable[[], TResult],
    *,
    max_retries: int,
    base_delay_s: float = 0.5,
    max_delay_s: float = 16.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> TResult:
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            if attempt >= max_retries or not is_retryable_exception(exc):
                raise
            delay = min(max_delay_s, base_delay_s * (2**attempt))
            jitter = random.uniform(0.0, delay * 0.25)
            sleep_fn(delay + jitter)
            attempt += 1
