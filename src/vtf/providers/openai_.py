import base64
import time
from pathlib import Path
from typing import Any

from openai import OpenAI
from PIL import Image

from vtf.config import InferenceParams, RunConfig, validate_endpoint_url
from vtf.providers.pricing import estimate_cost_usd
from vtf.providers.retry import call_with_retry
from vtf.schemas import ModelResponse
from vtf.secrets.redact import redact_structure, redact_text
from vtf.secrets.resolver import SecretResolver

DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
OPENAI_ALLOWED_HOSTS: frozenset[str] = frozenset({"api.openai.com"})
REASONING_MODEL_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4", "gpt-5")
NO_TEMPERATURE_PREFIXES: tuple[str, ...] = ("o1", "o3", "o4")


def _matches_prefix(model_id: str, prefixes: tuple[str, ...]) -> bool:
    normalized = model_id.strip().lower()
    return any(
        normalized == prefix or normalized.startswith(f"{prefix}-")
        for prefix in prefixes
    )


def _uses_max_completion_tokens(model_id: str) -> bool:
    return _matches_prefix(model_id, REASONING_MODEL_PREFIXES)


def _supports_temperature(model_id: str) -> bool:
    return not _matches_prefix(model_id, NO_TEMPERATURE_PREFIXES)


class OpenAIProvider:
    def __init__(
        self,
        model_id: str,
        *,
        config: RunConfig | None = None,
        secrets: SecretResolver | None = None,
        allowed_hosts: frozenset[str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.name = f"openai:{model_id}"
        self._config = config or RunConfig()
        self._secrets = secrets or SecretResolver(
            vault_path=self._config.vault_path,
            env_mode=self._config.env,
        )
        candidate_url = self._config.openai_base_url or DEFAULT_OPENAI_BASE_URL
        self._base_url = validate_endpoint_url(
            candidate_url,
            allowed_hosts=allowed_hosts or OPENAI_ALLOWED_HOSTS,
        )
        self.base_url = self._base_url

    def ask(
        self,
        image_path: Path,
        question: str,
        *,
        system: str | None = None,
        params: InferenceParams | None = None,
    ) -> ModelResponse:
        effective = params or self._config.inference_params()
        sent_size: tuple[int, int] | None = None
        start = time.perf_counter()
        try:
            secret = self._secrets.resolve_key("openai")
            if secret is None:
                return ModelResponse(
                    provider="openai",
                    model_id=self.model_id,
                    text="",
                    latency_ms=0.0,
                    error="Missing OpenAI API key",
                )

            with Image.open(image_path) as img:
                sent_size = (img.width, img.height)
            image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

            messages: list[dict[str, Any]] = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                        },
                    ],
                }
            )

            client = OpenAI(
                api_key=secret.get_secret_value(),
                base_url=self._base_url,
                timeout=effective.timeout_s,
                max_retries=0,
            )
            request_kwargs: dict[str, Any] = {
                "model": self.model_id,
                "messages": messages,
            }
            if _supports_temperature(self.model_id):
                request_kwargs["temperature"] = effective.temperature
            if _uses_max_completion_tokens(self.model_id):
                request_kwargs["max_completion_tokens"] = effective.max_tokens
            else:
                request_kwargs["max_tokens"] = effective.max_tokens

            completion = call_with_retry(
                lambda: client.chat.completions.create(**request_kwargs),
                max_retries=effective.max_retries,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            if not completion.choices:
                return ModelResponse(
                    provider="openai",
                    model_id=self.model_id,
                    text="",
                    latency_ms=elapsed_ms,
                    sent_image_size=sent_size,
                    error="OpenAI response contained no choices",
                )
            choice = completion.choices[0]
            text = (choice.message.content or "").strip()
            usage = completion.usage
            in_tok = usage.prompt_tokens if usage else None
            out_tok = usage.completion_tokens if usage else None
            raw_dump = completion.model_dump()
            cleaned_raw = redact_structure(raw_dump)
            return ModelResponse(
                provider="openai",
                model_id=self.model_id,
                text=text,
                latency_ms=elapsed_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                sent_image_size=sent_size,
                finish_reason=choice.finish_reason,
                cost_usd=estimate_cost_usd("openai", self.model_id, in_tok, out_tok),
                raw=cleaned_raw if isinstance(cleaned_raw, dict) else {},
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ModelResponse(
                provider="openai",
                model_id=self.model_id,
                text="",
                latency_ms=elapsed_ms,
                sent_image_size=sent_size,
                error=redact_text(f"{type(exc).__name__}: {exc}"),
            )
