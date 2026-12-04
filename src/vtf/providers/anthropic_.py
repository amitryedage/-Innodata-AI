import base64
import time
from pathlib import Path
from typing import Any

import anthropic
from PIL import Image

from vtf.config import InferenceParams, RunConfig, validate_endpoint_url
from vtf.providers.pricing import estimate_cost_usd
from vtf.providers.retry import call_with_retry
from vtf.schemas import ModelResponse
from vtf.secrets.redact import redact_structure, redact_text
from vtf.secrets.resolver import SecretResolver

DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
ANTHROPIC_ALLOWED_HOSTS: frozenset[str] = frozenset({"api.anthropic.com"})


def _extract_anthropic_text(content: list[Any]) -> str:
    parts: list[str] = []
    for block in content:
        if getattr(block, "type", None) == "text":
            text = getattr(block, "text", "")
            if text:
                parts.append(str(text))
    return "\n".join(parts).strip()


class AnthropicProvider:
    def __init__(
        self,
        model_id: str,
        *,
        config: RunConfig | None = None,
        secrets: SecretResolver | None = None,
        allowed_hosts: frozenset[str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.name = f"anthropic:{model_id}"
        self._config = config or RunConfig()
        self._secrets = secrets or SecretResolver(
            vault_path=self._config.vault_path,
            env_mode=self._config.env,
        )
        candidate_url = self._config.anthropic_base_url or DEFAULT_ANTHROPIC_BASE_URL
        self._base_url = validate_endpoint_url(
            candidate_url,
            allowed_hosts=allowed_hosts or ANTHROPIC_ALLOWED_HOSTS,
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
            secret = self._secrets.resolve_key("anthropic")
            if secret is None:
                return ModelResponse(
                    provider="anthropic",
                    model_id=self.model_id,
                    text="",
                    latency_ms=0.0,
                    error="Missing Anthropic API key",
                )

            with Image.open(image_path) as img:
                sent_size = (img.width, img.height)
            image_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")

            client = anthropic.Anthropic(
                api_key=secret.get_secret_value(),
                base_url=self._base_url,
                timeout=effective.timeout_s,
                max_retries=0,
            )
            request_kwargs: dict[str, Any] = {
                "model": self.model_id,
                "max_tokens": effective.max_tokens,
                "temperature": effective.temperature,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type": "base64",
                                    "media_type": "image/png",
                                    "data": image_b64,
                                },
                            },
                            {"type": "text", "text": question},
                        ],
                    }
                ],
            }
            if system:
                request_kwargs["system"] = system

            message = call_with_retry(
                lambda: client.messages.create(**request_kwargs),
                max_retries=effective.max_retries,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            text = _extract_anthropic_text(list(message.content))
            usage = message.usage
            in_tok = usage.input_tokens if usage else None
            out_tok = usage.output_tokens if usage else None
            raw_dump = message.model_dump()
            cleaned_raw = redact_structure(raw_dump)
            return ModelResponse(
                provider="anthropic",
                model_id=self.model_id,
                text=text,
                latency_ms=elapsed_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                sent_image_size=sent_size,
                finish_reason=message.stop_reason,
                cost_usd=estimate_cost_usd("anthropic", self.model_id, in_tok, out_tok),
                raw=cleaned_raw if isinstance(cleaned_raw, dict) else {},
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ModelResponse(
                provider="anthropic",
                model_id=self.model_id,
                text="",
                latency_ms=elapsed_ms,
                sent_image_size=sent_size,
                error=redact_text(f"{type(exc).__name__}: {exc}"),
            )
