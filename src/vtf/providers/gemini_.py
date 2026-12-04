import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from PIL import Image

from vtf.config import InferenceParams, RunConfig, validate_endpoint_url
from vtf.providers.pricing import estimate_cost_usd
from vtf.providers.retry import call_with_retry
from vtf.schemas import ModelResponse
from vtf.secrets.redact import redact_structure, redact_text
from vtf.secrets.resolver import SecretResolver

DEFAULT_GEMINI_BASE_URL = "https://generativelanguage.googleapis.com"
GEMINI_ALLOWED_HOSTS: frozenset[str] = frozenset({"generativelanguage.googleapis.com"})


def _extract_gemini_finish_reason(response: Any) -> str | None:
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return None
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return None
    return str(getattr(reason, "value", reason))


class GeminiProvider:
    def __init__(
        self,
        model_id: str,
        *,
        config: RunConfig | None = None,
        secrets: SecretResolver | None = None,
        allowed_hosts: frozenset[str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.name = f"gemini:{model_id}"
        self._config = config or RunConfig()
        self._secrets = secrets or SecretResolver(
            vault_path=self._config.vault_path,
            env_mode=self._config.env,
        )
        candidate_url = self._config.gemini_base_url or DEFAULT_GEMINI_BASE_URL
        self._base_url = validate_endpoint_url(
            candidate_url,
            allowed_hosts=allowed_hosts or GEMINI_ALLOWED_HOSTS,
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
            secret = self._secrets.resolve_key("gemini")
            if secret is None:
                return ModelResponse(
                    provider="gemini",
                    model_id=self.model_id,
                    text="",
                    latency_ms=0.0,
                    error="Missing Gemini API key",
                )

            with Image.open(image_path) as img:
                sent_size = (img.width, img.height)
            image_bytes = image_path.read_bytes()

            http_options = types.HttpOptions(
                base_url=self._base_url,
                timeout=max(1, int(effective.timeout_s * 1000)),
            )
            client = genai.Client(
                api_key=secret.get_secret_value(),
                http_options=http_options,
            )
            gen_config = types.GenerateContentConfig(
                system_instruction=system,
                temperature=effective.temperature,
                max_output_tokens=effective.max_tokens,
            )
            contents: list[Any] = [
                types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
                question,
            ]

            result = call_with_retry(
                lambda: client.models.generate_content(
                    model=self.model_id,
                    contents=contents,
                    config=gen_config,
                ),
                max_retries=effective.max_retries,
            )
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            text = (getattr(result, "text", None) or "").strip()
            usage = getattr(result, "usage_metadata", None)
            in_tok = getattr(usage, "prompt_token_count", None) if usage else None
            out_tok = getattr(usage, "candidates_token_count", None) if usage else None
            finish_reason = _extract_gemini_finish_reason(result)
            raw_dump = result.model_dump() if hasattr(result, "model_dump") else {}
            cleaned_raw = redact_structure(raw_dump)
            return ModelResponse(
                provider="gemini",
                model_id=self.model_id,
                text=text,
                latency_ms=elapsed_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
                sent_image_size=sent_size,
                finish_reason=finish_reason,
                cost_usd=estimate_cost_usd("gemini", self.model_id, in_tok, out_tok),
                raw=cleaned_raw if isinstance(cleaned_raw, dict) else {},
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return ModelResponse(
                provider="gemini",
                model_id=self.model_id,
                text="",
                latency_ms=elapsed_ms,
                sent_image_size=sent_size,
                error=redact_text(f"{type(exc).__name__}: {exc}"),
            )
