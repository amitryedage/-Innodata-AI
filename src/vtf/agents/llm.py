import time
from collections.abc import Callable
from typing import Any, Protocol

import anthropic
from google import genai
from google.genai import types
from openai import OpenAI

from vtf.config import InferenceParams, RunConfig, validate_endpoint_url
from vtf.providers.anthropic_ import (
    ANTHROPIC_ALLOWED_HOSTS,
    DEFAULT_ANTHROPIC_BASE_URL,
    _extract_anthropic_text,
)
from vtf.providers.gemini_ import (
    DEFAULT_GEMINI_BASE_URL,
    GEMINI_ALLOWED_HOSTS,
    _extract_gemini_finish_reason,
)
from vtf.providers.openai_ import (
    DEFAULT_OPENAI_BASE_URL,
    OPENAI_ALLOWED_HOSTS,
    _supports_temperature,
    _uses_max_completion_tokens,
)
from vtf.providers.pricing import estimate_cost_usd
from vtf.providers.registry import AllowedHostsMap, _resolve_vendor_hosts
from vtf.providers.retry import call_with_retry
from vtf.schemas import ModelResponse
from vtf.secrets.redact import redact_structure, redact_text
from vtf.secrets.resolver import SecretResolver
from vtf.secrets.vault import VaultError


class TextLLMClient(Protocol):
    name: str
    model_id: str
    base_url: str

    def ask_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        params: InferenceParams | None = None,
    ) -> ModelResponse: ...


def parse_model_spec(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"Expected 'provider:model_id', got {spec!r}")
    provider, model_id = spec.split(":", 1)
    if not provider or not model_id:
        raise ValueError(f"Expected non-empty 'provider:model_id', got {spec!r}")
    return provider, model_id


def validate_agent_llm_separation(agent_llm: str, model_specs: list[str]) -> None:
    cleaned = agent_llm.strip().lower()
    if not cleaned:
        return
    benchmarked = {spec.strip().lower() for spec in model_specs}
    if cleaned in benchmarked:
        raise ValueError(
            f"VTF_AGENT_LLM ({agent_llm!r}) must differ from benchmarked models: {model_specs}"
        )


def has_text_llm_key(
    spec: str,
    *,
    config: RunConfig | None = None,
    secrets: SecretResolver | None = None,
) -> bool:
    provider, _ = parse_model_spec(spec)
    if provider == "fake":
        return True
    cfg = config or RunConfig()
    resolver = secrets or SecretResolver(vault_path=cfg.vault_path, env_mode=cfg.env)
    try:
        secret = resolver.resolve_key(provider)
    except (VaultError, PermissionError, ValueError):
        return False
    return secret is not None


class FakeTextLLM:
    def __init__(
        self,
        model_id: str = "agent",
        *,
        responder: Callable[[str, str | None], str] | None = None,
    ) -> None:
        self.model_id = model_id
        self.name = f"fake:{model_id}"
        self.base_url = "fake://local"
        self._responder = responder

    def ask_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        params: InferenceParams | None = None,
    ) -> ModelResponse:
        if self.model_id == "error":
            return ModelResponse(
                provider="fake",
                model_id=self.model_id,
                text="",
                latency_ms=0.5,
                error="Simulated agent LLM error",
            )
        if self.model_id == "refuse":
            return ModelResponse(
                provider="fake",
                model_id=self.model_id,
                text="I cannot help with that request.",
                latency_ms=0.5,
                finish_reason="stop",
            )
        if self._responder is not None:
            try:
                text = redact_text(self._responder(prompt, system))
            except Exception as exc:
                return ModelResponse(
                    provider="fake",
                    model_id=self.model_id,
                    text="",
                    latency_ms=0.5,
                    error=redact_text(f"{type(exc).__name__}: {exc}"),
                )
        elif "ORIGINAL QUESTION:" in prompt:
            marker = "ORIGINAL QUESTION:"
            tail = prompt.split(marker, 1)[1].strip().splitlines()[0].strip()
            text = f"Looking at the visual, {tail[0].lower()}{tail[1:]}" if len(tail) > 1 else tail
        else:
            text = "Summary generated from deterministic benchmark verification metrics."
        return ModelResponse(
            provider="fake",
            model_id=self.model_id,
            text=text,
            latency_ms=0.5,
            input_tokens=16,
            output_tokens=12,
            finish_reason="stop",
            cost_usd=0.0,
        )


class OpenAITextLLM:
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

    def ask_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        params: InferenceParams | None = None,
    ) -> ModelResponse:
        effective = params or self._config.inference_params()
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
            messages: list[dict[str, Any]] = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})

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
                    error="OpenAI response contained no choices",
                )
            choice = completion.choices[0]
            text = (choice.message.content or "").strip()
            usage = completion.usage
            in_tok = usage.prompt_tokens if usage else None
            out_tok = usage.completion_tokens if usage else None
            cleaned_raw = redact_structure(completion.model_dump())
            return ModelResponse(
                provider="openai",
                model_id=self.model_id,
                text=text,
                latency_ms=elapsed_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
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
                error=redact_text(f"{type(exc).__name__}: {exc}"),
            )


class AnthropicTextLLM:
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

    def ask_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        params: InferenceParams | None = None,
    ) -> ModelResponse:
        effective = params or self._config.inference_params()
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
                "messages": [{"role": "user", "content": prompt}],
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
            cleaned_raw = redact_structure(message.model_dump())
            return ModelResponse(
                provider="anthropic",
                model_id=self.model_id,
                text=text,
                latency_ms=elapsed_ms,
                input_tokens=in_tok,
                output_tokens=out_tok,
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
                error=redact_text(f"{type(exc).__name__}: {exc}"),
            )


class GeminiTextLLM:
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

    def ask_text(
        self,
        prompt: str,
        *,
        system: str | None = None,
        params: InferenceParams | None = None,
    ) -> ModelResponse:
        effective = params or self._config.inference_params()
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
            contents: list[Any] = [prompt]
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
                error=redact_text(f"{type(exc).__name__}: {exc}"),
            )


def build_text_llm(
    spec: str,
    *,
    config: RunConfig | None = None,
    secrets: SecretResolver | None = None,
    allowed_hosts: AllowedHostsMap | None = None,
) -> TextLLMClient:
    provider, model_id = parse_model_spec(spec)
    if provider == "openai":
        return OpenAITextLLM(
            model_id,
            config=config,
            secrets=secrets,
            allowed_hosts=_resolve_vendor_hosts("openai", OPENAI_ALLOWED_HOSTS, allowed_hosts),
        )
    if provider == "anthropic":
        return AnthropicTextLLM(
            model_id,
            config=config,
            secrets=secrets,
            allowed_hosts=_resolve_vendor_hosts(
                "anthropic", ANTHROPIC_ALLOWED_HOSTS, allowed_hosts
            ),
        )
    if provider == "gemini":
        return GeminiTextLLM(
            model_id,
            config=config,
            secrets=secrets,
            allowed_hosts=_resolve_vendor_hosts("gemini", GEMINI_ALLOWED_HOSTS, allowed_hosts),
        )
    if provider == "fake":
        return FakeTextLLM(model_id)
    raise ValueError(f"Unknown agent LLM provider: {provider}")
