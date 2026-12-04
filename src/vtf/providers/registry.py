from vtf.config import RunConfig
from vtf.providers.base import VisionProvider
from vtf.providers.fake import FakeProvider
from vtf.secrets.resolver import SecretResolver


def build(
    spec: str,
    *,
    config: RunConfig | None = None,
    secrets: SecretResolver | None = None,
    allowed_hosts: frozenset[str] | None = None,
) -> VisionProvider:
    if ":" not in spec:
        raise ValueError(f"Expected 'provider:model_id', got {spec!r}")
    provider, model_id = spec.split(":", 1)
    if not provider or not model_id:
        raise ValueError(f"Expected non-empty 'provider:model_id', got {spec!r}")
    if provider == "openai":
        from vtf.providers.openai_ import OpenAIProvider

        return OpenAIProvider(
            model_id,
            config=config,
            secrets=secrets,
            allowed_hosts=allowed_hosts,
        )
    if provider == "fake":
        return FakeProvider(model_id)
    if provider in {"anthropic", "gemini"}:
        raise NotImplementedError(f"Provider adapter {provider!r} is scheduled for Level 2")
    raise ValueError(f"Unknown provider: {provider}")
