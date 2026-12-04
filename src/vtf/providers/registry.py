from vtf.config import RunConfig
from vtf.providers.base import VisionProvider
from vtf.providers.fake import FakeProvider
from vtf.secrets.resolver import SecretResolver

AllowedHostsMap = frozenset[str] | dict[str, frozenset[str]]


def _resolve_vendor_hosts(
    vendor: str,
    default_hosts: frozenset[str],
    allowed_hosts: AllowedHostsMap | None,
) -> frozenset[str] | None:
    if allowed_hosts is None:
        return None
    if isinstance(allowed_hosts, dict):
        extra = allowed_hosts.get(vendor)
        return (default_hosts | extra) if extra else None
    return default_hosts | allowed_hosts


def build(
    spec: str,
    *,
    config: RunConfig | None = None,
    secrets: SecretResolver | None = None,
    allowed_hosts: AllowedHostsMap | None = None,
) -> VisionProvider:
    if ":" not in spec:
        raise ValueError(f"Expected 'provider:model_id', got {spec!r}")
    provider, model_id = spec.split(":", 1)
    if not provider or not model_id:
        raise ValueError(f"Expected non-empty 'provider:model_id', got {spec!r}")
    if provider == "openai":
        from vtf.providers.openai_ import OPENAI_ALLOWED_HOSTS, OpenAIProvider

        return OpenAIProvider(
            model_id,
            config=config,
            secrets=secrets,
            allowed_hosts=_resolve_vendor_hosts("openai", OPENAI_ALLOWED_HOSTS, allowed_hosts),
        )
    if provider == "anthropic":
        from vtf.providers.anthropic_ import ANTHROPIC_ALLOWED_HOSTS, AnthropicProvider

        return AnthropicProvider(
            model_id,
            config=config,
            secrets=secrets,
            allowed_hosts=_resolve_vendor_hosts(
                "anthropic",
                ANTHROPIC_ALLOWED_HOSTS,
                allowed_hosts,
            ),
        )
    if provider == "gemini":
        from vtf.providers.gemini_ import GEMINI_ALLOWED_HOSTS, GeminiProvider

        return GeminiProvider(
            model_id,
            config=config,
            secrets=secrets,
            allowed_hosts=_resolve_vendor_hosts("gemini", GEMINI_ALLOWED_HOSTS, allowed_hosts),
        )
    if provider == "fake":
        return FakeProvider(model_id)
    raise ValueError(f"Unknown provider: {provider}")
