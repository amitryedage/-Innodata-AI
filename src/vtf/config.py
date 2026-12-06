from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ALLOWED_HOSTS: frozenset[str] = frozenset(
    {
        "api.openai.com",
        "api.anthropic.com",
        "generativelanguage.googleapis.com",
    }
)


class InferenceParams(BaseModel):
    temperature: float = 0.0
    max_tokens: int = 300
    timeout_s: float = 60.0
    max_retries: int = 3
    reasoning_budget: int | None = None


class RunConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="VTF_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "prod"] = "dev"
    models: str = ""
    agent_llm: str = ""
    temperature: float = 0.0
    max_tokens: int = 300
    timeout_s: float = 60.0
    max_retries: int = 3
    seed: int = 42
    concurrency: int = 4
    max_cost_usd: float | None = None
    vault_path: Path = Field(default=Path(".vtf/secrets.vault"))
    cache_path: Path = Field(default=Path(".vtf/cache.sqlite"))
    runs_dir: Path = Field(default=Path("runs"))
    economy_config_path: Path = Field(default=Path("economy.toml"))
    openai_base_url: str | None = None
    anthropic_base_url: str | None = None
    gemini_base_url: str | None = None

    def model_specs(self) -> list[str]:
        return [item.strip() for item in self.models.split(",") if item.strip()]

    def inference_params(self) -> InferenceParams:
        return InferenceParams(
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
        )


def validate_endpoint_url(
    url: str,
    *,
    allowed_hosts: frozenset[str] = DEFAULT_ALLOWED_HOSTS,
) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if not host or host not in allowed_hosts:
        raise ValueError(f"Endpoint host {host!r} is not in the allowed host list")
    is_local = host in {"localhost", "127.0.0.1"}
    if parsed.scheme != "https" and not (is_local and parsed.scheme == "http"):
        raise ValueError(f"Unsafe URL scheme {parsed.scheme!r} for host {host!r}")
    return url
