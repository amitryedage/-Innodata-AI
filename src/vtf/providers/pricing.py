from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    input_per_1m_usd: float
    output_per_1m_usd: float


DEFAULT_PRICE_TABLE: tuple[tuple[str, str, ModelPrice], ...] = (
    ("openai", "gpt-4o-mini", ModelPrice(0.15, 0.60)),
    ("openai", "gpt-4o-audio", ModelPrice(2.50, 10.00)),
    ("openai", "gpt-4o", ModelPrice(2.50, 10.00)),
    ("openai", "gpt-4.1-nano", ModelPrice(0.10, 0.40)),
    ("openai", "gpt-4.1-mini", ModelPrice(0.40, 1.60)),
    ("openai", "gpt-4.1", ModelPrice(2.00, 8.00)),
    ("openai", "gpt-5-nano", ModelPrice(0.05, 0.40)),
    ("openai", "gpt-5-mini", ModelPrice(0.25, 2.00)),
    ("openai", "gpt-5", ModelPrice(1.25, 10.00)),
    ("openai", "o3-mini", ModelPrice(1.10, 4.40)),
    ("openai", "o4-mini", ModelPrice(1.10, 4.40)),
    ("anthropic", "claude-3-5-haiku", ModelPrice(0.80, 4.00)),
    ("anthropic", "claude-haiku-4", ModelPrice(1.00, 5.00)),
    ("anthropic", "claude-3-5-sonnet", ModelPrice(3.00, 15.00)),
    ("anthropic", "claude-sonnet-4", ModelPrice(3.00, 15.00)),
    ("anthropic", "claude-opus-4", ModelPrice(15.00, 75.00)),
    ("gemini", "gemini-2.0-flash", ModelPrice(0.10, 0.40)),
    ("gemini", "gemini-2.5-flash", ModelPrice(0.15, 0.60)),
    ("gemini", "gemini-2.5-pro", ModelPrice(1.25, 10.00)),
)


def lookup_model_price(provider: str, model_id: str) -> ModelPrice | None:
    norm_provider = provider.strip().lower()
    norm_model = model_id.strip().lower()
    candidates = [
        (prefix, price)
        for p_name, prefix, price in DEFAULT_PRICE_TABLE
        if p_name == norm_provider
        and (
            norm_model == prefix
            or norm_model.startswith(f"{prefix}-")
            or norm_model.startswith(f"{prefix}:")
        )
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda item: len(item[0]), reverse=True)
    return candidates[0][1]


def estimate_cost_usd(
    provider: str,
    model_id: str,
    input_tokens: int | None,
    output_tokens: int | None,
) -> float | None:
    if provider == "fake":
        return 0.0
    if input_tokens is None and output_tokens is None:
        return None
    price = lookup_model_price(provider, model_id)
    if price is None:
        return None
    in_cost = ((input_tokens or 0) / 1_000_000.0) * price.input_per_1m_usd
    out_cost = ((output_tokens or 0) / 1_000_000.0) * price.output_per_1m_usd
    return round(in_cost + out_cost, 8)
