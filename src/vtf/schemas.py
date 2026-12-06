from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, TypeAdapter

AnswerType = Literal["label", "number", "choice", "boolean"]
AnswerValue = StrictBool | int | float | str
ToleranceMode = Literal["absolute", "relative"]
VerdictOutcome = Literal["correct", "incorrect", "unparseable", "refused", "error"]


class GeneratedVisual(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    generator_version: str = "1.0"
    task_id: str
    family: str
    skill: str
    difficulty: dict[str, Any]
    seed: int
    image_path: str
    image_sha256: str
    image_size: tuple[int, int]
    data: dict[str, Any]
    legacy_bar_argmax: bool = False


class Task(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    schema_version: str = "1.0"
    generator_version: str = "1.0"
    task_id: str
    family: str
    skill: str
    difficulty: dict[str, Any]
    seed: int
    image_path: str
    image_sha256: str
    image_size: tuple[int, int]
    data: dict[str, Any]
    question: str
    answer_type: AnswerType
    choices: list[str] | None = None
    correct_answer: AnswerValue
    tolerance: float | None = None
    tolerance_mode: ToleranceMode | None = None
    unit_scale: float = 1.0


class ModelResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    task_id: str | None = None
    provider: str
    model_id: str
    text: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    sent_image_size: tuple[int, int] | None = None
    finish_reason: str | None = None
    cost_usd: float | None = None
    cached: bool = False
    error: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class Verdict(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    task_id: str
    provider: str
    model_id: str
    outcome: VerdictOutcome
    correct: bool
    parsed_answer: AnswerValue | None = None
    expected_answer: AnswerValue
    raw_text: str
    reason: str | None = None


def write_jsonl(path: Path, items: list[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [item.model_dump_json() for item in items]
    payload = ("\n".join(lines) + "\n") if lines else ""
    path.write_text(payload, encoding="utf-8")


def read_jsonl[TModel: BaseModel](path: Path, model_cls: type[TModel]) -> list[TModel]:
    if not path.exists():
        return []
    adapter = TypeAdapter(model_cls)
    records: list[TModel] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped:
            records.append(adapter.validate_json(stripped))
    return records
