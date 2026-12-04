from pathlib import Path
from typing import Protocol

from vtf.config import InferenceParams
from vtf.schemas import ModelResponse


class VisionProvider(Protocol):
    name: str

    def ask(
        self,
        image_path: Path,
        question: str,
        *,
        system: str | None = None,
        params: InferenceParams | None = None,
    ) -> ModelResponse: ...
