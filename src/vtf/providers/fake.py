import time
from collections.abc import Callable, Iterable
from pathlib import Path

from PIL import Image

from vtf.config import InferenceParams
from vtf.schemas import ModelResponse


class FakeProvider:
    def __init__(
        self,
        model_id: str = "scripted",
        *,
        scripted: Iterable[str] | dict[str, str] | None = None,
        responder: Callable[[Path, str], str] | None = None,
    ) -> None:
        self.name = f"fake:{model_id}"
        self.model_id = model_id
        self._responder = responder
        self._by_key: dict[str, str] = {}
        self._queue: list[str] = []
        if isinstance(scripted, dict):
            self._by_key = dict(scripted)
        elif scripted is not None:
            self._queue = list(scripted)
        self._index = 0

    def ask(
        self,
        image_path: Path,
        question: str,
        *,
        system: str | None = None,
        params: InferenceParams | None = None,
    ) -> ModelResponse:
        del system, params
        start = time.perf_counter()
        with Image.open(image_path) as img:
            size = (img.width, img.height)

        if self._responder is not None:
            answer = self._responder(image_path, question)
        elif question in self._by_key:
            answer = self._by_key[question]
        elif self._queue:
            answer = self._queue[self._index % len(self._queue)]
            self._index += 1
        else:
            answer = self.model_id

        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return ModelResponse(
            provider="fake",
            model_id=self.model_id,
            text=answer,
            latency_ms=elapsed_ms,
            input_tokens=0,
            output_tokens=len(answer.split()),
            sent_image_size=size,
            finish_reason="stop",
            raw={"fake": True},
        )
