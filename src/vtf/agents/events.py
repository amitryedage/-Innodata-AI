import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from vtf.agents.messages import HandoffEvent
from vtf.secrets.redact import redact_structure


def _to_json_value(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="json")
    if isinstance(obj, list):
        return [_to_json_value(item) for item in obj]
    if isinstance(obj, dict):
        return {str(k): _to_json_value(v) for k, v in obj.items()}
    return obj


def compute_payload_sha256(obj: Any) -> str:
    normalized = redact_structure(_to_json_value(obj))
    canonical = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class EventLogger:
    def __init__(self, events_path: Path, run_id: str) -> None:
        self._path = events_path
        self._run_id = run_id
        self._lock = threading.Lock()
        self._seq = 0
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if self._path.exists():
            for existing in load_events(self._path):
                if existing.seq > self._seq:
                    self._seq = existing.seq

    @property
    def path(self) -> Path:
        return self._path

    def log_handoff(
        self,
        *,
        from_agent: str,
        to_agent: str,
        message_type: str,
        input_obj: Any,
        output_obj: Any,
        task_id: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> HandoffEvent:
        in_hash = compute_payload_sha256(input_obj)
        out_hash = compute_payload_sha256(output_obj)
        safe_payload = redact_structure(payload if payload is not None else {})
        if not isinstance(safe_payload, dict):
            safe_payload = {"value": safe_payload}
        with self._lock:
            self._seq += 1
            event = HandoffEvent(
                seq=self._seq,
                timestamp=datetime.now(UTC).isoformat(),
                run_id=self._run_id,
                from_agent=from_agent,
                to_agent=to_agent,
                message_type=message_type,
                task_id=task_id,
                input_sha256=in_hash,
                output_sha256=out_hash,
                payload=safe_payload,
            )
            line = json.dumps(event.model_dump(mode="json"), allow_nan=False)
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(f"{line}\n")
        return event


def load_events(events_path: Path) -> list[HandoffEvent]:
    if not events_path.exists():
        return []
    events: list[HandoffEvent] = []
    with events_path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            text = raw.strip()
            if not text:
                continue
            try:
                events.append(HandoffEvent.model_validate_json(text))
            except Exception as exc:
                raise ValueError(f"Invalid event in {events_path}:{line_no}: {exc}") from exc
    return sorted(events, key=lambda ev: ev.seq)


def replay_task_lineage(events_path: Path, task_id: str) -> list[HandoffEvent]:
    events = load_events(events_path)
    return [ev for ev in events if ev.task_id == task_id]
