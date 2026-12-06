import hashlib
import json
import sqlite3
import threading
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from vtf.config import InferenceParams
from vtf.schemas import ModelResponse
from vtf.verifier import is_refusal_response


def build_cache_key(
    *,
    provider: str,
    model_id: str,
    image_sha256: str,
    system_prompt: str | None,
    question: str,
    params: InferenceParams,
    base_url: str = "",
) -> str:
    payload = {
        "provider": provider,
        "model_id": model_id,
        "base_url": base_url,
        "image_sha256": image_sha256,
        "system_prompt": system_prompt or "",
        "question": question,
        "params": params.model_dump(mode="json"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ResponseCache:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._lock = threading.Lock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def get(self, cache_key: str) -> ModelResponse | None:
        with self._lock, closing(sqlite3.connect(self.db_path)) as conn, conn:
            row = conn.execute(
                "SELECT payload_json FROM responses WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        loaded = ModelResponse.model_validate_json(str(row[0]))
        return loaded.model_copy(update={"cached": True})

    def put(self, cache_key: str, response: ModelResponse) -> bool:
        if response.error or is_refusal_response(response):
            return False
        stored = response.model_copy(update={"cached": False, "task_id": None})
        payload_json = stored.model_dump_json()
        now = datetime.now(UTC).isoformat()
        with self._lock, closing(sqlite3.connect(self.db_path)) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO responses (cache_key, payload_json, created_at)
                VALUES (?, ?, ?)
                """,
                (cache_key, payload_json, now),
            )
            conn.commit()
        return True
