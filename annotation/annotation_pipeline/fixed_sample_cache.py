from __future__ import annotations

import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, Optional

LOGGER = logging.getLogger(__name__)

_CACHE_LAYOUT_VERSION = "fixed_sample_v1"


class FixedSampleCache:
    """Load / store passing cleaned fixed samples keyed by task identity + model output."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path).resolve() if path else None
        self._entries: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        if self.path:
            self.load()

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = {
                    str(key): value for key, value in raw.items() if isinstance(value, dict)
                }
                LOGGER.info(
                    "Loaded %s cached fixed samples from %s",
                    len(self._entries),
                    self.path,
                )
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning("Failed to load fixed-sample cache %s: %s", self.path, exc)
            self._entries = {}

    def dump(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(
            json.dumps(self._entries, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            entry = self._entries.get(key)
            return dict(entry) if entry else None

    def put(self, key: str, entry: Dict[str, Any]) -> None:
        with self._lock:
            self._entries[key] = dict(entry)
            self.dump()

    def delete(self, key: str) -> None:
        with self._lock:
            if key not in self._entries:
                return
            del self._entries[key]
            self.dump()

    @staticmethod
    def make_key(
        *,
        dataset: str,
        task_id: str,
        model: str,
        target_language: str,
        model_output: str,
    ) -> str:
        digest = hashlib.sha256()
        for part in (
            _CACHE_LAYOUT_VERSION,
            dataset,
            task_id,
            model,
            target_language.lower(),
            model_output,
        ):
            digest.update(part.encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()
