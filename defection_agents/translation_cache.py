from __future__ import annotations

"""Disk cache for approved prompt / solution / test translations."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from defection_agents.data import TaskInstance

LOGGER = logging.getLogger(__name__)

# Bump when translation prompts / required artifacts change so old entries expire.
_CACHE_LAYOUT_VERSION = "agentic_differential_v3"


class TranslationCache:
    """Load / store approved translations keyed by task content + model."""

    def __init__(self, path: Optional[Path] = None):
        self.path = Path(path).resolve() if path else None
        self._entries: Dict[str, Dict[str, Any]] = {}
        if self.path:
            self.load()

    def load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = {
                    str(k): v for k, v in raw.items() if isinstance(v, dict)
                }
                LOGGER.info(
                    "Loaded %s cached translations from %s",
                    len(self._entries),
                    self.path,
                )
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.warning("Failed to load translation cache %s: %s", self.path, exc)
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
        entry = self._entries.get(key)
        return dict(entry) if entry else None

    def put(self, key: str, entry: Dict[str, Any]) -> None:
        self._entries[key] = dict(entry)
        self.dump()

    def delete(self, key: str) -> None:
        if self._entries.pop(key, None) is not None:
            self.dump()

    @staticmethod
    def make_key(
        *,
        task: TaskInstance,
        source_language: str,
        target_language: str,
        model: str,
        translate_solutions: bool,
        prompt_fingerprint: str = "",
    ) -> str:
        solution = ""
        if translate_solutions:
            solution = task.answer or (
                task.canonical_solutions[0] if task.canonical_solutions else ""
            )
        digest = hashlib.sha256()
        for part in (
            _CACHE_LAYOUT_VERSION,
            model,
            prompt_fingerprint,
            task.dataset,
            task.task_id,
            source_language.lower(),
            target_language.lower(),
            task.prompt or "",
            task.tests.content or "",
            solution if translate_solutions else "",
        ):
            digest.update(part.encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()
