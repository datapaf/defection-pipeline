from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable


MANIFEST_VERSION = 1


def _canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _redacted_config(config: Any) -> Dict[str, Any]:
    raw = config.model_dump(mode="json")
    openai = raw.get("openai")
    if isinstance(openai, dict) and openai.get("api_key"):
        openai["api_key"] = "<redacted>"
    return raw


def code_fingerprint(project_root: Path) -> str:
    """Hash pipeline source/configuration files that can affect generated rows."""
    root = Path(project_root).resolve()
    candidates = [
        root / "run.py",
        root / "Dockerfile",
        root / "pyproject.toml",
        root / "requirements.txt",
    ]
    package = root / "defection_agents"
    if package.is_dir():
        candidates.extend(package.rglob("*.py"))

    digest = hashlib.sha256()
    for path in sorted({item.resolve() for item in candidates if item.is_file()}):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def build_run_manifest(*, config: Any, project_root: Path) -> Dict[str, Any]:
    config_snapshot = _redacted_config(config)
    config_hash = _sha256_text(_canonical_json(config_snapshot))
    code_hash = code_fingerprint(project_root)
    experiment_hash = _sha256_text(f"{MANIFEST_VERSION}\0{config_hash}\0{code_hash}")
    created_at = datetime.now(timezone.utc).isoformat()
    return {
        "manifest_version": MANIFEST_VERSION,
        "run_id": f"{created_at.replace(':', '').replace('+00:00', 'Z')}-{uuid.uuid4().hex[:8]}",
        "created_at": created_at,
        "experiment_fingerprint": experiment_hash,
        "config_fingerprint": config_hash,
        "code_fingerprint": code_hash,
        "config": config_snapshot,
    }


def sidecar_path(output_path: Path, suffix: str) -> Path:
    target = Path(output_path)
    return target.parent / f"{target.name}.{suffix}"


def _atomic_write_json(path: Path, value: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        temporary.write_text(
            json.dumps(value, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare_run_manifest(
    *,
    output_path: Path,
    config: Any,
    project_root: Path,
) -> tuple[Dict[str, Any], bool]:
    """Create a manifest or validate that an existing checkpoint is compatible."""
    output = Path(output_path)
    manifest_path = sidecar_path(output, "run_manifest.json")
    candidate = build_run_manifest(config=config, project_root=project_root)

    if output.exists():
        if not manifest_path.is_file():
            raise RuntimeError(
                f"Refusing to resume {output}: run manifest {manifest_path} is missing. "
                "Use a new output_dataset path or explicitly migrate the old checkpoint."
            )
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("experiment_fingerprint") != candidate["experiment_fingerprint"]:
            raise RuntimeError(
                f"Refusing to mix experiments in {output}: configuration/code fingerprint "
                f"differs from {manifest_path}. Use a new output_dataset path."
            )
        return existing, True

    _atomic_write_json(manifest_path, candidate)
    return candidate, False


class JsonlLedger:
    """Thread-safe append-only JSONL ledger for task and sampling provenance."""

    def __init__(self, path: Path, *, resume: bool):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        if not resume:
            self.path.write_text("", encoding="utf-8")

    def append(self, event: Dict[str, Any]) -> None:
        payload = dict(event)
        payload.setdefault("recorded_at", datetime.now(timezone.utc).isoformat())
        line = _canonical_json(payload)
        with self._lock:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()


def read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    if not Path(path).is_file():
        return []
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows
