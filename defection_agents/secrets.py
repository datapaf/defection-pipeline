from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional


_PLACEHOLDER_MARKERS = (
    "REPLACE_WITH_YOUR_OPENAI_API_KEY",
    "YOUR_OPENAI_API_KEY",
    "sk-...",
)


def _candidate_paths(
    api_key_path: str | Path,
    *,
    repo_root: Optional[Path] = None,
) -> List[Path]:
    path = Path(api_key_path).expanduser()
    if path.is_absolute():
        return [path.resolve()]

    candidates: List[Path] = [(Path.cwd() / path).resolve()]
    if repo_root is not None:
        root = Path(repo_root).resolve()
        candidates.append((root / path).resolve())
        candidates.append((root.parent / path).resolve())

    unique: List[Path] = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key in seen:
            continue
        seen.add(key)
        unique.append(candidate)
    return unique


def load_openai_api_key_optional(
    api_key_path: str | Path,
    *,
    repo_root: Optional[Path] = None,
    default: Optional[str] = None,
) -> Optional[str]:
    env_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if env_key:
        return env_key

    candidates = _candidate_paths(api_key_path, repo_root=repo_root)
    path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None:
        return default

    raw = path.read_text(encoding="utf-8")
    key = ""
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        key = stripped
        break

    if not key or key in _PLACEHOLDER_MARKERS:
        return default
    return key


def resolve_workdir_path(
    path_value: str | Path,
    *,
    repo_root: Optional[Path] = None,
) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()

    cwd_candidate = (Path.cwd() / path).resolve()
    if cwd_candidate.exists() or repo_root is None:
        return cwd_candidate

    root = Path(repo_root).resolve()
    package_root = root.parent if root.name == "configs" else root
    return (package_root / path).resolve()
