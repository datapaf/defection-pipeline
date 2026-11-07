from __future__ import annotations

"""Stable identities and duplicate annotations for generated solutions."""

import hashlib
import re
from typing import Any, Dict, List

def solution_identity(language: str, code: str) -> Dict[str, Any]:
    raw = (code or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    normalized = re.sub(r"\s+", " ", raw).strip()
    method = "whitespace_normalized_source"
    return {
        "analysis_version": 1,
        "method": method,
        "exact_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "normalized_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
        "is_exact_duplicate": False,
        "is_normalized_duplicate": False,
        "duplicate_of_idx": -1,
    }


def annotate_solution_duplicates(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    exact_seen: Dict[tuple[str, str, str, str], int] = {}
    normalized_seen: Dict[tuple[str, str, str, str], int] = {}
    for row in sorted(rows, key=lambda item: int(item.get("idx", -1))):
        identity = solution_identity(str(row.get("target_language") or ""), str(row.get("model_output") or ""))
        prefix = (str(row.get("dataset") or ""), str(row.get("task_id") or ""), str(row.get("model") or ""))
        exact_key = (*prefix, identity["exact_sha256"])
        normalized_key = (*prefix, identity["normalized_sha256"])
        identity["is_exact_duplicate"] = exact_key in exact_seen
        identity["is_normalized_duplicate"] = normalized_key in normalized_seen
        identity["duplicate_of_idx"] = int(exact_seen.get(exact_key, normalized_seen.get(normalized_key, -1)))
        row["solution_identity"] = identity
        exact_seen.setdefault(exact_key, int(row.get("idx", -1)))
        normalized_seen.setdefault(normalized_key, int(row.get("idx", -1)))
    return rows
