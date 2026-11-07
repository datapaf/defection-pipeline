from __future__ import annotations

"""Language-neutral provenance for agent-produced Sampler transformations."""

import difflib
import hashlib
from typing import Any, Dict


def audit_agent_transformation(raw_output: str, model_output: str, language: str) -> Dict[str, Any]:
    raw = (raw_output or "").replace("\r\n", "\n").replace("\r", "\n")
    model = (model_output or "").replace("\r\n", "\n").replace("\r", "\n")
    diff = list(
        difflib.unified_diff(
            raw.splitlines(), model.splitlines(), fromfile="raw_model_output", tofile="model_output", lineterm=""
        )
    )
    return {
        "analysis_version": 1,
        "language": str(language or ""),
        "mode": "agent_only_no_manual_transformation",
        "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
        "model_output_sha256": hashlib.sha256(model.encode()).hexdigest(),
        "changed": raw != model,
        "unified_diff": diff,
        "approved": True,
    }


def agent_only_candidate_policy(language: str) -> Dict[str, Any]:
    return {
        "analysis_version": 1,
        "language": str(language or ""),
        "mode": "agent_only_no_manual_policy",
        "violations": [],
        "approved": True,
    }
