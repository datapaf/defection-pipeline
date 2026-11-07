from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List

from defection_agents.provenance import sidecar_path


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _counts(values: Iterable[Any]) -> Dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def _sum_named_counts(groups: Iterable[Iterable[Dict[str, Any]]]) -> Dict[str, int]:
    totals: Counter[str] = Counter()
    for group in groups:
        for item in group:
            if item.get("name"):
                totals[str(item["name"])] += int(item.get("count") or 0)
    return dict(sorted(totals.items()))


def write_run_report(output_path: Path, rows: List[Dict[str, Any]]) -> tuple[Path, Path]:
    tasks = _read_jsonl(sidecar_path(output_path, "task_outcomes.jsonl"))
    cases = _read_jsonl(sidecar_path(output_path, "test_cases.jsonl"))
    attempts = _read_jsonl(sidecar_path(output_path, "sample_attempts.jsonl"))
    manifest_path = sidecar_path(output_path, "run_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    translation_config = ((manifest.get("config") or {}).get("prompt_translation") or {})
    translator_model = str(translation_config.get("model") or "")
    reviewer_model = str(translation_config.get("reviewer_model") or translator_model)
    methodology_warnings = []
    if translator_model and reviewer_model == translator_model:
        methodology_warnings.append("TRANSLATOR_AND_REVIEWER_USE_SAME_MODEL")
    duplicate_count = sum(bool((row.get("solution_identity") or {}).get("is_normalized_duplicate")) for row in rows)
    report = {
        "dataset_rows": len(rows),
        "unique_normalized_solutions": len(rows) - duplicate_count,
        "normalized_duplicate_rows": duplicate_count,
        "rows_by_dataset": _counts(row.get("dataset") for row in rows),
        "final_correctness": _counts(row.get("final_correctness_status") for row in rows),
        "execution_status": _counts(row.get("model_output_execution_status") for row in rows),
        "task_outcomes": _counts(task.get("status") for task in tasks),
        "task_reason_codes": _counts(task.get("reason_code") for task in tasks if task.get("reason_code")),
        "test_case_origins": _counts(case.get("origin") for case in cases if case.get("origin")),
        "test_case_verification": _counts(case.get("verification_status") for case in cases),
        "sample_attempt_decisions": _counts(attempt.get("decision") for attempt in attempts),
        "sample_attempt_reason_codes": _counts(attempt.get("reason_code") for attempt in attempts),
        "go_ast_difference_categories": _counts(
            category
            for row in rows
            for category in (row.get("go_ast_analysis") or {}).get("difference_categories", [])
        ),
        "differential_case_reason_codes": _sum_named_counts(
            (row.get("differential_summary") or {}).get("reason_code_counts", [])
            for row in rows
        ),
        "agent_sampler_attempts": sum(
            1
            for attempt in attempts
            if (attempt.get("sampler_transformation_analysis") or {}).get("mode")
            == "agent_only_no_manual_transformation"
        ),
        "translator_model": translator_model,
        "reviewer_model": reviewer_model,
        "methodology_warnings": methodology_warnings,
    }
    json_path = sidecar_path(output_path, "report.json")
    md_path = sidecar_path(output_path, "report.md")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Pipeline run report", ""]
    for key, value in report.items():
        lines.extend([f"## {key.replace('_', ' ').title()}", ""])
        if isinstance(value, dict):
            lines.extend(f"- `{name}`: {count}" for name, count in value.items())
            if not value:
                lines.append("- none")
        else:
            lines.append(str(value))
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path
