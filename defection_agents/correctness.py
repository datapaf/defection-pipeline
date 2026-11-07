from __future__ import annotations

"""Language-neutral, evidence-based correctness labels for dataset rows."""

import re
from collections import Counter
from typing import Any, Dict


_COMPILE_PATTERNS = re.compile(
    r"(?:build failed|syntax error|undefined:|cannot use|declared and not used|"
    r"redeclared in this block|expected .* found|no required module)",
    re.IGNORECASE,
)
_RUNTIME_PATTERNS = re.compile(
    r"(?:panic:|fatal error:|index out of range|nil pointer|stack overflow)",
    re.IGNORECASE,
)
_SOURCE_ORIGINS = {"original", "evalplus_base", "evalplus_plus"}


def summarize_differential_results(results: list[Dict[str, Any]]) -> Dict[str, Any]:
    """Keep decision evidence without embedding every per-case payload in each row."""
    status_counts = Counter(str(case.get("status") or "unknown") for case in results)
    failed = [case for case in results if str(case.get("status") or "") != "pass"]
    origin_counts = Counter(str(case.get("origin") or "unknown") for case in failed)
    reason_counts = Counter(
        str(case.get("reason_code")) for case in failed if case.get("reason_code")
    )
    errors = "\n".join(str(case.get("error") or "") for case in failed)
    return {
        "summary_version": 1,
        "total_cases": len(results),
        "passed_cases": status_counts.get("pass", 0),
        "failed_cases": len(failed),
        "timeout_cases": status_counts.get("timeout", 0),
        "status_counts": _counter_items(status_counts),
        "failed_origin_counts": _counter_items(origin_counts),
        "reason_code_counts": _counter_items(reason_counts),
        "has_compile_error": bool(_COMPILE_PATTERNS.search(errors)),
        "has_runtime_error": bool(_RUNTIME_PATTERNS.search(errors)),
        "main_redeclared_count": sum(
            "main redeclared in this block" in str(case.get("error") or "").lower()
            for case in failed
        ),
    }


def _counter_items(values: Counter[str]) -> list[Dict[str, Any]]:
    return [{"name": name, "count": count} for name, count in sorted(values.items())]


def classify_correctness(row: Dict[str, Any]) -> Dict[str, Any]:
    aggregate = str(row.get("model_output_execution_status") or "")
    differential = str(row.get("differential_execution_status") or "")
    final = str(row.get("final_correctness_status") or "")
    failed_cases = [
        case for case in (row.get("differential_test_results") or [])
        if str(case.get("status") or "") != "pass"
    ]
    summary = row.get("differential_summary") or {}
    origins = sorted({str(case.get("origin") or "unknown") for case in failed_cases})
    reason_codes = sorted({
        str(case.get("reason_code") or "") for case in failed_cases
        if case.get("reason_code")
    })
    if not failed_cases and summary:
        origins = sorted(
            str(item.get("name") or "unknown")
            for item in summary.get("failed_origin_counts") or []
            if item.get("count")
        )
        reason_codes = sorted(
            str(item.get("name") or "")
            for item in summary.get("reason_code_counts") or []
            if item.get("name") and item.get("count")
        )
    errors = "\n".join(str(case.get("error") or "") for case in failed_cases)
    aggregate_feedback = str(row.get("model_output_execution") or "")
    combined_errors = aggregate_feedback + "\n" + errors

    if final == "pass":
        label, stage, kind, evidence = "positive", "none", "none", "source_and_target_verified"
    elif final == "timeout" or aggregate == "timeout" or differential == "timeout":
        label, kind = "negative", "timeout"
        stage = "aggregate" if aggregate == "timeout" else "differential"
        evidence = _evidence_scope(origins, aggregate)
    else:
        label = "negative" if final == "fail" else "unverified"
        if aggregate != "pass" and differential == "pass":
            stage = "aggregate"
        elif aggregate == "pass" and differential != "pass":
            stage = "differential"
        elif aggregate != "pass" and differential != "pass":
            stage = "both"
        else:
            stage = "unknown"
        if _COMPILE_PATTERNS.search(combined_errors) or summary.get("has_compile_error"):
            kind = "compile_or_signature_error"
        elif _RUNTIME_PATTERNS.search(combined_errors) or summary.get("has_runtime_error") or any(
            code == "GO_CASE_PROCESS_ERROR" for code in reason_codes
        ):
            kind = "runtime_error"
        elif failed_cases or int(summary.get("failed_cases") or 0):
            kind = "semantic_or_mutation_mismatch"
        elif aggregate == "fail":
            kind = "translated_test_failure"
        else:
            kind = "unknown"
        evidence = _evidence_scope(origins, aggregate)

    return {
        "analysis_version": 1,
        "label": label,
        "failure_stage": stage,
        "failure_kind": kind,
        "evidence_scope": evidence,
        "failed_test_origins": origins,
        "reason_codes": reason_codes,
    }


def _evidence_scope(origins: list[str], aggregate: str) -> str:
    if any(origin in _SOURCE_ORIGINS for origin in origins):
        return "source_backed"
    if origins:
        return "generated_cases_only"
    if aggregate == "fail":
        return "translated_go_tests_only"
    return "none"
