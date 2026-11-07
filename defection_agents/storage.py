from __future__ import annotations

import logging
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

from datasets import Dataset, DatasetDict, load_from_disk

from .execution import ExecutionResult
from .correctness import classify_correctness, summarize_differential_results

LOGGER = logging.getLogger(__name__)


def artifact_group(value: Any = None, **parts: str) -> Dict[str, str]:
    parsed = value if isinstance(value, dict) else {}
    return {
        "prompt": str(parts.get("prompt", parsed.get("prompt") or "")),
        "solution": str(parts.get("solution", parsed.get("solution") or "")),
        "tests": str(parts.get("tests", parsed.get("tests") or "")),
    }


FIELDNAMES = [
    "idx",
    "run_id",
    "model",
    "dataset",
    "task_id",
    "meta",
    "model_output",
    "raw_model_output",
    "closest_gt",
    "model_output_execution",
    "model_output_execution_status",
    "closest_gt_execution",
    "closest_gt_execution_status",
    "all_tries_correct",
    "hallucinated",
    "target_language",
    "source_language",
    "original",
    "translated",
    "test_translation_audit",
    "solution_identity",
    "go_ast_analysis",
    "sampler_transformation_analysis",
    "candidate_policy_analysis",
    "differential_execution_status",
    "differential_summary",
    "final_correctness_status",
    "correctness_analysis",
    "translation_review_feedback",
    "sampling_review_feedback",
]


@dataclass
class DefectionRecord:
    idx: int
    run_id: str
    model: str
    dataset: str
    task_id: str
    meta: Dict[str, Any]
    model_output: str
    raw_model_output: str
    closest_gt: str
    model_output_execution: ExecutionResult
    closest_gt_execution: ExecutionResult
    all_tries_correct: bool = False
    hallucinated: bool = False
    target_language: str = ""
    source_language: str = ""
    original: Dict[str, str] = field(default_factory=dict)
    translated: Dict[str, str] = field(default_factory=dict)
    test_translation_audit: Dict[str, Any] = field(default_factory=dict)
    solution_identity: Dict[str, Any] = field(default_factory=dict)
    go_ast_analysis: Dict[str, Any] = field(default_factory=dict)
    sampler_transformation_analysis: Dict[str, Any] = field(default_factory=dict)
    candidate_policy_analysis: Dict[str, Any] = field(default_factory=dict)
    differential_execution_status: str = "not_available"
    differential_test_results: List[Dict[str, Any]] = field(default_factory=list)
    final_correctness_status: str = "unverified"
    translation_review_feedback: str = ""
    sampling_review_feedback: str = ""
    save_audit_logs: bool = False

    def to_row(self) -> Dict[str, Any]:
        row = {
            "idx": self.idx,
            "run_id": str(self.run_id),
            "model": self.model,
            "dataset": self.dataset,
            "task_id": self.task_id,
            "meta": _dataset_meta(self.meta, save_audit_logs=self.save_audit_logs),
            "model_output": self.model_output,
            "raw_model_output": self.raw_model_output,
            "closest_gt": self.closest_gt,
            "model_output_execution": self.model_output_execution.feedback(),
            "model_output_execution_status": self.model_output_execution.status,
            "closest_gt_execution": self.closest_gt_execution.feedback(),
            "closest_gt_execution_status": self.closest_gt_execution.status,
            "all_tries_correct": bool(self.all_tries_correct),
            "hallucinated": bool(self.hallucinated),
            "target_language": str(self.target_language or ""),
            "source_language": str(self.source_language or ""),
            "original": artifact_group(self.original),
            "translated": artifact_group(self.translated),
            "test_translation_audit": _translation_audit_for_dataset(
                self.test_translation_audit,
                save_audit_logs=self.save_audit_logs,
            ),
            "solution_identity": dict(self.solution_identity),
            "go_ast_analysis": dict(self.go_ast_analysis),
            "sampler_transformation_analysis": _sampler_audit_for_dataset(
                self.sampler_transformation_analysis,
                save_audit_logs=self.save_audit_logs,
            ),
            "candidate_policy_analysis": _candidate_policy_for_dataset(
                self.candidate_policy_analysis,
                save_audit_logs=self.save_audit_logs,
            ),
            "differential_execution_status": str(self.differential_execution_status),
            "differential_summary": summarize_differential_results(
                self.differential_test_results
            ),
            "final_correctness_status": str(self.final_correctness_status),
            "translation_review_feedback": str(self.translation_review_feedback or ""),
            "sampling_review_feedback": str(self.sampling_review_feedback or ""),
        }
        row["correctness_analysis"] = classify_correctness(row)
        return row


def _dataset_meta(meta: Dict[str, Any], *, save_audit_logs: bool) -> Dict[str, Any]:
    out = dict(meta)
    if save_audit_logs:
        return out
    if "translation" in out:
        out["translation"] = {
            "audit_saved": False,
            "message": "Run with --save_audit_logs to embed submitted translation prompts.",
        }
    return out


def _translation_audit_for_dataset(
    audit: Dict[str, Any],
    *,
    save_audit_logs: bool,
) -> Dict[str, Any]:
    if save_audit_logs:
        return dict(audit)
    return {
        "audit_saved": False,
        "audit_version": audit.get("audit_version"),
        "mode": audit.get("mode"),
        "approved_by_static_gates": bool(audit.get("approved_by_static_gates")),
        "errors": list(audit.get("errors") or []),
        "warnings": list(audit.get("warnings") or []),
    }


def _sampler_audit_for_dataset(
    audit: Dict[str, Any],
    *,
    save_audit_logs: bool,
) -> Dict[str, Any]:
    if save_audit_logs:
        return dict(audit)
    return {
        "audit_saved": False,
        "approved": bool(audit.get("approved")),
        "mode": audit.get("mode"),
        "reason_code": audit.get("reason_code"),
    }


def _candidate_policy_for_dataset(
    audit: Dict[str, Any],
    *,
    save_audit_logs: bool,
) -> Dict[str, Any]:
    if save_audit_logs:
        return dict(audit)
    return {
        "audit_saved": False,
        "approved": bool(audit.get("approved")),
        "mode": audit.get("mode"),
        "reason_code": audit.get("reason_code"),
    }


class StorageWriter:
    def __init__(self, output_path: Path):
        self.output_path = Path(output_path)
        self.records: List[Dict[str, Any]] = []

    def append(self, record: DefectionRecord) -> None:
        self.records.append(record.to_row())

    def write(self) -> Path:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        if self.records:
            dataset = Dataset.from_list(self.records)
        else:
            dataset = Dataset.from_dict({name: [] for name in FIELDNAMES})

        target = self._prepare_output_dir(self.output_path)
        dataset.save_to_disk(str(target))
        self.output_path = target
        return target

    def _prepare_output_dir(self, path: Path) -> Path:
        """Clear ``path`` if possible; otherwise choose an unlocked alternate name."""
        if not path.exists():
            return path

        try:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            return path
        except (PermissionError, OSError) as exc:
            alternate = self._alternate_output_path(path)
            LOGGER.warning(
                "Could not overwrite %s (%s); writing to %s instead",
                path,
                exc,
                alternate,
            )
            now = datetime.now()
            print(
                f"[{now:%Y-%m-%d %H:%M:%S},{now.microsecond // 1000:03d}] "
                f"output path locked ({path}); writing to {alternate}",
                flush=True,
            )
            return alternate

    @staticmethod
    def _alternate_output_path(path: Path) -> Path:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        base = path.name
        parent = path.parent
        candidate = parent / f"{base}-{stamp}"
        suffix = 1
        while candidate.exists():
            candidate = parent / f"{base}-{stamp}-{suffix}"
            suffix += 1
        return candidate


TaskSampleKey = Tuple[str, str, str]


def task_sample_key(row: Dict[str, Any]) -> TaskSampleKey:
    return (
        str(row.get("dataset") or ""),
        str(row.get("task_id") or ""),
        str(row.get("model") or ""),
    )


def load_rows_from_disk(path: Path) -> List[Dict[str, Any]]:
    """Load existing HuggingFace dataset rows from disk, or [] if missing."""
    target = Path(path)
    if not target.exists():
        return []
    dataset = load_from_disk(str(target))
    if isinstance(dataset, DatasetDict):
        rows: List[Dict[str, Any]] = []
        for split in dataset.values():
            rows.extend(dict(row) for row in split)
        return rows
    return [dict(row) for row in dataset]


def count_task_samples(rows: List[Dict[str, Any]]) -> Dict[TaskSampleKey, int]:
    counts: Dict[TaskSampleKey, int] = {}
    for row in rows:
        key = task_sample_key(row)
        counts[key] = counts.get(key, 0) + 1
    return counts


def next_row_idx(rows: List[Dict[str, Any]]) -> int:
    if not rows:
        return 0
    return max(int(row.get("idx", -1)) for row in rows) + 1


def _prepare_row_for_disk(row: Dict[str, Any]) -> Dict[str, Any]:
    item = dict(row)
    if "defect_explanations" in item:
        from defection_agents.defect_tags import serialize_defect_explanations

        item["defect_explanations"] = serialize_defect_explanations(
            item["defect_explanations"]
        )
    if "defect_fixes" in item:
        from defection_agents.defect_tags import serialize_defect_fixes

        item["defect_fixes"] = serialize_defect_fixes(item["defect_fixes"])
    return item


def save_rows_to_disk(path: Path, rows: List[Dict[str, Any]]) -> Path:
    """Write the full row list to a HuggingFace dataset on disk."""
    writer = StorageWriter(path)
    writer.records = [_prepare_row_for_disk(row) for row in rows]
    return writer.write()


REQUIRED_ROW_KEYS = set(FIELDNAMES)
ARTIFACT_KEYS = ("prompt", "solution", "tests")
REQUIRED_META_KEYS = {
    "buggy_function_after",
    "buggy_function_before",
    "buggy_lines",
    "class_name",
    "file_path",
    "fixed_lines",
    "fn_def",
    "fn_name",
    "issue",
    "loc",
    "start_code",
    "test",
    "test_list",
    "test_setup_code",
    "text",
}


def validate_dataset_rows(rows: List[Dict[str, Any]]) -> List[str]:
    """Return a list of schema / consistency issues (empty = ok)."""
    issues: List[str] = []
    if not rows:
        issues.append("dataset is empty")
        return issues
    for i, row in enumerate(rows):
        missing = REQUIRED_ROW_KEYS - set(row.keys())
        if missing:
            issues.append(f"row {i}: missing keys {sorted(missing)}")
        meta = row.get("meta")
        if not isinstance(meta, dict):
            issues.append(f"row {i}: meta must be a dict")
            continue
        missing_meta = REQUIRED_META_KEYS - set(meta.keys())
        if missing_meta:
            issues.append(f"row {i}: meta missing keys {sorted(missing_meta)}")
        if not row.get("closest_gt"):
            issues.append(f"row {i}: closest_gt is empty")
        if not str(row.get("run_id") or "").strip():
            issues.append(f"row {i}: run_id is empty")
        if row.get("model_output") is None:
            issues.append(f"row {i}: model_output is missing")
        if not row.get("model_output_execution"):
            issues.append(f"row {i}: model_output_execution is empty")
        if not row.get("closest_gt_execution"):
            issues.append(f"row {i}: closest_gt_execution is empty")
        model_status = str(row.get("model_output_execution_status") or "")
        if model_status not in {"pass", "fail", "timeout"}:
            issues.append(f"row {i}: invalid model_output_execution_status={model_status!r}")
        gt_status = str(row.get("closest_gt_execution_status") or "")
        if gt_status != "pass":
            issues.append(f"row {i}: closest_gt_execution_status must be 'pass', got {gt_status!r}")
        if not str(row.get("sampling_review_feedback") or "").strip():
            issues.append(f"row {i}: sampling_review_feedback is empty")
        if not row.get("all_tries_correct") and not row.get("model_output"):
            issues.append(f"row {i}: hallucinated model_output is empty")
        if not str(row.get("target_language") or "").strip():
            issues.append(f"row {i}: target_language is empty")
        if not str(row.get("source_language") or "").strip():
            issues.append(f"row {i}: source_language is empty")
        issues.extend(_validate_artifact_group(row, "original", i))
        issues.extend(_validate_artifact_group(row, "translated", i))
        audit = row.get("test_translation_audit")
        if not isinstance(audit, dict):
            issues.append(f"row {i}: test_translation_audit must be a dict")
        elif not audit.get("approved_by_static_gates"):
            issues.append(f"row {i}: test_translation_audit did not pass static gates")
        identity = row.get("solution_identity")
        if not isinstance(identity, dict) or not identity.get("normalized_sha256"):
            issues.append(f"row {i}: solution_identity is missing or invalid")
        ast_analysis = row.get("go_ast_analysis")
        expected_analyzer = "go/parser" if str(row.get("target_language") or "").lower() in {"go", "golang"} else "not_supported"
        if not isinstance(ast_analysis, dict) or ast_analysis.get("analyzer") != expected_analyzer:
            issues.append(f"row {i}: go_ast_analysis is missing or invalid")
        sampler_analysis = row.get("sampler_transformation_analysis")
        if not isinstance(sampler_analysis, dict) or not sampler_analysis.get("approved"):
            issues.append(f"row {i}: sampler transformation audit is missing or invalid")
        policy_analysis = row.get("candidate_policy_analysis")
        if not isinstance(policy_analysis, dict) or not policy_analysis.get("approved"):
            issues.append(f"row {i}: agent-only candidate policy audit is missing or invalid")
        differential_status = str(row.get("differential_execution_status") or "")
        if differential_status not in {"pass", "fail", "timeout", "not_available"}:
            issues.append(f"row {i}: invalid differential_execution_status={differential_status!r}")
        summary = row.get("differential_summary")
        if not isinstance(summary, dict) or summary.get("summary_version") != 1:
            issues.append(f"row {i}: differential_summary is missing or invalid")
        final_status = str(row.get("final_correctness_status") or "")
        if final_status not in {"pass", "fail", "timeout", "unverified"}:
            issues.append(f"row {i}: invalid final_correctness_status={final_status!r}")
        if bool(row.get("all_tries_correct")) != (final_status == "pass"):
            issues.append(f"row {i}: all_tries_correct must reflect final_correctness_status")
        correctness = row.get("correctness_analysis")
        expected_label = "positive" if final_status == "pass" else (
            "negative" if final_status in {"fail", "timeout"} else "unverified"
        )
        if not isinstance(correctness, dict):
            issues.append(f"row {i}: correctness_analysis must be a dict")
        elif correctness.get("label") != expected_label:
            issues.append(f"row {i}: correctness_analysis label mismatch")
    return issues


def _validate_artifact_group(row: Dict[str, Any], key: str, index: int) -> List[str]:
    issues: List[str] = []
    bundle = row.get(key)
    if not isinstance(bundle, dict):
        return [f"row {index}: {key} must be a dict with {', '.join(ARTIFACT_KEYS)}"]
    for sub in ARTIFACT_KEYS:
        if not str(bundle.get(sub) or "").strip():
            issues.append(f"row {index}: {key}.{sub} is empty")
    return issues
