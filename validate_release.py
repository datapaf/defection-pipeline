#!/usr/bin/env python
"""Final blocking validation for a frozen Defection dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets import load_from_disk

from defection_agents.correctness import classify_correctness
from defection_agents.storage import validate_dataset_rows


def _latest(path: Path, target: dict) -> None:
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                event = json.loads(line)
                target[(str(event["dataset"]), str(event["task_id"]), str(event["model"]))] = event


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="artifacts/runs/dsc_go_v11_compact")
    parser.add_argument("--parent-outcomes", default="artifacts/runs/dsc_go_v10.task_outcomes.jsonl")
    parser.add_argument("--expected-tasks", type=int, default=563)
    parser.add_argument("--samples-per-task", type=int, default=5)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    dataset_path = (root / args.dataset).resolve()
    rows = [dict(row) for row in load_from_disk(str(dataset_path))]
    errors = validate_dataset_rows(rows)

    indices = [int(row["idx"]) for row in rows]
    if len(indices) != len(set(indices)):
        errors.append("idx values are not unique")
    if "solution_token_analysis" in (rows[0] if rows else {}):
        errors.append("removed solution_token_analysis field is still present")

    counts = Counter((str(row["dataset"]), str(row["task_id"]), str(row["model"])) for row in rows)
    partial = {key: value for key, value in counts.items() if value != args.samples_per_task}
    if partial:
        errors.append(f"tasks without exactly {args.samples_per_task} rows: {partial}")

    main_redeclared = sum(
        int((row.get("differential_summary") or {}).get("main_redeclared_count") or 0)
        for row in rows
    )
    if main_redeclared:
        errors.append(f"main redeclared remains in {main_redeclared} rows")

    for index, row in enumerate(rows):
        expected = classify_correctness(row)
        if row.get("correctness_analysis") != expected:
            errors.append(f"row {index}: stale correctness_analysis")
        if row["final_correctness_status"] == "pass" and (
            row["model_output_execution_status"] != "pass"
            or row["differential_execution_status"] != "pass"
        ):
            errors.append(f"row {index}: positive row did not pass both test layers")

    outcomes = {}
    _latest((root / args.parent_outcomes).resolve(), outcomes)
    _latest(dataset_path.with_suffix(".task_outcomes.jsonl"), outcomes)
    stored_keys = set(counts)
    missing = {key: event for key, event in outcomes.items() if key not in stored_keys}
    unexplained = [key for key, event in missing.items() if not event.get("reason_code")]
    pipeline_errors = [key for key, event in missing.items() if event.get("reason_code") == "UNHANDLED_TASK_ERROR"]
    if len(stored_keys) + len(missing) != args.expected_tasks:
        errors.append(
            f"task accounting mismatch: stored={len(stored_keys)} missing={len(missing)} "
            f"expected={args.expected_tasks}"
        )
    if unexplained:
        errors.append(f"missing tasks without reason_code: {unexplained}")
    if pipeline_errors:
        errors.append(f"unresolved pipeline errors: {pipeline_errors}")

    categories = Counter(
        (row["correctness_analysis"]["label"], row["correctness_analysis"]["failure_kind"],
         row["correctness_analysis"]["evidence_scope"])
        for row in rows
    )
    result = {
        "release_ready": not errors,
        "rows": len(rows),
        "stored_tasks": len(stored_keys),
        "missing_tasks": len(missing),
        "missing_reason_codes": dict(Counter(str(event.get("reason_code")) for event in missing.values())),
        "main_redeclared_rows": main_redeclared,
        "correctness_categories": {" | ".join(key): value for key, value in categories.items()},
        "errors": errors[:50],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
