#!/usr/bin/env python
"""Check an annotated Defection dataset for obvious annotation anomalies."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from datasets import load_from_disk


def _bootstrap_annotation_imports() -> None:
    root = Path(__file__).resolve().parents[1]
    annotation_root = root / "annotation"
    if str(annotation_root) not in sys.path:
        sys.path.insert(0, str(annotation_root))


_bootstrap_annotation_imports()

from annotation_pipeline.defect_tags import (  # noqa: E402
    DefectTagParseError,
    parse_defect_spans,
    parse_stored_defect_explanations,
    strip_defect_tags,
)


def _nonempty(value: Any) -> bool:
    return bool(str(value or "").strip())


def _row_label(row: dict[str, Any]) -> str:
    return f"idx={row.get('idx')} {row.get('dataset')}/{row.get('task_id')}"


def _check_row(row: dict[str, Any]) -> list[str]:
    issues: list[str] = []
    label = _row_label(row)
    model_output = str(row.get("model_output") or "")
    annotated = str(row.get("annotated_sample") or "")
    fixed = str(row.get("fixed_sample") or "")
    hallucinated = bool(row.get("hallucinated"))
    flawed = bool(row.get("flawed"))
    flawed_reason = str(row.get("flawed_reason") or "").strip()

    if flawed and not flawed_reason:
        issues.append(f"{label}: flawed row has empty flawed_reason")
    if flawed_reason and not flawed:
        issues.append(f"{label}: flawed_reason set while flawed=false")

    if not _nonempty(annotated):
        issues.append(f"{label}: annotated_sample is empty")
    if not _nonempty(fixed):
        issues.append(f"{label}: fixed_sample is empty")
    if str(row.get("annotator_analysis") or "") != "":
        issues.append(f"{label}: annotator_analysis must be empty")

    try:
        stripped = strip_defect_tags(annotated)
        if stripped != model_output:
            issues.append(f"{label}: stripping tags does not reproduce model_output")
        spans = parse_defect_spans(annotated, model_output)
    except DefectTagParseError as exc:
        spans = []
        issues.append(f"{label}: invalid defect tags: {exc}")

    try:
        explanations = parse_stored_defect_explanations(
            row.get("defect_explanations")
        )
    except (TypeError, ValueError, json.JSONDecodeError) as exc:
        explanations = {}
        issues.append(f"{label}: invalid defect_explanations: {exc}")

    labels = row.get("uncertainty_labels")
    input_ids = row.get("input_ids")
    if not isinstance(labels, list) or not labels:
        issues.append(f"{label}: uncertainty_labels missing or empty")
    if not isinstance(input_ids, list) or not input_ids:
        issues.append(f"{label}: input_ids missing or empty")
    if isinstance(labels, list) and isinstance(input_ids, list):
        if len(labels) != len(input_ids):
            issues.append(
                f"{label}: uncertainty_labels length {len(labels)} != "
                f"input_ids length {len(input_ids)}"
            )

    if hallucinated:
        if not bool(row.get("annotation_approved")) and not flawed:
            issues.append(f"{label}: hallucinated row is not annotation_approved")
        if spans and sorted(explanations) != list(range(len(spans))):
            issues.append(
                f"{label}: explanation keys {sorted(explanations)} do not match "
                f"defect span indices {list(range(len(spans)))}"
            )
        if not spans and bool(row.get("annotation_approved")):
            issues.append(f"{label}: approved hallucinated row has no defect spans")
    else:
        if spans:
            issues.append(f"{label}: passing row unexpectedly has defect spans")
        if explanations:
            issues.append(f"{label}: passing row unexpectedly has explanations")
        if annotated != model_output:
            issues.append(f"{label}: passing row annotated_sample differs")
        if fixed != model_output:
            issues.append(f"{label}: passing row fixed_sample differs")

    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Annotated HF dataset directory.")
    parser.add_argument(
        "--max-examples",
        type=int,
        default=30,
        help="Maximum number of anomaly examples to print.",
    )
    args = parser.parse_args()

    dataset_path = args.dataset.expanduser().resolve()
    rows = [dict(row) for row in load_from_disk(str(dataset_path))]
    issues: list[str] = []
    span_counts: Counter[int] = Counter()
    statuses: Counter[str] = Counter()
    hallucinated_counts: Counter[bool] = Counter()

    for row in rows:
        statuses[str(row.get("final_correctness_status") or "")] += 1
        hallucinated_counts[bool(row.get("hallucinated"))] += 1
        try:
            spans = parse_defect_spans(
                str(row.get("annotated_sample") or ""),
                str(row.get("model_output") or ""),
            )
            span_counts[len(spans)] += 1
        except DefectTagParseError:
            span_counts[-1] += 1
        issues.extend(_check_row(row))

    print(f"dataset: {dataset_path}")
    print(f"rows: {len(rows)}")
    print(f"hallucinated: {dict(hallucinated_counts)}")
    print(f"final_correctness_status: {dict(statuses)}")
    print(f"defect_span_count_distribution: {dict(sorted(span_counts.items()))}")
    print(f"anomalies: {len(issues)}")
    for item in issues[: max(0, args.max_examples)]:
        print(f"- {item}")
    if len(issues) > args.max_examples:
        print(f"... {len(issues) - args.max_examples} more")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
