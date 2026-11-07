#!/usr/bin/env python3
"""Build a task-level audit of original Python and translated Go tests."""

from __future__ import annotations

import argparse
import ast
import csv
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq


TASK_START_RE = re.compile(
    r"task (humaneval|mbpp)/(\S+) model=\S+ starting \((\d+)/(\d+) samples"
)
TRANSLATION_REJECT_RE = re.compile(
    r"translate-review (humaneval|mbpp)/(\S+) attempt=(\d+)/(\d+) rejected: (.*)"
)
TRANSLATION_FAILED_RE = re.compile(
    r"translate (humaneval|mbpp)/(\S+) failed after (\d+) attempts"
)
PARTIAL_RE = re.compile(
    r"sample (humaneval|mbpp)/(\S+) collected (\d+)/(\d+) after (\d+) tries"
)


# Manual semantic review of every task flagged by the structural first pass.
# Values are deliberately kept in code so the CSV/report can be regenerated.
SEMANTIC_REVIEWS: dict[tuple[str, str], tuple[str, str]] = {
    ("humaneval", "1"): ("equivalent", "All four cases are preserved. The extra space in one Go input is semantically irrelevant because the task ignores spaces."),
    ("humaneval", "2"): ("equivalent", "All three inputs, outputs, and the 1e-6 tolerance are preserved."),
    ("humaneval", "4"): ("equivalent", "All three MAD cases are preserved; the structural counter missed rows because the Go table uses a named testCase type."),
    ("humaneval", "35"): ("changed_or_lost_original_case", "The original [.., 124, ..] -> 124 case was replaced with [.., 123, ..] -> 123, apparently copied from the prompt example."),
    ("humaneval", "38"): ("equivalent", "The 100 randomized encode/decode property checks and the length range 10..20 are preserved."),
    ("humaneval", "44"): ("equivalent", "All six fixed cases and the loop for x=2..7 are preserved."),
    ("humaneval", "46"): ("added_valid_cases", "The four original checks are preserved; valid prompt examples fib4(6)=8 and fib4(7)=14 were added."),
    ("humaneval", "50"): ("equivalent", "The 100 randomized encode/decode checks and input-length range are preserved."),
    ("humaneval", "51"): ("equivalent", "All seven string cases, including embedded newlines and uppercase vowels, are preserved."),
    ("humaneval", "53"): ("equivalent", "Five fixed additions plus 100 randomized additions over 0..1000 are preserved."),
    ("humaneval", "59"): ("added_valid_cases", "All five original checks are preserved and the valid prompt example 2048 -> 2 was added."),
    ("humaneval", "60"): ("added_valid_cases", "All five original checks are preserved and valid prompt examples n=5 and n=10 were added."),
    ("humaneval", "71"): ("equivalent", "All nine triangle inputs and expected rounded areas are preserved; the named Go table caused a false count flag."),
    ("humaneval", "113"): ("added_valid_cases", "Three original checks are preserved; a no-op assert True was replaced by a real empty-input -> empty-output check, which passes the reference solution."),
    ("humaneval", "114"): ("changed_or_lost_original_case", "The extreme singleton -9999999999999999 was replaced by -999999999, weakening and changing the original boundary case."),
    ("mbpp", "98"): ("equivalent", "All three numeric inputs, expected values, and relative tolerance 0.001 are preserved."),
    ("mbpp", "115"): ("adapted_source_inconsistency", "The source claims a list of dictionaries but supplies a non-dictionary set {1,2} and expects True. Go replaces it with a non-empty map and expects False, matching the stated task but not the literal source test."),
    ("mbpp", "120"): ("equivalent", "All tuple pairs and expected maximum products are preserved."),
    ("mbpp", "160"): ("equivalent", "Python None is represented by ok=false; all three equations and expected solutions are preserved."),
    ("mbpp", "240"): ("changed_or_lost_original_case", "The original string-list case [red, blue, green] + [yellow] was removed and replaced by a new integer-list case, losing string/generic coverage."),
    ("mbpp", "390"): ("equivalent", "Python {0} formatting is idiomatically represented as Go %v; all values and expected strings are preserved."),
    ("mbpp", "395"): ("equivalent", "Python None is represented as an empty string for the no-result case; all three tested inputs retain the same behavior."),
    ("mbpp", "396"): ("adapted_source_inconsistency", "The Python tests expect booleans while the prompt example expects Valid/Invalid. Go follows the prompt representation; truth semantics are preserved but the literal output contract changes."),
    ("mbpp", "398"): ("changed_or_lost_original_case", "The heterogeneous nested-list case was flattened to []int and non-numeric elements were removed, so the original nesting/type-handling behavior is no longer tested."),
    ("mbpp", "407"): ("equivalent", "All three rearrangement cases are preserved; Python None is represented by ok=false."),
    ("mbpp", "419"): ("equivalent", "All three float lists and expected totals are preserved."),
    ("mbpp", "585"): ("equivalent", "All item names, prices, n values, ordering, and expected items are preserved."),
    ("mbpp", "595"): ("equivalent", "All three binary-string cases are preserved; Python None is represented by ok=false."),
    ("mbpp", "602"): ("equivalent", "All three inputs are preserved; Python None is represented by an empty string for the no-result case."),
    ("mbpp", "606"): ("equivalent", "Decimal expected radians are equivalently expressed with math.Pi and checked with a strict 1e-12 tolerance."),
    ("mbpp", "626"): ("equivalent", "All three radius cases are preserved; Python None is represented with a nil pointer."),
    ("mbpp", "721"): ("equivalent", "All four matrices and expected averages are preserved; the named Go table caused a false count flag."),
    ("mbpp", "735"): ("equivalent", "All decimal/binary inputs and expected bit patterns are preserved."),
    ("mbpp", "755"): ("changed_or_lost_original_case", "The float case containing -0.5 was converted to integer zeros and now expects 0, removing the original fractional-number behavior."),
    ("mbpp", "773"): ("equivalent", "All four substring inputs, match spans, and the no-match result are preserved."),
    ("mbpp", "799"): ("equivalent", "All seven checks, including the duplicate 99/3 case and binary literals, are preserved."),
}


def _task_sort_key(key: tuple[str, str]) -> tuple[str, int, str]:
    dataset, task_id = key
    return dataset, int(task_id) if task_id.isdigit() else 10**12, task_id


def _normalize_literal(value: Any) -> tuple[str, str] | None:
    if value is None:
        return "nil", "nil"
    if isinstance(value, bool):
        text = "true" if value else "false"
        return text, text
    if isinstance(value, (int, float)):
        return "number", repr(value).lower()
    if isinstance(value, str):
        if not value:
            return None
        return "string", value
    return None


def _negative_number(node: ast.AST) -> int | float | None:
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, (int, float))
        and not isinstance(node.operand.value, bool)
    ):
        return -node.operand.value
    return None


def python_assert_facts(source: str) -> dict[str, Any]:
    try:
        tree = ast.parse(source or "")
    except SyntaxError:
        return {
            "assert_count": 0,
            "dynamic": False,
            "literals": [],
            "parse_error": True,
            "trivial_asserts": 0,
        }

    asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent

    dynamic = False
    for assertion in asserts:
        current = parents.get(assertion)
        while current is not None:
            if isinstance(current, (ast.For, ast.AsyncFor, ast.While)):
                dynamic = True
                break
            current = parents.get(current)

    literals: list[tuple[str, str]] = []
    for assertion in asserts:
        if isinstance(assertion.test, ast.Constant) and assertion.test.value is True:
            continue
        for node in ast.walk(assertion.test):
            neg = _negative_number(node)
            if neg is not None:
                item = _normalize_literal(neg)
            elif isinstance(node, ast.Constant):
                # Positive operand of -N is visited separately; ignore it.
                parent = parents.get(node)
                if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.USub):
                    continue
                item = _normalize_literal(node.value)
            else:
                item = None
            if item is not None:
                literals.append(item)

    trivial = sum(
        isinstance(node.test, ast.Constant) and node.test.value is True for node in asserts
    )
    return {
        "assert_count": len(asserts),
        "dynamic": dynamic,
        "literals": literals,
        "parse_error": False,
        "trivial_asserts": trivial,
    }


def _number_present(value: str, go_tests: str) -> bool:
    # Go accepts the same decimal spellings used by these Python benchmark tests.
    pattern = rf"(?<![A-Za-z0-9_.]){re.escape(value)}(?![A-Za-z0-9_.])"
    return re.search(pattern, go_tests, flags=re.IGNORECASE) is not None


def literal_coverage(literals: Iterable[tuple[str, str]], go_tests: str) -> tuple[int, int]:
    unique = list(dict.fromkeys(literals))
    found = 0
    for kind, value in unique:
        if kind == "number":
            present = _number_present(value, go_tests)
        elif kind == "string":
            present = value in go_tests
        else:
            present = re.search(rf"\b{re.escape(value)}\b", go_tests) is not None
        found += int(present)
    return found, len(unique)


def go_test_facts(source: str) -> dict[str, Any]:
    text = (source or "").replace("\r\n", "\n")
    has_table = re.search(r":=\s*\[\]struct\s*\{", text) is not None
    # gofmt indents top-level table rows with exactly two tabs. Spaces are accepted
    # as a fallback for model-generated tests that were not formatted.
    table_cases = len(re.findall(r"(?m)^(?:\t\t| {8})\{", text)) if has_table else 0
    failure_calls = len(re.findall(r"\bt\.(?:Errorf?|Fatalf?|FailNow)\s*\(", text))
    trivial_checks = len(re.findall(r"\bif\s+(?:true\s*!=\s*true|false\s*==\s*true)\s*\{", text))
    estimate = table_cases if has_table and table_cases else failure_calls
    return {
        "case_estimate": estimate,
        "table_cases": table_cases,
        "failure_calls": failure_calls,
        "trivial_checks": trivial_checks,
        "has_table": has_table,
    }


def parse_log(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    facts: dict[tuple[str, str], dict[str, Any]] = {}
    last_rejection: dict[tuple[str, str], str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if match := TASK_START_RE.search(line):
            key = (match.group(1), match.group(2))
            facts.setdefault(key, {})["log_start_line"] = line_number
        if match := TRANSLATION_REJECT_RE.search(line):
            key = (match.group(1), match.group(2))
            last_rejection[key] = match.group(5).strip()
        if match := TRANSLATION_FAILED_RE.search(line):
            key = (match.group(1), match.group(2))
            facts.setdefault(key, {}).update(
                status="skipped_translation",
                attempts=int(match.group(3)),
                reason=last_rejection.get(key, "translation was not approved"),
                log_event_line=line_number,
            )
        if match := PARTIAL_RE.search(line):
            key = (match.group(1), match.group(2))
            facts.setdefault(key, {}).update(
                status="partial_samples",
                collected=int(match.group(3)),
                expected=int(match.group(4)),
                attempts=int(match.group(5)),
                reason="sampling/review attempts were exhausted before all samples were accepted",
                log_event_line=line_number,
            )
    return facts


def classify(row: dict[str, Any]) -> tuple[str, str]:
    if row["pipeline_status"] == "skipped_translation":
        return "not_available", "No approved Go translation; generation never started."
    original_count = int(row["original_effective_checks"])
    go_count = int(row["go_effective_checks"])
    found = int(row["literal_values_found"])
    total = int(row["literal_values_total"])
    dynamic = row["original_tests_dynamic"] == "true"

    notes: list[str] = []
    if row["original_parse_error"] == "true":
        notes.append("Original tests could not be parsed as Python.")
    if dynamic:
        notes.append("Original tests contain a loop, so static case counts are inconclusive.")
    if original_count and go_count < original_count and not dynamic:
        notes.append(f"Go has an estimated {go_count} checks/cases versus {original_count} Python asserts.")
    if original_count and go_count > original_count and not dynamic:
        notes.append(f"Go has an estimated {go_count} checks/cases versus {original_count} Python asserts.")
    if total and found < total:
        notes.append(f"Only {found}/{total} distinct literal values from Python asserts appear in Go tests.")
    if int(row["go_trivial_checks"]) > int(row["original_trivial_asserts"]):
        notes.append("Go contains additional always-true placeholder checks.")

    if row["original_parse_error"] == "true" or dynamic or go_count == 0:
        status = "needs_manual_review"
    elif original_count and go_count < original_count:
        status = "possible_missing_or_merged_tests"
    elif original_count and go_count > original_count:
        status = "possible_added_or_split_tests"
    elif total and found < total:
        status = "possible_changed_test_values"
    else:
        status = "structurally_consistent"
    return status, " ".join(notes) or "Counts and literal-value coverage are structurally consistent."


def build_rows(parquet_path: Path, log_path: Path) -> list[dict[str, Any]]:
    dataset_rows = pq.read_table(parquet_path).to_pylist()
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for item in dataset_rows:
        grouped.setdefault((str(item["dataset"]), str(item["task_id"])), []).append(item)
    log_facts = parse_log(log_path)
    keys = sorted(set(grouped) | set(log_facts), key=_task_sort_key)
    output: list[dict[str, Any]] = []

    for key in keys:
        samples = grouped.get(key, [])
        event = log_facts.get(key, {})
        if not samples:
            row = {
                "dataset": key[0],
                "task_id": key[1],
                "pipeline_status": event.get("status", "missing_from_dataset"),
                "stored_samples": 0,
                "passing_samples": 0,
                "failing_samples": 0,
                "original_assert_count": 0,
                "original_trivial_asserts": 0,
                "original_effective_checks": 0,
                "original_tests_dynamic": "false",
                "original_parse_error": "false",
                "go_case_estimate": 0,
                "go_effective_checks": 0,
                "go_table_cases": 0,
                "go_failure_calls": 0,
                "go_trivial_checks": 0,
                "literal_values_found": 0,
                "literal_values_total": 0,
                "literal_coverage": "",
                "closest_gt_passed": "false",
                "automatic_test_audit": "not_available",
                "semantic_review_status": "not_available",
                "semantic_review_notes": "No approved Go translation is available to compare.",
                "audit_notes": event.get("reason", "Task is absent from the downloaded dataset."),
                "log_line": event.get("log_event_line", event.get("log_start_line", "")),
            }
            output.append(row)
            continue

        first = samples[0]
        original_tests = str((first.get("original") or {}).get("tests") or "")
        go_tests = str((first.get("translated") or {}).get("tests") or "")
        py = python_assert_facts(original_tests)
        go = go_test_facts(go_tests)
        found, total = literal_coverage(py["literals"], go_tests)
        pipeline_status = event.get("status", "complete")
        passing = sum(bool(sample.get("all_tries_correct")) for sample in samples)
        failing = sum(bool(sample.get("hallucinated")) for sample in samples)
        row = {
            "dataset": key[0],
            "task_id": key[1],
            "pipeline_status": pipeline_status,
            "stored_samples": len(samples),
            "passing_samples": passing,
            "failing_samples": failing,
            "original_assert_count": py["assert_count"],
            "original_trivial_asserts": py["trivial_asserts"],
            "original_effective_checks": py["assert_count"] - py["trivial_asserts"],
            "original_tests_dynamic": str(py["dynamic"]).lower(),
            "original_parse_error": str(py["parse_error"]).lower(),
            "go_case_estimate": go["case_estimate"],
            "go_effective_checks": (
                go["case_estimate"]
                if go["has_table"]
                else max(0, go["case_estimate"] - go["trivial_checks"])
            ),
            "go_table_cases": go["table_cases"],
            "go_failure_calls": go["failure_calls"],
            "go_trivial_checks": go["trivial_checks"],
            "literal_values_found": found,
            "literal_values_total": total,
            "literal_coverage": f"{found}/{total}" if total else "",
            "closest_gt_passed": str(
                all("ok" in str(sample.get("closest_gt_execution") or "").lower() for sample in samples)
            ).lower(),
            "automatic_test_audit": "",
            "semantic_review_status": "",
            "semantic_review_notes": "",
            "audit_notes": event.get("reason", ""),
            "log_line": event.get("log_event_line", event.get("log_start_line", "")),
        }
        status, notes = classify(row)
        row["automatic_test_audit"] = status
        row["audit_notes"] = " ".join(part for part in (row["audit_notes"], notes) if part)
        semantic = SEMANTIC_REVIEWS.get(key)
        if semantic is None:
            row["semantic_review_status"] = "not_manually_reviewed"
            row["semantic_review_notes"] = (
                "No structural anomaly was found; semantic equivalence has not been manually proven."
            )
        else:
            row["semantic_review_status"], row["semantic_review_notes"] = semantic
        output.append(row)
    return output


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path: Path, rows: list[dict[str, Any]], parquet_path: Path, log_path: Path) -> None:
    audit_counts = Counter(row["automatic_test_audit"] for row in rows)
    semantic_counts = Counter(row["semantic_review_status"] for row in rows)
    pipeline_counts = Counter(row["pipeline_status"] for row in rows)
    total_samples = sum(int(row["stored_samples"]) for row in rows)
    passing = sum(int(row["passing_samples"]) for row in rows)
    failing = sum(int(row["failing_samples"]) for row in rows)
    skipped = [row for row in rows if row["pipeline_status"] == "skipped_translation"]
    partial = [row for row in rows if row["pipeline_status"] == "partial_samples"]
    flagged = [
        row
        for row in rows
        if row["automatic_test_audit"]
        not in {"structurally_consistent", "not_available"}
    ]

    lines = [
        "# DSC Go test translation audit",
        "",
        "## Scope",
        "",
        f"- Dataset: `{parquet_path}`",
        f"- Pipeline log: `{log_path}`",
        f"- Tasks represented in log/audit: **{len(rows)}**",
        f"- Stored samples: **{total_samples}** (**{passing} passing**, **{failing} failing**)",
        "",
        "This is a structural first pass. `structurally_consistent` means that static",
        "case counts and literal values look consistent; it is not yet a proof of semantic",
        "equivalence between the Python and Go tests.",
        "",
        "## Pipeline outcomes",
        "",
    ]
    for name, count in sorted(pipeline_counts.items()):
        lines.append(f"- `{name}`: {count}")
    lines.extend(["", "## Automatic test-audit categories", ""])
    for name, count in sorted(audit_counts.items()):
        lines.append(f"- `{name}`: {count}")
    lines.extend(["", "## Semantic review of automatically flagged tasks", ""])
    for name, count in sorted(semantic_counts.items()):
        if name != "not_manually_reviewed":
            lines.append(f"- `{name}`: {count}")

    lines.extend(["", "## Tasks skipped before DeepSeek sampling", ""])
    for row in skipped:
        lines.append(
            f"- `{row['dataset']}/{row['task_id']}` (log line {row['log_line']}): "
            f"{row['audit_notes']}"
        )
    lines.extend(["", "## Tasks with incomplete sample collection", ""])
    for row in partial:
        lines.append(
            f"- `{row['dataset']}/{row['task_id']}`: stored {row['stored_samples']} samples. "
            f"{row['audit_notes']}"
        )
    if not partial:
        lines.append("- None")

    lines.extend(["", "## Automatically flagged test translations", ""])
    for row in flagged:
        lines.append(
            f"- `{row['dataset']}/{row['task_id']}` — automatic: "
            f"`{row['automatic_test_audit']}`; semantic: "
            f"`{row['semantic_review_status']}`. {row['semantic_review_notes']}"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "All structurally flagged tasks have received a semantic review. Tasks marked",
            "`not_manually_reviewed` had no structural anomaly in the first pass; this is",
            "strong screening evidence but not a formal proof of semantic equivalence.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=Path("analysis/test_audit.csv"))
    parser.add_argument("--report", type=Path, default=Path("analysis/test_audit_report.md"))
    args = parser.parse_args()
    rows = build_rows(args.parquet, args.log)
    write_csv(args.csv, rows)
    write_report(args.report, rows, args.parquet, args.log)
    print(f"wrote {len(rows)} task rows to {args.csv}")
    print(f"wrote report to {args.report}")


if __name__ == "__main__":
    main()
