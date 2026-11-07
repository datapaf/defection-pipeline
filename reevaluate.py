#!/usr/bin/env python
"""Re-evaluate stored candidates with the current differential harness.

This command never calls an LLM. It reuses the exact verified case IDs and
Python-oracle expectations embedded in every stored row, while recovering only
the corresponding input arguments from the test-case provenance ledger.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import threading
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_from_disk

from defection_agents.config import load_config
from defection_agents.differential import (
    DifferentialRunner,
    InputCase,
    evaluate_candidate_results,
)
from defection_agents.execution import ExecutionRunner
from defection_agents.correctness import classify_correctness, summarize_differential_results
from defection_agents.provenance import build_run_manifest, sidecar_path
from defection_agents.secrets import resolve_workdir_path
from defection_agents.solution_identity import annotate_solution_duplicates
from defection_agents.storage import save_rows_to_disk, validate_dataset_rows


def _load_jsonl_by_idx(path: Path) -> dict[int, dict[str, Any]]:
    completed: dict[int, dict[str, Any]] = {}
    if not path.is_file():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                completed[int(item["idx"])] = item
    return completed


def _recover_case_arguments(
    ledger_path: Path, required_ids: set[str]
) -> dict[str, str]:
    arguments: dict[str, str] = {}
    with ledger_path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            case_id = str(item.get("case_id") or "")
            if case_id in required_ids and item.get("args_json"):
                # Last occurrence wins, matching append-only ledger semantics.
                arguments[case_id] = str(item["args_json"])
            if line_number % 100_000 == 0:
                print(
                    f"indexed test ledger lines={line_number} "
                    f"cases={len(arguments)}/{len(required_ids)}",
                    flush=True,
                )
    return arguments


def _runner(config, root: Path) -> DifferentialRunner:
    execution = ExecutionRunner(
        timeout_seconds=config.execution_timeout,
        workspace=resolve_workdir_path(config.workspace, repo_root=root),
        backend=config.execution.backend,
        docker_image=config.execution.image,
        docker_memory=config.execution.memory,
        docker_cpus=config.execution.cpus,
        docker_network=config.execution.network,
        project_root=root,
    )
    return DifferentialRunner(
        execution,
        case_timeout_seconds=config.differential_testing.case_timeout_seconds,
    )


def _reevaluate_row(
    row: dict[str, Any], case_args: dict[str, str], runner: DifferentialRunner
) -> dict[str, Any]:
    old_results = list(row.get("differential_test_results") or [])
    if not old_results:
        return {
            "idx": int(row["idx"]),
            "differential_execution_status": "not_available",
            "differential_test_results": [],
            "final_correctness_status": (
                str(row["model_output_execution_status"])
                if row.get("model_output_execution_status") != "pass"
                else "unverified"
            ),
            "reason_code": "NO_EMBEDDED_DIFFERENTIAL_CASES",
        }

    cases: list[InputCase] = []
    verified: list[dict[str, Any]] = []
    for prior in old_results:
        case_id = str(prior["case_id"])
        encoded_args = case_args.get(case_id)
        if encoded_args is None:
            raise RuntimeError(f"missing args_json for case {case_id}")
        cases.append(
            InputCase(
                case_id=case_id,
                origin=str(prior.get("origin") or "unknown"),
                args=list(json.loads(encoded_args)),
            )
        )
        verified.append(
            {
                "case_id": case_id,
                "origin": str(prior.get("origin") or "unknown"),
                "args_json": encoded_args,
                "python_result_json": str(prior.get("expected_json") or "null"),
                "python_args_after_json": str(
                    prior.get("expected_args_after_json") or encoded_args
                ),
            }
        )

    raw = runner.evaluate_go(
        str(row.get("model_output") or ""),
        str((row.get("meta") or {}).get("fn_name") or ""),
        cases,
    )
    differential_status, results = evaluate_candidate_results(verified, raw)
    aggregate_status = str(row.get("model_output_execution_status") or "")
    final_status = (
        aggregate_status
        if aggregate_status != "pass"
        else differential_status
    )
    return {
        "idx": int(row["idx"]),
        "differential_execution_status": differential_status,
        "differential_test_results": results,
        "final_correctness_status": final_status,
        "reason_code": "REEVALUATED_CURRENT_HARNESS",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dsc_go.yaml")
    parser.add_argument("--input", default="artifacts/runs/dsc_go_v9")
    parser.add_argument("--output", default=None)
    parser.add_argument("--test-cases", default=None)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    input_path = (root / args.input).resolve()
    output_path = (
        (root / args.output).resolve()
        if args.output
        else resolve_workdir_path(config.output_dataset, repo_root=root)
    )
    test_cases_path = (
        (root / args.test_cases).resolve()
        if args.test_cases
        else sidecar_path(input_path, "test_cases.jsonl")
    )
    if input_path == output_path:
        raise SystemExit("--input and --output must differ; source data is immutable")
    if output_path.exists() and not args.limit:
        raise SystemExit(
            f"output dataset already exists: {output_path}; remove it explicitly or use another path"
        )

    rows = [dict(row) for row in load_from_disk(str(input_path))]
    selected = rows[: max(0, args.limit)] if args.limit is not None else rows
    required_case_ids = {
        str(case["case_id"])
        for row in selected
        for case in (row.get("differential_test_results") or [])
    }
    print(
        f"loaded rows={len(rows)} selected={len(selected)} "
        f"case_ids={len(required_case_ids)}",
        flush=True,
    )
    case_args = _recover_case_arguments(test_cases_path, required_case_ids)
    missing = required_case_ids - set(case_args)
    if missing:
        preview = ", ".join(sorted(missing)[:5])
        raise SystemExit(f"test provenance is missing {len(missing)} case inputs: {preview}")

    checkpoint = sidecar_path(output_path, "reevaluation.jsonl")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    completed = _load_jsonl_by_idx(checkpoint)
    lock = threading.Lock()
    local = threading.local()

    def evaluate(row: dict[str, Any]) -> dict[str, Any]:
        if not hasattr(local, "runner"):
            local.runner = _runner(config, root)
        return _reevaluate_row(row, case_args, local.runner)

    pending = [row for row in selected if int(row["idx"]) not in completed]
    print(f"checkpoint={len(completed)} pending={len(pending)}", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = {pool.submit(evaluate, row): int(row["idx"]) for row in pending}
        for number, future in enumerate(concurrent.futures.as_completed(futures), 1):
            result = future.result()
            completed[int(result["idx"])] = result
            with lock, checkpoint.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            if number % 10 == 0 or number == len(pending):
                print(
                    f"reevaluated={len(completed)}/{len(selected)} "
                    f"latest_idx={result['idx']}",
                    flush=True,
                )

    if args.limit is not None:
        summary = Counter(item["final_correctness_status"] for item in completed.values())
        print(f"limit run complete; no dataset written: {dict(summary)}")
        return 0

    manifest = build_run_manifest(config=config, project_root=root)
    manifest["derived_from"] = str(input_path)
    manifest["derivation"] = "offline_differential_reevaluation"
    manifest["reevaluated_at"] = datetime.now(timezone.utc).isoformat()
    for row in rows:
        result = completed[int(row["idx"])]
        row.pop("solution_token_analysis", None)
        row["run_id"] = manifest["run_id"]
        row["differential_execution_status"] = result["differential_execution_status"]
        row["differential_summary"] = summarize_differential_results(
            result["differential_test_results"]
        )
        row.pop("differential_test_results", None)
        row["final_correctness_status"] = result["final_correctness_status"]
        row["all_tries_correct"] = result["final_correctness_status"] == "pass"
        row["hallucinated"] = result["final_correctness_status"] != "pass"
        row["correctness_analysis"] = classify_correctness(row)
    annotate_solution_duplicates(rows)
    issues = validate_dataset_rows(rows)
    if issues:
        raise SystemExit("dataset validation failed: " + "; ".join(issues[:20]))
    save_rows_to_disk(output_path, rows)
    sidecar_path(output_path, "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = Counter(str(row["final_correctness_status"]) for row in rows)
    sidecar_path(output_path, "reevaluation_summary.json").write_text(
        json.dumps(
            {
                "rows": len(rows),
                "final_correctness_status": dict(summary),
                "source": str(input_path),
                "checkpoint": str(checkpoint),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"written {output_path} rows={len(rows)} final={dict(summary)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
