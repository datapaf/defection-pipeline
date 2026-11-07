#!/usr/bin/env python
"""Create a categorized dataset checkpoint without running any model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_from_disk

from defection_agents.config import load_config
from defection_agents.correctness import classify_correctness, summarize_differential_results
from defection_agents.provenance import build_run_manifest, sidecar_path
from defection_agents.storage import save_rows_to_disk, validate_dataset_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/dsc_go.yaml")
    parser.add_argument("--input", default="artifacts/runs/dsc_go_v10")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    config = load_config(root / args.config)
    source = (root / args.input).resolve()
    output = (root / config.output_dataset).resolve()
    if output.exists():
        raise SystemExit(f"output already exists: {output}")
    rows = [dict(row) for row in load_from_disk(str(source))]
    manifest = build_run_manifest(config=config, project_root=root)
    manifest.update(
        derived_from=str(source),
        derivation="add_structured_correctness_categories",
    )
    for row in rows:
        row["run_id"] = manifest["run_id"]
        results = list(row.pop("differential_test_results", []) or [])
        if results:
            row["differential_summary"] = summarize_differential_results(results)
        row["correctness_analysis"] = classify_correctness(row)
    issues = validate_dataset_rows(rows)
    if issues:
        raise SystemExit("validation failed: " + "; ".join(issues[:20]))
    save_rows_to_disk(output, rows)
    sidecar_path(output, "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"written rows={len(rows)} output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
