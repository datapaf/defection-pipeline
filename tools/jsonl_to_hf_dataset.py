#!/usr/bin/env python
"""Convert a release JSONL file into a local Hugging Face dataset directory."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from datasets import Dataset


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Release JSONL file.")
    parser.add_argument("output", type=Path, help="Output dataset directory.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output directory if it already exists.",
    )
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    if not input_path.is_file():
        parser.error(f"Input JSONL not found: {input_path}")
    if output_path.exists():
        if not args.overwrite:
            parser.error(f"Output already exists: {output_path}")
        if not output_path.is_dir():
            parser.error(f"Output exists and is not a directory: {output_path}")
        shutil.rmtree(output_path)

    rows = _read_jsonl(input_path)
    if not rows:
        parser.error(f"Input JSONL is empty: {input_path}")

    dataset = Dataset.from_list(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(output_path))

    tasks = {(str(row.get("dataset")), str(row.get("task_id"))) for row in rows}
    failed = sum(bool(row.get("hallucinated")) for row in rows)
    print(f"wrote: {output_path}")
    print(f"rows: {len(rows)}")
    print(f"tasks: {len(tasks)}")
    print(f"hallucinated: {failed}")
    print(f"passing: {len(rows) - failed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
