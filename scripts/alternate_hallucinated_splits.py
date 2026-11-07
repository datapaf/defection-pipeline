#!/usr/bin/env python3
"""Copy a *-final dataset with hallucinated/non-hallucinated alternation on each split.

Uses :func:`prepare_dataset.apply_alternation` (even spacing of the minority
class inside the majority). When hallucinated rows are the minority,
non-hallucinated samples are the majority and appear first in the ordering.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from datasets import DatasetDict, load_from_disk

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from prepare_dataset import apply_alternation


def reorder_split(dataset, column: str = "hallucinated"):
    order = apply_alternation(dataset, enabled=True, column=column)
    if order is None:
        return dataset
    return dataset.select(order)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reorder splits with hallucination-based alternation.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=_REPO_ROOT / "artifacts/data/dsc_python-final",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=_REPO_ROOT / "artifacts/data/dsc_python-final-alternating",
    )
    parser.add_argument(
        "--column",
        default="hallucinated",
        help="Boolean column to alternate on (default: hallucinated).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace output directory if it exists.",
    )
    args = parser.parse_args()

    input_path = args.input.expanduser().resolve()
    output_path = args.output.expanduser().resolve()

    if output_path.exists():
        if not args.overwrite:
            parser.error(
                f"Output {output_path} already exists; pass --overwrite to replace."
            )
        shutil.rmtree(output_path)

    ds = load_from_disk(str(input_path))
    if not isinstance(ds, DatasetDict):
        parser.error(f"Expected DatasetDict at {input_path}")

    out = DatasetDict(
        {
            name: reorder_split(ds[name], column=args.column)
            for name in ds.keys()
        }
    )
    out.save_to_disk(str(output_path))

    for name in out:
        split = out[name]
        n_hall = sum(split[args.column])
        n_non = len(split) - n_hall
        minority = "hallucinated" if n_hall <= n_non else "non-hallucinated"
        first = split[0][args.column]
        print(
            f"{name}: {len(split)} rows "
            f"(non-hallucinated={n_non}, hallucinated={n_hall}, "
            f"minority={minority}, first_row_{args.column}={first})"
        )
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
