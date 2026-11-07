#!/usr/bin/env python3
"""Convert per-token defect labels in *-final datasets to BIO format.

For INSRT (label 2), the token immediately before the anchor is also marked
INSRT so single-token insertions become two-token spans before BIO encoding.

Usage::

    python make_bio.py artifacts/data/dsc_python-final
"""

from __future__ import annotations

import argparse
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterable, List, Sequence

from datasets import Dataset, DatasetDict, load_from_disk

IGNORE_LABEL = -100
CLASS_NAMES = {0: "O", 1: "RWRT", 2: "INSRT", 3: "RM"}


def expand_insrt_labels(labels: Sequence[int]) -> List[int]:
    """Mark the clean token before each INSRT anchor as INSRT as well."""
    expanded = list(labels)
    for idx, label in enumerate(expanded):
        if label != 2 or idx == 0:
            continue
        if expanded[idx - 1] == 0:
            expanded[idx - 1] = 2
    return expanded


def labels_to_bio(labels: Sequence[int]) -> List[str]:
    """Convert integer defect labels to BIO string tags."""
    bio: List[str] = []
    for idx, label in enumerate(labels):
        if label == IGNORE_LABEL:
            bio.append(str(IGNORE_LABEL))
            continue
        if label not in CLASS_NAMES:
            raise ValueError(f"Unsupported label {label!r} at position {idx}")
        if label == 0:
            bio.append("O")
            continue

        class_name = CLASS_NAMES[label]
        prev_label = labels[idx - 1] if idx > 0 else IGNORE_LABEL
        if prev_label == label:
            bio.append(f"I-{class_name}")
        else:
            bio.append(f"B-{class_name}")
    return bio


def convert_uncertainty_labels(labels: Sequence[int]) -> List[str]:
    """Expand INSRT anchors, then encode the sequence in BIO format."""
    return labels_to_bio(expand_insrt_labels(labels))


def _output_path(input_path: Path) -> Path:
    stem = input_path.name
    if stem.endswith("-final"):
        return input_path.with_name(f"{stem}-bio")
    return input_path.with_name(f"{stem}-bio")


def _collect_unique_labels(dataset: DatasetDict) -> List[str]:
    counts: Counter[str] = Counter()
    for split in dataset:
        for labels in dataset[split]["uncertainty_labels"]:
            counts.update(labels)
    return sorted(counts)


def convert_dataset(dataset: Dataset | DatasetDict) -> Dataset | DatasetDict:
    def _map_row(row: dict) -> dict:
        row = dict(row)
        row["uncertainty_labels"] = convert_uncertainty_labels(row["uncertainty_labels"])
        return row

    if isinstance(dataset, DatasetDict):
        return DatasetDict({name: split.map(_map_row) for name, split in dataset.items()})
    return dataset.map(_map_row)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Convert *-final dataset labels to BIO format.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to a *-final dataset directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rewrite the output dataset if it already exists.",
    )
    args = parser.parse_args(argv)

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_dir():
        parser.error(f"Input path is not a directory: {input_path}")
    if not input_path.name.endswith("-final"):
        parser.error(
            f"Expected a *-final dataset directory, got {input_path.name!r}"
        )

    output_path = _output_path(input_path)
    if output_path.exists():
        if not args.overwrite:
            parser.error(
                f"Output dataset already exists: {output_path}. "
                "Pass --overwrite to replace it."
            )
        shutil.rmtree(output_path)

    print(f"Loading {input_path} ...")
    dataset = load_from_disk(str(input_path))
    print(f"Converting labels to BIO and saving {output_path} ...")
    bio_dataset = convert_dataset(dataset)
    bio_dataset.save_to_disk(str(output_path))

    unique_labels = _collect_unique_labels(bio_dataset)
    print("Unique BIO labels:")
    for label in unique_labels:
        print(f"  {label}")


if __name__ == "__main__":
    main()
