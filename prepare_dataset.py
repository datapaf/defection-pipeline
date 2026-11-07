#!/usr/bin/env python3
"""Split an annotated dataset into train/valid/test subsets by task.

All rows sharing the same ``(dataset, task_id)`` stay in one split so
solutions to the same problem do not leak across train/valid/test.

Produces a ``*-final`` dataset directory alongside the source in
``artifacts/data/``.

Usage::

    python prepare_dataset.py artifacts/data/dsc_python-annotated \\
        --proportion 60/20/20 \\
        --curriculum false \\
        --alternation false
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datasets import ClassLabel, Dataset, DatasetDict, load_from_disk


def _parse_bool(value: str) -> bool:
    """Parse ``"true"/"false"`` (also accepts ``1``/``0``, ``yes``/``no``)."""
    lowered = value.strip().lower()
    if lowered in {"true", "1", "yes", "on"}:
        return True
    if lowered in {"false", "0", "no", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {value!r}")


def count_positive(labels: Sequence[int]) -> int:
    """Return the number of positive (defect) labels in *labels*.

    Prompt positions are marked ``-100`` and are ignored.
    """
    return sum(1 for lbl in labels if lbl > 0)


def parse_proportion(proportion_str: str) -> List[float]:
    """Parse ``"60/20/20"`` into ``[0.6, 0.2, 0.2]``."""
    parts = [float(x) for x in proportion_str.split("/")]
    total = sum(parts)
    if total <= 0:
        raise ValueError(f"Proportions must sum to a positive number, got {total}")
    return [p / total for p in parts]


def apply_curriculum(
    dataset: Dataset, direction: str
) -> Optional[List[int]]:
    """Return a row ordering for curriculum learning, or ``None`` when idle.

    ``"false"`` – no reordering (random).
    ``"asc"``   – easiest first (fewest positive labels → most).
    ``"desc"``  – hardest first (most positive labels → fewest).
    """
    if direction == "false":
        return None

    difficulty = [count_positive(labels) for labels in dataset["uncertainty_labels"]]
    order = list(range(len(dataset)))
    order.sort(key=lambda i: difficulty[i], reverse=(direction == "desc"))
    return order


def apply_alternation(
    dataset: Dataset,
    enabled: bool,
    column: str = "_is_failed",
) -> Optional[List[int]]:
    """Place minority-class rows evenly among majority-class rows.

    When *enabled* is ``True``, the less frequent label in *column* is the
    minority. The output order is a sequence of majority runs followed by one
    minority row each, with the ``len(minority) + 1`` majority runs as equal
    in size as possible. Index ``0`` is always majority.

    For ``column="hallucinated"``, when hallucinated rows are the minority,
    each minority (``True``) row follows a block of non-hallucinated
    (``False``) rows.
    """
    if not enabled:
        return None

    if column not in dataset.column_names:
        raise KeyError(f"Column {column!r} not in dataset: {dataset.column_names}")

    flags = list(dataset[column])
    positive_idx = [i for i, flag in enumerate(flags) if flag]
    negative_idx = [i for i, flag in enumerate(flags) if not flag]
    if not positive_idx or not negative_idx:
        return None

    if len(positive_idx) <= len(negative_idx):
        minority, majority = positive_idx, negative_idx
    else:
        minority, majority = negative_idx, positive_idx

    n_majority = len(majority)
    n_minority = len(minority)
    result: List[int] = []
    maj_i = 0
    for min_i in range(n_minority):
        target_maj = (min_i + 1) * n_majority // (n_minority + 1)
        while maj_i < target_maj:
            result.append(majority[maj_i])
            maj_i += 1
        result.append(minority[min_i])
    while maj_i < n_majority:
        result.append(majority[maj_i])
        maj_i += 1
    return result


def _load_input_dataset(path: Path) -> Dataset | DatasetDict:
    """Load a ``save_to_disk`` directory or a directory of ``*.parquet`` files."""
    path = path.expanduser().resolve()
    if (path / "dataset_dict.json").is_file() or (path / "dataset_info.json").is_file() or (
        path / "state.json"
    ).is_file():
        return load_from_disk(str(path))

    import pyarrow.parquet as pq

    files = sorted(
        child
        for child in path.iterdir()
        if child.is_file() and child.suffix.lower() == ".parquet"
    )
    if not files:
        raise FileNotFoundError(
            f"No HuggingFace save_to_disk metadata or parquet files in {path}"
        )
    if len(files) == 1:
        return Dataset(pq.read_table(files[0]))
    return DatasetDict({file_path.stem: Dataset(pq.read_table(file_path)) for file_path in files})


def _task_key(dataset_name: str, task_id: str) -> Tuple[str, str]:
    return (dataset_name, task_id)


def _group_rows_by_task(dataset: Dataset) -> Tuple[List[Tuple[str, str]], Dict[Tuple[str, str], List[int]]]:
    """Map each ``(dataset, task_id)`` to row indices (stable task order)."""
    task_order: List[Tuple[str, str]] = []
    seen: set[Tuple[str, str]] = set()
    task_to_indices: Dict[Tuple[str, str], List[int]] = defaultdict(list)
    for i, (dataset_name, task_id) in enumerate(zip(dataset["dataset"], dataset["task_id"])):
        key = _task_key(str(dataset_name), str(task_id))
        task_to_indices[key].append(i)
        if key not in seen:
            seen.add(key)
            task_order.append(key)
    return task_order, task_to_indices


def _rows_for_tasks(
    task_order: Sequence[Tuple[str, str]],
    task_to_indices: Dict[Tuple[str, str], List[int]],
    task_idxs: Sequence[int],
) -> List[int]:
    row_indices: List[int] = []
    for task_idx in task_idxs:
        row_indices.extend(task_to_indices[task_order[task_idx]])
    row_indices.sort()
    return row_indices


def split_by_tasks(
    dataset: Dataset,
    failed_flags: Sequence[bool],
    proportions: Sequence[float],
    *,
    seed: int,
    stratify: bool,
) -> Tuple[Dataset, Dataset, Dataset]:
    """Assign whole tasks to train/valid/test (no task appears in more than one split)."""
    if len(proportions) != 3:
        raise ValueError(f"Expected three proportions, got {len(proportions)}")

    train_frac, valid_frac, test_frac = proportions
    rest_size = valid_frac + test_frac

    task_order, task_to_indices = _group_rows_by_task(dataset)
    n_tasks = len(task_order)
    task_failed = [
        any(failed_flags[i] for i in task_to_indices[key]) for key in task_order
    ]
    tasks_ds = Dataset.from_dict(
        {
            "task_idx": list(range(n_tasks)),
            "_is_failed": task_failed,
        }
    )
    tasks_ds = tasks_ds.cast_column(
        "_is_failed", ClassLabel(num_classes=2, names=["passed", "failed"])
    )
    stratify_by = "_is_failed" if stratify else None

    print(
        f"task split: {n_tasks} tasks, train vs rest @ "
        f"{1 - rest_size:.1%}/{rest_size:.1%} (stratify={bool(stratify_by)})"
    )
    first = tasks_ds.train_test_split(
        test_size=rest_size,
        seed=seed,
        stratify_by_column=stratify_by,
        load_from_cache_file=False,
    )
    print(
        f"task split: valid vs test @ "
        f"{1 - test_frac / rest_size:.1%}/{test_frac / rest_size:.1%}"
    )
    second = first["test"].train_test_split(
        test_size=test_frac / rest_size,
        seed=seed,
        stratify_by_column=stratify_by,
        load_from_cache_file=False,
    )

    train_rows = _rows_for_tasks(
        task_order, task_to_indices, first["train"]["task_idx"]
    )
    valid_rows = _rows_for_tasks(
        task_order, task_to_indices, second["train"]["task_idx"]
    )
    test_rows = _rows_for_tasks(
        task_order, task_to_indices, second["test"]["task_idx"]
    )
    return (
        dataset.select(train_rows),
        dataset.select(valid_rows),
        dataset.select(test_rows),
    )


def _reorder_train(
    dataset: Dataset,
    *,
    curriculum: str,
    alternation: bool,
) -> Dataset:
    """Apply curriculum then alternation ordering to the train subset."""
    base = apply_curriculum(dataset, curriculum)
    if base is not None:
        dataset = dataset.select(base)
    order = apply_alternation(dataset, alternation)
    if order is not None:
        dataset = dataset.select(order)
    return dataset


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Split an annotated dataset into train/valid/test subsets.",
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Path to the *-annotated dataset directory.",
    )
    parser.add_argument(
        "--proportion",
        default="60/20/20",
        help="Slash-separated train/valid/test proportions (default: 60/20/20).",
    )
    parser.add_argument(
        "--stratification",
        type=_parse_bool,
        default=True,
        help="Stratify failed/passed samples across splits (boolean; default: true).",
    )
    parser.add_argument(
        "--curriculum",
        default="false",
        choices=["false", "asc", "desc"],
        help="Curriculum ordering for the train subset (default: false).",
    )
    parser.add_argument(
        "--alternation",
        type=_parse_bool,
        default=False,
        help="Space the minority class evenly inside the majority class in the "
        "train subset (boolean; default: false).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0).",
    )
    args = parser.parse_args(argv)

    proportions = parse_proportion(args.proportion)
    if len(proportions) != 3:
        parser.error(
            f"Exactly three proportions expected (train/valid/test), "
            f"got {len(proportions)}"
        )

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_dir():
        parser.error(f"Input path is not a directory: {input_path}")

    print(f"Loading {input_path} ...")
    dataset = _load_input_dataset(input_path)
    if isinstance(dataset, DatasetDict):
        print("  input is a DatasetDict; merging all splits into one dataset.")
        merged: List[Dict[str, Any]] = []
        for split_name in dataset:
            for item in dataset[split_name]:
                row = dict(item)
                if "split" not in row:
                    row["split"] = split_name
                merged.append(row)
        dataset = Dataset.from_list(merged)

    n_total = len(dataset)
    failed_flags = [
        any(lbl > 0 for lbl in (labels or []))
        for labels in dataset["uncertainty_labels"]
    ]
    n_failed = sum(failed_flags)
    n_passed = n_total - n_failed
    print(
        f"Loaded {n_total} rows  "
        f"(passed={n_passed}, failed={n_failed}, "
        f"failed_rate={n_failed / n_total:.1%})"
    )

    dataset = dataset.add_column("_is_failed", failed_flags)
    dataset = dataset.cast_column(
        "_is_failed", ClassLabel(num_classes=2, names=["passed", "failed"])
    )

    train_ds, valid_ds, test_ds = split_by_tasks(
        dataset,
        failed_flags,
        proportions,
        seed=args.seed,
        stratify=args.stratification,
    )

    train_ds = _reorder_train(
        train_ds,
        curriculum=args.curriculum,
        alternation=args.alternation,
    )

    for name, subset in (("train", train_ds), ("valid", valid_ds), ("test", test_ds)):
        subset_failed = sum(bool(f) for f in subset["_is_failed"])
        n_tasks = len(
            {_task_key(str(ds), str(tid)) for ds, tid in zip(subset["dataset"], subset["task_id"])}
        )
        print(
            f"  {name}: {len(subset)} rows, {n_tasks} tasks  "
            f"(passed={len(subset) - subset_failed}, failed={subset_failed})"
        )

    final = DatasetDict(
        {
            name: subset.remove_columns(["_is_failed"])
            for name, subset in (("train", train_ds), ("valid", valid_ds), ("test", test_ds))
        }
    )

    parent = input_path.parent
    stem = input_path.name
    if stem == "augmented":
        out_name = "final"
    elif "-annotated" in stem:
        out_name = stem.replace("-annotated", "-final")
    else:
        out_name = f"{stem}-final"
    output_path = parent / out_name

    print(f"Saving {output_path} ...")
    if output_path.exists():
        answer = input(
            f"Output dataset {output_path} already exists. Rewrite it? [Y/n] "
        )
        if answer.strip().lower() not in {"", "y", "yes"}:
            print("Aborted.")
            return
        shutil.rmtree(output_path)
    final.save_to_disk(str(output_path))
    print("Done.")


if __name__ == "__main__":
    main()
