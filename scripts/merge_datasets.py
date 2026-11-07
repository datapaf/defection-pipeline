#!/usr/bin/env python3
"""Merge dataset directories, one split at a time.

Rows are concatenated in input order. Pass ``--alternate`` to interleave
them instead, so samples from each dataset take turns while each dataset
keeps its own order.

Columns missing from any input are dropped. Nested fields are the union of
the inputs: a field that only some datasets have is filled with an empty
value on the others.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import Any, Iterable, List, Sequence

from datasets import Dataset, DatasetDict, Features, List as ListFeature, Value, concatenate_datasets, load_from_disk


def alternate_indices(lengths: Sequence[int]) -> List[int]:
    """Return round-robin positions into a concatenation of ``lengths``.

    Dataset order is preserved: index 0 is the first row of the first
    dataset, then the first row of the second, and so on. A dataset that
    runs out is skipped until every row has been placed.
    """
    offsets: List[int] = []
    start = 0
    for length in lengths:
        offsets.append(start)
        start += length
    cursors = [0] * len(lengths)
    order: List[int] = []
    remaining = start
    while remaining:
        for index, length in enumerate(lengths):
            if cursors[index] < length:
                order.append(offsets[index] + cursors[index])
                cursors[index] += 1
                remaining -= 1
    return order


def _unify(features: Sequence[Any]) -> Any:
    if all(isinstance(feature, dict) for feature in features):
        keys: List[str] = []
        seen: set[str] = set()
        for feature in features:
            for key in feature:
                if key not in seen:
                    seen.add(key)
                    keys.append(key)
        return {
            key: _unify([feature[key] for feature in features if key in feature])
            for key in keys
        }
    if all(isinstance(feature, ListFeature) for feature in features):
        return ListFeature(_unify([feature.feature for feature in features]))
    if all(isinstance(feature, Value) for feature in features):
        dtypes = {feature.dtype for feature in features}
        if len(dtypes) != 1:
            raise SystemExit(f"Incompatible value types: {sorted(dtypes)}")
        return Value(features[0].dtype)
    kinds = ", ".join(sorted({type(feature).__name__ for feature in features}))
    raise SystemExit(f"Incompatible feature types: {kinds}")


def _empty(feature: Any) -> Any:
    if isinstance(feature, dict):
        return {key: _empty(sub) for key, sub in feature.items()}
    if isinstance(feature, ListFeature):
        return []
    if isinstance(feature, Value):
        if feature.dtype == "null":
            return None
        if feature.dtype == "bool":
            return False
        if feature.dtype in {"string", "large_string"}:
            return ""
        if feature.dtype.startswith("int") or feature.dtype.startswith("uint"):
            return 0
        if feature.dtype.startswith("float"):
            return 0.0
    raise SystemExit(f"No empty value for feature {feature!r}")


def _project(value: Any, feature: Any) -> Any:
    if isinstance(feature, dict):
        source = value if isinstance(value, dict) else {}
        return {
            key: _project(source[key], sub) if key in source else _empty(sub)
            for key, sub in feature.items()
        }
    if isinstance(feature, ListFeature):
        items = value if isinstance(value, list) else []
        return [_project(item, feature.feature) for item in items]
    if value is None:
        return _empty(feature)
    return value


def _common_features(datasets: Sequence[Dataset]) -> tuple[Features, List[str]]:
    shared = set(datasets[0].column_names)
    for dataset in datasets[1:]:
        shared &= set(dataset.column_names)
    columns = [name for name in datasets[0].column_names if name in shared]
    if not columns:
        raise SystemExit("Datasets have no columns in common")
    dropped = sorted(
        {name for dataset in datasets for name in dataset.column_names if name not in shared}
    )
    features = Features(
        {name: _unify([dataset.features[name] for dataset in datasets]) for name in columns}
    )
    return features, dropped


def _align(dataset: Dataset, features: Features) -> Dataset:
    if dataset.features == features:
        return dataset
    kept = list(features)
    dataset = dataset.select_columns([name for name in kept if name in dataset.column_names])

    def project(row: dict[str, Any]) -> dict[str, Any]:
        return {name: _project(row.get(name), feature) for name, feature in features.items()}

    # Drop the input columns so the writer does not look up fields that
    # exist only on some of the source datasets.
    return dataset.map(project, features=features, remove_columns=dataset.column_names)


def merge_tables(
    datasets: Sequence[Dataset],
    *,
    alternate: bool,
    announce: bool = True,
) -> Dataset:
    features, dropped = _common_features(datasets)
    if announce and dropped:
        print(f"dropping columns not shared by every input: {', '.join(dropped)}")
    aligned = [_align(dataset, features) for dataset in datasets]
    merged = concatenate_datasets(aligned)
    if not alternate:
        return merged
    return merged.select(alternate_indices([len(dataset) for dataset in aligned]))


def merge_loaded(datasets: Sequence[Any], *, alternate: bool) -> Dataset | DatasetDict:
    dicts = [isinstance(dataset, DatasetDict) for dataset in datasets]
    if any(dicts) and not all(dicts):
        raise SystemExit("Cannot mix a single dataset with a split dataset")
    if not dicts[0]:
        return merge_tables(datasets, alternate=alternate)
    split_names = list(datasets[0].keys())
    for dataset in datasets[1:]:
        if list(dataset.keys()) != split_names:
            raise SystemExit(
                f"Split mismatch: {list(dataset.keys())} vs {split_names}"
            )
    merged_splits = {}
    for index, name in enumerate(split_names):
        print(f"merging {name}")
        merged_splits[name] = merge_tables(
            [dataset[name] for dataset in datasets],
            alternate=alternate,
            announce=index == 0,
        )
    return DatasetDict(merged_splits)


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Merge dataset directories.")
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="Dataset directories, merged in this order.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--alternate",
        action="store_true",
        help="Interleave rows across inputs instead of concatenating them.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the output directory if it exists.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if len(args.inputs) < 2:
        parser.error("Pass at least two input datasets")
    output_path = args.output.expanduser().resolve()
    if output_path.exists():
        if not args.overwrite:
            parser.error(f"Output {output_path} already exists; pass --overwrite to replace.")
        shutil.rmtree(output_path)

    loaded = []
    for path in args.inputs:
        resolved = path.expanduser().resolve()
        if not resolved.is_dir():
            parser.error(f"Input path is not a directory: {resolved}")
        print(f"Loading {resolved}")
        loaded.append(load_from_disk(str(resolved)))

    merged = merge_loaded(loaded, alternate=args.alternate)
    merged.save_to_disk(str(output_path))
    saved = merged if isinstance(merged, DatasetDict) else {"train": merged}
    for name, split in saved.items():
        print(f"{name}: {len(split)} rows")
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
