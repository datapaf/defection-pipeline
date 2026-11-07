from __future__ import annotations

"""
Local web visualizer for Defection pipeline outputs.

Discovers Hugging Face datasets on disk and serves an explorer where you can
select a dataset and inspect each sample's fields.
"""

import argparse
import base64
import io
import json
import re
import sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, unquote, urlparse


HTML_PATH = Path(__file__).with_name("visualizer.html")
STATIC_DIR = Path(__file__).with_name("static")
_STATIC_MIME_TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".map": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
}
_SKIP_DIR_NAMES = {
    ".cache",
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "__pycache__",
    "node_modules",
    "workspace",
}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Serve a local web visualizer for Defection HF datasets."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        default=None,
        help="Optional dataset directory or id to preselect",
    )
    parser.add_argument(
        "--root",
        action="append",
        dest="roots",
        default=None,
        help="Directory to scan for HF datasets (repeatable; default: artifacts/)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for the local web app (default: %(default)s)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port for the local web app (default: %(default)s)",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help=argparse.SUPPRESS,
    )
    return parser.parse_args(argv)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def is_save_to_disk_dataset_dir(path: Path) -> bool:
    """True for datasets written with ``Dataset.save_to_disk`` / ``DatasetDict``."""
    if not path.is_dir():
        return False
    if (path / "dataset_dict.json").is_file():
        return True
    return (path / "dataset_info.json").is_file() and (path / "state.json").is_file()


def is_parquet_dataset_dir(path: Path) -> bool:
    """True for Hub-style dirs that hold one or more ``*.parquet`` shards."""
    if not path.is_dir():
        return False
    try:
        return any(
            child.is_file() and child.suffix.lower() == ".parquet"
            for child in path.iterdir()
        )
    except OSError:
        return False


def is_hf_dataset_dir(path: Path) -> bool:
    return is_save_to_disk_dataset_dir(path) or is_parquet_dataset_dir(path)


def discover_dataset_dirs(roots: Sequence[Path], *, max_depth: int = 4) -> List[Path]:
    # Depth 4 reaches Hub layouts like artifacts/data/<repo>/<lang>/samples.
    found: List[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        resolved = path.resolve()
        key = str(resolved)
        if key in seen or not is_hf_dataset_dir(resolved):
            return
        seen.add(key)
        found.append(resolved)

    for root in roots:
        root = Path(root).expanduser().resolve()
        if not root.exists():
            continue
        add(root)
        if not root.is_dir():
            continue
        stack = [(root, 0)]
        while stack:
            current, depth = stack.pop()
            if depth >= max_depth:
                continue
            try:
                children = sorted(current.iterdir())
            except OSError:
                continue
            for child in children:
                if not child.is_dir() or child.name in _SKIP_DIR_NAMES:
                    continue
                is_dataset = is_hf_dataset_dir(child)
                add(child)
                if not is_dataset:
                    stack.append((child, depth + 1))
    found.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return found


def _load_parquet_dataset(path: Path):
    """Load a directory of ``*.parquet`` files as a Dataset or DatasetDict."""
    import pyarrow.parquet as pq
    from datasets import Dataset, DatasetDict

    files = sorted(
        child
        for child in path.iterdir()
        if child.is_file() and child.suffix.lower() == ".parquet"
    )
    if not files:
        raise FileNotFoundError(f"No parquet files in dataset directory: {path}")

    def _one(file_path: Path) -> Any:
        return Dataset(pq.read_table(file_path))

    if len(files) == 1:
        return _one(files[0])
    return DatasetDict({file_path.stem: _one(file_path) for file_path in files})


def _load_raw_dataset(path: Path):
    """Load either a ``save_to_disk`` directory or a Hub/parquet directory."""
    path = path.expanduser().resolve()
    if is_save_to_disk_dataset_dir(path):
        from datasets import load_from_disk

        return load_from_disk(str(path))
    if is_parquet_dataset_dir(path):
        return _load_parquet_dataset(path)
    raise ValueError(
        f"Not a recognized HF dataset directory (save_to_disk or parquet): {path}"
    )


def _parquet_num_rows(file_path: Path) -> int:
    import pyarrow.parquet as pq

    return int(pq.ParquetFile(str(file_path)).metadata.num_rows)


def _dataset_n_rows(path: Path) -> int:
    """Count rows from parquet/HF metadata without loading the full table."""
    path = path.expanduser().resolve()
    if is_parquet_dataset_dir(path):
        files = sorted(
            child
            for child in path.iterdir()
            if child.is_file() and child.suffix.lower() == ".parquet"
        )
        return sum(_parquet_num_rows(file_path) for file_path in files)

    if is_save_to_disk_dataset_dir(path):
        # Prefer split-state metadata written by datasets.save_to_disk.
        state_files = list(path.glob("**/state.json"))
        if state_files:
            total = 0
            for state_path in state_files:
                try:
                    state = json.loads(state_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if "num_rows" in state:
                    total += int(state["num_rows"])
                    continue
                # Arrow shard metadata usually lists lengths under _data_files / fragments.
                lengths = state.get("shard_lengths") or state.get("num_examples")
                if isinstance(lengths, list):
                    total += sum(int(x) for x in lengths)
                elif isinstance(lengths, int):
                    total += int(lengths)
            if total:
                return total
        from datasets import DatasetDict

        dataset = _load_raw_dataset(path)
        if isinstance(dataset, DatasetDict):
            return sum(len(split) for split in dataset.values())
        return len(dataset)

    raise ValueError(f"Not a recognized HF dataset directory: {path}")


def catalog_entry(path: Path, *, roots: Sequence[Path]) -> Dict[str, Any]:
    label = path.name
    dataset_id = path.name
    for root in roots:
        try:
            relative = path.resolve().relative_to(Path(root).resolve())
            dataset_id = relative.as_posix()
            label = dataset_id
            break
        except ValueError:
            continue
    try:
        n_rows = _dataset_n_rows(path)
    except Exception:  # pylint: disable=broad-except
        n_rows = -1
    return {
        "id": dataset_id,
        "label": label,
        "path": str(path),
        "n_rows": n_rows,
        "mtime": path.stat().st_mtime,
    }


MAX_DIFFERENTIAL_CASES_SHOWN = 40
_DIFFERENTIAL_CACHE: Dict[Tuple[str, float, float], Tuple[Dict[Any, Any], Dict[Any, Any]]] = {}


def _sidecar_path(path: Path, suffix: str) -> Path:
    return path.parent / f"{path.name}.{suffix}"


def _iter_jsonl(path: Path):
    if not path.is_file():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def _summarize_cases(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    failing = [record for record in records if not record["ok"]]
    return {
        "total": len(records),
        "passed": len(records) - len(failing),
        "failing": failing,
    }


def _load_differential_index(path: Path) -> Tuple[Dict[Any, Any], Dict[Any, Any]]:
    """Index per-case differential outputs written beside an HF dataset.

    Returns ``(solution_by_run, candidate_by_sample)``:
    - ``solution_by_run[(dataset, task_id, run_id)]``: summary of the reference
      solution's differential cases, from ``<name>.test_cases.jsonl``.
    - ``candidate_by_sample[(dataset, task_id, model, model_output)]``: summary of
      a stored sample's differential cases, from ``<name>.sample_attempts.jsonl``.
    """
    cases_path = _sidecar_path(path, "test_cases.jsonl")
    attempts_path = _sidecar_path(path, "sample_attempts.jsonl")
    stamps = tuple(p.stat().st_mtime if p.is_file() else 0.0 for p in (cases_path, attempts_path))
    cache_key = (str(path), stamps[0], stamps[1])
    cached = _DIFFERENTIAL_CACHE.get(cache_key)
    if cached is not None:
        return cached

    solution_cases: Dict[Tuple[str, str, str], Dict[str, Dict[str, Any]]] = {}
    for record in _iter_jsonl(cases_path):
        if "target_reference_status" not in record:
            continue
        group_key = (str(record.get("dataset")), str(record.get("task_id")), str(record.get("run_id")))
        # Translation retries re-record the same case_id; the last record wins.
        solution_cases.setdefault(group_key, {})[str(record.get("case_id"))] = {
            "origin": str(record.get("origin") or ""),
            "args": str(record.get("args_json") or ""),
            "expected": str(record.get("python_result_json")),
            "actual": str(record.get("target_reference_result_json")),
            "ok": bool(record.get("behavior_match")),
            "error": str(record.get("target_reference_error") or ""),
        }
    solution_by_run = {
        key: _summarize_cases(list(cases.values())) for key, cases in solution_cases.items()
    }

    candidate_by_sample: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    for event in _iter_jsonl(attempts_path):
        if event.get("decision") != "stored" or not event.get("differential_test_results"):
            continue
        records = [
            {
                "origin": str(case.get("origin") or ""),
                "args": str(case.get("expected_args_after_json") or ""),
                "expected": str(case.get("expected_json")),
                "actual": str(case.get("actual_json")),
                "ok": case.get("status") == "pass",
                "error": str(case.get("error") or ""),
            }
            for case in event["differential_test_results"]
        ]
        key = (
            str(event.get("dataset")),
            str(event.get("task_id")),
            str(event.get("model")),
            str(event.get("model_output") or ""),
        )
        candidate_by_sample[key] = {
            "status": str(event.get("differential_execution_status") or ""),
            **_summarize_cases(records),
        }

    result = (solution_by_run, candidate_by_sample)
    _DIFFERENTIAL_CACHE.clear()
    _DIFFERENTIAL_CACHE[cache_key] = result
    return result


def _format_differential(title: str, status: str, summary: Optional[Dict[str, Any]]) -> str:
    if summary is None:
        return "(no per-case differential records found for this row)"
    lines = [
        f"{title}: {status or 'not recorded'}",
        f"{summary['passed']}/{summary['total']} cases matched",
    ]
    failing = summary["failing"]
    for case in failing[:MAX_DIFFERENTIAL_CASES_SHOWN]:
        line = (
            f"- [{case['origin']}] args={case['args']} "
            f"expected={case['expected']} actual={case['actual']}"
        )
        if case["error"]:
            line += f" error={case['error']}"
        lines.append(line)
    if len(failing) > MAX_DIFFERENTIAL_CASES_SHOWN:
        lines.append(f"... {len(failing) - MAX_DIFFERENTIAL_CASES_SHOWN} more failing cases not shown")
    return "\n".join(lines)


def _with_differential(row: Dict[str, Any], index: Tuple[Dict[Any, Any], Dict[Any, Any]]) -> Dict[str, Any]:
    solution_by_run, candidate_by_sample = index
    dataset = str(row.get("dataset") or "")
    task_id = str(row.get("task_id") or "")
    solution = solution_by_run.get((dataset, task_id, str(row.get("run_id") or "")))
    if solution is not None:
        solution_status = "pass" if not solution["failing"] else "fail"
    else:
        solution_status = ""
    candidate = candidate_by_sample.get(
        (dataset, task_id, str(row.get("model") or ""), str(row.get("model_output") or ""))
    )
    row["model_differential"] = _format_differential(
        "differential", candidate["status"] if candidate else "", candidate
    )
    row["solution_differential"] = _format_differential("differential", solution_status, solution)
    return row


def _load_dataset_records(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load raw HF rows with split tags; defer expensive per-row normalization."""
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"HF dataset not found: {path}\n"
            f"Run the pipeline first so it writes output_dataset."
        )
    if not path.is_dir():
        raise ValueError(f"Expected an HF dataset directory, got: {path}")

    from datasets import DatasetDict

    dataset = _load_raw_dataset(path)
    rows: List[Dict[str, Any]] = []
    splits: Dict[str, int] = {}
    if isinstance(dataset, DatasetDict):
        for split_name, split in dataset.items():
            splits[split_name] = len(split)
            for item in split:
                row = dict(item)
                row["split"] = split_name
                rows.append(row)
    else:
        for item in dataset:
            rows.append(dict(item))
    return rows, splits


def load_dataset(path: Path) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Load and fully normalize every row (legacy eager path)."""
    records, splits = _load_dataset_records(path)
    index = _load_differential_index(path)
    return [_normalize_row(_with_differential(row, index)) for row in records], splits


def load_rows(path: Path) -> List[Dict[str, Any]]:
    """Load rows from a Hugging Face dataset directory on disk."""
    rows, _splits = load_dataset(path)
    return rows


def _row_hallucinated(row: Dict[str, Any]) -> bool:
    if row.get("hallucinated") is not None:
        return bool(row.get("hallucinated"))
    execution_text = str(
        row.get("model_output_execution") or row.get("execution") or ""
    )
    return _infer_execution_status(execution_text) != "pass"


def _list_row(row: Dict[str, Any], *, row_id: int) -> Dict[str, Any]:
    """Compact sidebar/filter fields; heavy detail is fetched on demand."""
    meta = row.get("meta")
    try:
        idx = int(row.get("idx", 0))
    except (TypeError, ValueError):
        idx = 0
    split = str(row.get("split") or "")
    if split not in {"train", "valid", "test"}:
        split = ""
    target_language = str(
        row.get("target_language") or _language_from_meta(meta) or ""
    )
    language = _display_language(target_language)
    tags = [str(tag) for tag in (row.get("augmentation_tags") or [])]
    try:
        parent_idx = int(
            row.get("augmentation_parent_idx")
            if row.get("augmentation_parent_idx") is not None
            else -1
        )
    except (TypeError, ValueError):
        parent_idx = -1
    return {
        "row_id": row_id,
        "idx": idx,
        "split": split,
        "model": str(row.get("model") or ""),
        "dataset": str(row.get("dataset") or ""),
        "task_id": str(row.get("task_id") or ""),
        "target_language": target_language,
        "source_language": str(row.get("source_language") or ""),
        "language": language,
        "hallucinated": _row_hallucinated(row),
        "execution_status": _infer_execution_status(
            str(row.get("model_output_execution") or row.get("execution") or "")
        ),
        "augmentation_tags": tags,
        "augmentation_parent_idx": parent_idx,
    }


def _list_search_text(
    row: Dict[str, Any], *, language: str, tags: Sequence[str]
) -> str:
    parts = [
        row.get("task_id"),
        row.get("model"),
        row.get("dataset"),
        language,
        row.get("target_language"),
        row.get("source_language"),
        " ".join(tags),
        row.get("model_output"),
        row.get("raw_model_output"),
        row.get("closest_gt"),
        row.get("annotated_sample"),
        row.get("fixed_sample"),
        row.get("question"),
        row.get("reply"),
        row.get("model_output_execution"),
        row.get("closest_gt_execution"),
        row.get("annotator_analysis"),
        row.get("defect_explanations"),
        row.get("defect_fixes"),
        row.get("annotation_review_feedback"),
        row.get("translation_review_feedback"),
        row.get("sampling_review_feedback"),
        row.get("augmentation_info"),
    ]
    return "\n".join(str(part) for part in parts if part).lower()


def _normalize_row(row: Dict[str, Any]) -> Dict[str, Any]:
    try:
        idx = int(row.get("idx", 0))
    except (TypeError, ValueError):
        idx = 0

    split = str(row.get("split") or "")
    if split not in {"train", "valid", "test"}:
        split = ""

    execution_text = str(
        row.get("model_output_execution")
        or row.get("execution")
        or ""
    )
    closest_gt_execution = str(row.get("closest_gt_execution") or "")
    meta = row.get("meta")
    original = _artifact_group(
        row.get("original"),
        prompt=row.get("original_prompt"),
        solution=row.get("original_solution"),
        tests=row.get("original_tests"),
    )
    translated = _artifact_group(
        row.get("translated"),
        prompt=row.get("translated_prompt"),
        solution=row.get("translated_solution") or row.get("closest_gt"),
        tests=row.get("translated_tests")
        or (meta.get("test") if isinstance(meta, dict) else ""),
    )

    token_defect_tooltips, token_defect_span_ids = _token_defect_metadata(row)
    tokenized_sample = row.get("tokenized_sample") or []
    uncertainty_labels = row.get("uncertainty_labels") or []
    prompt_tokens = row.get("prompt_tokens") or []
    display_tokens = _compose_display_tokens(prompt_tokens, tokenized_sample, uncertainty_labels)
    prompt_prefix = len(display_tokens) - len(tokenized_sample)

    return {
        "idx": idx,
        "split": split,
        "model": str(row.get("model") or ""),
        "dataset": str(row.get("dataset") or ""),
        "task_id": str(row.get("task_id") or ""),
        "meta": _as_pretty_json(meta),
        "model_output": str(row.get("model_output") or ""),
        "raw_model_output": str(row.get("raw_model_output") or ""),
        "closest_gt": str(row.get("closest_gt") or ""),
        "tests": _tests_from_meta(meta),
        "question": _question_from_meta(meta),
        "prompt": _prompt_from_meta(meta),
        "sampling_prompt": _sampling_prompt_from_meta(meta),
        "target_language": str(row.get("target_language") or _language_from_meta(meta) or ""),
        "source_language": str(row.get("source_language") or ""),
        "original": original,
        "translated": translated,
        "language": _display_language(
            str(row.get("target_language") or "") or _language_from_meta(meta)
        ),
        "execution": execution_text,
        "model_output_execution": execution_text,
        "closest_gt_execution": closest_gt_execution,
        "execution_status": _infer_execution_status(execution_text),
        "closest_gt_execution_status": _infer_execution_status(closest_gt_execution),
        # Aggregate translated-test result is only one input to correctness.
        # Surface the differential and final labels so a row whose tests pass
        # but whose differential suite fails is not displayed as passing.
        "model_differential": str(row.get("model_differential") or ""),
        "solution_differential": str(row.get("solution_differential") or ""),
        "model_output_execution_status": str(row.get("model_output_execution_status") or ""),
        "differential_execution_status": str(row.get("differential_execution_status") or ""),
        "final_correctness_status": str(row.get("final_correctness_status") or ""),
        "all_tries_correct": bool(row.get("all_tries_correct")),
        "hallucinated": bool(
            row.get("hallucinated")
            if row.get("hallucinated") is not None
            else _infer_execution_status(execution_text) != "pass"
        ),
        "translation_review_feedback": str(row.get("translation_review_feedback") or ""),
        "sampling_review_feedback": str(row.get("sampling_review_feedback") or ""),
        "annotated_sample": str(row.get("annotated_sample") or ""),
        "fixed_sample": str(row.get("fixed_sample") or ""),
        "fixed_sample_execution": str(row.get("fixed_sample_execution") or ""),
        "annotator_analysis": str(row.get("annotator_analysis") or ""),
        "defect_explanations": _as_pretty_indexed_json(row.get("defect_explanations")),
        "defect_fixes": _as_pretty_indexed_json(row.get("defect_fixes")),
        "annotation_review_feedback": str(row.get("annotation_review_feedback") or ""),
        "annotation_approved": row.get("annotation_approved"),
        "tokenized_sample": tokenized_sample,
        "uncertainty_labels": uncertainty_labels,
        "prompt_tokens": prompt_tokens,
        "prompt_len": int(row.get("prompt_len") or 0),
        "tokenized_full_sample": display_tokens,
        "token_defect_tooltips": [""] * prompt_prefix + token_defect_tooltips,
        "token_defect_span_ids": [None] * prompt_prefix + token_defect_span_ids,
        "question": str(row.get("question") or ""),
        "reply": str(row.get("reply") or ""),
        "full_input": str(row.get("full_input") or ""),
        "augmentation_tags": [str(tag) for tag in (row.get("augmentation_tags") or [])],
        "augmentation_parent_idx": int(
            row.get("augmentation_parent_idx")
            if row.get("augmentation_parent_idx") is not None
            else -1
        ),
        "augmentation_info": str(row.get("augmentation_info") or ""),
        "translation_prompts": _translation_prompts(meta),
        "raw_json": json.dumps(row, indent=2, ensure_ascii=False, default=str),
    }


def _compose_display_tokens(
    prompt_tokens: List[Any],
    reply_tokens: List[Any],
    labels: List[Any],
) -> List[str]:
    """Compose the token list shown in the uncertainty-labels section.

    Prefers the full prompt + reply token list aligned 1:1 with the
    ``uncertainty_labels``. Falls back to legacy reply-only rows.
    """
    full_tokens = [str(token) for token in (prompt_tokens or [])] + [
        str(token) for token in (reply_tokens or [])
    ]
    if len(full_tokens) == len(labels):
        return full_tokens
    if len(reply_tokens) == len(labels):
        return [str(token) for token in reply_tokens]
    return []


def _token_defect_metadata(row: Dict[str, Any]) -> Tuple[List[str], List[Optional[int]]]:
    tokens = row.get("tokenized_sample") or []
    labels = row.get("uncertainty_labels") or []
    if not tokens:
        return [], []
    if len(labels) > len(tokens):
        labels = labels[-len(tokens) :]
    if len(tokens) != len(labels):
        return [], []

    explanations = _defect_explanations_dict(row.get("defect_explanations"))

    annotated = str(row.get("annotated_sample") or "")
    model_output = str(row.get("model_output") or "")
    if not annotated:
        return [""] * len(tokens), [None] * len(tokens)

    try:
        spans = _parse_defect_spans(annotated, model_output)
    except Exception:
        return [""] * len(tokens), [None] * len(tokens)

    token_spans: List[tuple[int, int]] = []
    pos = 0
    for token in tokens:
        start = pos
        pos += len(str(token))
        token_spans.append((start, pos))

    tooltips: List[str] = []
    span_ids: List[Optional[int]] = []
    for idx, (ts, te) in enumerate(token_spans):
        label = int(labels[idx] or 0)
        if not label:
            tooltips.append("")
            span_ids.append(None)
            continue
        span = _matching_defect_span(
            ts,
            te,
            label,
            spans,
            token_index=idx,
            token_count=len(tokens),
        )
        if span is None:
            tooltips.append("")
            span_ids.append(None)
            continue
        explanation = explanations.get(str(span.global_index), "")
        tooltips.append(explanation)
        span_ids.append(int(span.global_index))
    return tooltips, span_ids


def _token_defect_tooltips(row: Dict[str, Any]) -> List[str]:
    tooltips, _ = _token_defect_metadata(row)
    return tooltips


def _defect_explanations_dict(value: Any) -> Dict[str, str]:
    if not value:
        return {}
    if isinstance(value, dict):
        return {str(key): str(text) for key, text in value.items() if text}
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return {str(key): str(text) for key, text in parsed.items() if text}
    return {}


def _annotation_import_path() -> Path:
    return Path(__file__).resolve().parents[2] / "annotation"


def _ensure_annotation_import_path() -> None:
    annotation_path = str(_annotation_import_path())
    if annotation_path not in sys.path:
        sys.path.insert(0, annotation_path)


def _parse_defect_spans(annotated_sample: str, model_output: str):
    _ensure_annotation_import_path()
    from annotation_pipeline.defect_tags import (
        DefectTagParseError,
        parse_defect_spans as parse_spec_tags,
    )

    try:
        return parse_spec_tags(annotated_sample, model_output)
    except DefectTagParseError:
        pass

    repo_root = Path(__file__).resolve().parents[2]
    repo_root_str = str(repo_root)
    if repo_root_str not in sys.path:
        sys.path.insert(0, repo_root_str)
    from defection_agents.defect_tags import parse_defect_spans as parse_legacy_tags

    return parse_legacy_tags(annotated_sample, model_output)


def _matching_defect_span(
    token_start: int,
    token_end: int,
    label: int,
    spans: Sequence[Any],
    *,
    token_index: int,
    token_count: int,
) -> Any | None:
    candidates = []
    for span in spans:
        expected = 1 if span.kind == "RWRT" else 2 if span.kind == "INSRT" else 3
        if expected != label:
            continue
        if span.start == span.end:
            if label == 2 and token_index == token_count - 1:
                candidates.append(span)
        elif token_start < span.end and span.start < token_end:
            candidates.append(span)
    if not candidates:
        return None
    return candidates[0]


def _artifact_group(value: Any = None, **parts: Any) -> Dict[str, str]:
    parsed = value if isinstance(value, dict) else {}
    return {
        "prompt": str(parts.get("prompt") or parsed.get("prompt") or ""),
        "solution": str(parts.get("solution") or parsed.get("solution") or ""),
        "tests": str(parts.get("tests") or parsed.get("tests") or ""),
    }


def _parse_indexed_string_map(value: Any) -> Dict[int, str]:
    if not value:
        return {}
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return {}
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            return {}
    if not isinstance(value, dict):
        return {}

    result: Dict[int, str] = {}
    for key, text in value.items():
        if text is None:
            continue
        try:
            idx = int(key)
        except (TypeError, ValueError):
            continue
        result[idx] = str(text)
    return result


def _as_pretty_indexed_json(value: Any) -> str:
    parsed = _parse_indexed_string_map(value)
    if not parsed:
        return "{}"
    lines = ["{"]
    items = sorted(parsed.items())
    for index, (key, text) in enumerate(items):
        suffix = "," if index < len(items) - 1 else ""
        lines.append(f"  {key}: {json.dumps(text, ensure_ascii=False)}{suffix}")
    lines.append("}")
    return "\n".join(lines)


def _as_pretty_json(value: Any) -> str:
    if value is None or value == "":
        return "{}"
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return json.dumps(parsed, indent=2, ensure_ascii=False, sort_keys=True)
    return json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True)


def _hallucinated_token_count(row: Dict[str, Any]) -> int:
    labels = row.get("uncertainty_labels") or []
    tokens = row.get("tokenized_sample") or []
    if len(labels) > len(tokens):
        labels = labels[-len(tokens) :]
    if len(tokens) != len(labels):
        return sum(1 for label in labels if int(label or 0) in (1, 2, 3))
    return sum(1 for label in labels if int(label or 0) in (1, 2, 3))


def _sample_hallucinated_token_percentage(row: Dict[str, Any]) -> Optional[int]:
    labels = row.get("uncertainty_labels") or []
    if not labels:
        return None

    included: List[int] = []
    for label in labels:
        try:
            value = int(label)
        except (TypeError, ValueError):
            value = 0
        if value == -100:
            continue
        included.append(value)
    if not included:
        return None

    hallucinated = sum(1 for value in included if value in (1, 2, 3))
    return int(round(hallucinated * 100.0 / len(included)))


def _hallucinated_spans_for_row(row: Dict[str, Any]) -> List[Any]:
    annotated = str(row.get("annotated_sample") or "")
    model_output = str(row.get("model_output") or "")
    if not annotated.strip():
        return []
    try:
        return list(_parse_defect_spans(annotated, model_output))
    except Exception:  # pylint: disable=broad-except
        return []


def _rwrt_rm_spans_for_row(row: Dict[str, Any]) -> List[Any]:
    return [
        span
        for span in _hallucinated_spans_for_row(row)
        if str(getattr(span, "kind", "") or "") != "INSRT"
    ]


def _token_char_spans(tokens: Sequence[Any]) -> List[tuple[int, int]]:
    spans: List[tuple[int, int]] = []
    pos = 0
    for token in tokens:
        start = pos
        pos += len(str(token))
        spans.append((start, pos))
    return spans


def _defect_span_length_in_tokens(span: Any, tokens: Sequence[Any]) -> int:
    token_spans = _token_char_spans(tokens)
    token_count = len(token_spans)
    if not token_count:
        return 0
    start = int(span.start)
    end = int(span.end)
    if start == end:
        kind = str(getattr(span, "kind", "") or "")
        if kind == "INSRT":
            return 1
        return 0
    length = 0
    for token_start, token_end in token_spans:
        if token_start < end and start < token_end:
            length += 1
    return length


def _coalesce_histogram_for_plot(
    histogram: Dict[str, int],
    *,
    max_bars: int = 18,
) -> Tuple[List[str], List[int]]:
    buckets = sorted((int(key), int(value)) for key, value in histogram.items())
    if not buckets:
        return [], []

    if len(buckets) <= max_bars:
        return [str(bucket) for bucket, _ in buckets], [count for _, count in buckets]

    min_value = buckets[0][0]
    max_value = buckets[-1][0]
    span = max(max_value - min_value + 1, 1)
    bin_width = max(1, (span + max_bars - 1) // max_bars)
    merged: Counter[int] = Counter()
    for bucket, count in buckets:
        offset = bucket - min_value
        bin_start = min_value + (offset // bin_width) * bin_width
        merged[bin_start] += count

    labels: List[str] = []
    counts: List[int] = []
    for bin_start in sorted(merged):
        bin_end = bin_start + bin_width - 1
        if bin_width == 1:
            labels.append(str(bin_start))
        elif bin_end <= bin_start:
            labels.append(str(bin_start))
        else:
            labels.append(f"{bin_start}–{bin_end}")
        counts.append(merged[bin_start])
    return labels, counts


def _statistics_histogram_png(
    histogram: Dict[str, int],
    *,
    xlabel: str,
    ylabel: str = "Samples",
) -> str:
    if not histogram:
        return ""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels, counts = _coalesce_histogram_for_plot(histogram)
    if not labels:
        return ""

    with plt.style.context("default"):
        figure, axis = plt.subplots(figsize=(8.0, 3.4), dpi=120)

        positions = list(range(len(labels)))
        axis.bar(positions, counts, width=0.82)
        axis.set_xlabel(xlabel)
        axis.set_ylabel(ylabel)
        axis.set_xticks(positions)
        rotate = len(labels) > 10
        axis.set_xticklabels(
            labels,
            rotation=45 if rotate else 0,
            ha="right" if rotate else "center",
            fontsize=8 if len(labels) > 12 else 9,
        )
        axis.set_yscale("log")
        min_count = min(counts)
        max_count = max(counts)
        axis.set_ylim(bottom=max(0.8, min_count * 0.8), top=max(max_count * 1.25, 1.0))
        axis.margins(x=0.02)

        if rotate:
            figure.subplots_adjust(bottom=0.28)
        figure.tight_layout()

        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", bbox_inches="tight")
        plt.close(figure)
    return base64.standard_b64encode(buffer.getvalue()).decode("ascii")


def _attach_statistics_charts(stats: Dict[str, Any]) -> Dict[str, Any]:
    spans = stats.get("spans") or {}
    tokens = stats.get("tokens") or {}
    return {
        **stats,
        "charts": {
            "spans_count_per_sample": _statistics_histogram_png(
                spans.get("count_per_sample_histogram") or {},
                xlabel="Spans",
            ),
            "spans_max_length_per_sample": _statistics_histogram_png(
                spans.get("max_length_per_sample_histogram") or {},
                xlabel="Maximum length",
            ),
            "spans_avg_length_per_sample": _statistics_histogram_png(
                spans.get("avg_length_per_sample_histogram") or {},
                xlabel="Average length",
            ),
            "spans_min_length_per_sample": _statistics_histogram_png(
                spans.get("min_length_per_sample_histogram") or {},
                xlabel="Minimum length",
            ),
            "tokens_count_per_sample": _statistics_histogram_png(
                tokens.get("count_per_sample_histogram") or {},
                xlabel="Hallucinated tokens",
            ),
            "tokens_percentage_per_sample": _statistics_histogram_png(
                tokens.get("percentage_per_sample_histogram") or {},
                xlabel="Coverage",
            ),
        },
    }


def _reply_uncertainty_labels(row: Dict[str, Any]) -> List[int]:
    labels = row.get("uncertainty_labels") or []
    tokens = row.get("tokenized_sample") or []
    if len(labels) > len(tokens) and tokens:
        labels = labels[-len(tokens) :]
    out: List[int] = []
    for label in labels:
        try:
            out.append(int(label))
        except (TypeError, ValueError):
            out.append(0)
    return out


def _rwrt_rm_label_run_lengths(row: Dict[str, Any]) -> List[int]:
    """Token-run lengths for RWRT/RM labels (1/3), used for dataset stats."""
    lengths: List[int] = []
    current = 0
    for label in _reply_uncertainty_labels(row):
        if label in (1, 3):
            current += 1
            continue
        if current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def compute_dataset_statistics(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    hallucinated_flags = [_row_hallucinated(row) for row in rows]
    total_samples = len(rows)
    hallucinated_samples = sum(hallucinated_flags)
    correct_samples = total_samples - hallucinated_samples

    spans_per_sample: Counter[int] = Counter()
    min_length_per_sample: Counter[int] = Counter()
    max_length_per_sample: Counter[int] = Counter()
    avg_length_per_sample: Counter[int] = Counter()
    tokens_per_sample: Counter[int] = Counter()
    token_percentage_per_sample: Counter[int] = Counter()
    span_length_values: List[int] = []
    total_spans = 0
    total_tokens = 0

    for row in rows:
        # Prefer label runs over re-parsing defect tags: same signal, much cheaper
        # on large augmented datasets.
        span_lengths = _rwrt_rm_label_run_lengths(row)
        span_count = len(span_lengths)
        spans_per_sample[span_count] += 1
        total_spans += span_count
        span_length_values.extend(span_lengths)
        if span_lengths:
            min_length_per_sample[min(span_lengths)] += 1
            max_length_per_sample[max(span_lengths)] += 1
            avg_bucket = int(round(sum(span_lengths) / len(span_lengths)))
            avg_length_per_sample[avg_bucket] += 1
        else:
            min_length_per_sample[0] += 1
            max_length_per_sample[0] += 1
            avg_length_per_sample[0] += 1
        token_count = _hallucinated_token_count(row)
        tokens_per_sample[token_count] += 1
        total_tokens += token_count
        token_pct = _sample_hallucinated_token_percentage(row)
        if token_pct is not None:
            token_percentage_per_sample[token_pct] += 1

    average_span_length = (
        sum(span_length_values) / len(span_length_values) if span_length_values else 0.0
    )
    minimum_span_length = min(span_length_values) if span_length_values else 0
    maximum_span_length = max(span_length_values) if span_length_values else 0

    def histogram(counter: Counter[int]) -> Dict[str, int]:
        return {str(key): counter[key] for key in sorted(counter)}

    return _attach_statistics_charts(
        {
            "samples": {
                "total": total_samples,
                "hallucinated": hallucinated_samples,
                "correct": correct_samples,
            },
            "spans": {
                "total": total_spans,
                "minimum_length": minimum_span_length,
                "average_length": average_span_length,
                "maximum_length": maximum_span_length,
                "count_per_sample_histogram": histogram(spans_per_sample),
                "min_length_per_sample_histogram": histogram(min_length_per_sample),
                "max_length_per_sample_histogram": histogram(max_length_per_sample),
                "avg_length_per_sample_histogram": histogram(avg_length_per_sample),
            },
            "tokens": {
                "total": total_tokens,
                "count_per_sample_histogram": histogram(tokens_per_sample),
                "percentage_per_sample_histogram": histogram(token_percentage_per_sample),
            },
        }
    )


def summarize(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    hallucinated_flags = [_row_hallucinated(row) for row in rows]
    by_task: Dict[str, List[bool]] = {}
    status_counts: Counter[str] = Counter()
    for row in rows:
        language = str(row.get("target_language") or row.get("language") or "")
        task_key = " / ".join(
            [
                str(row.get("dataset") or ""),
                str(row.get("task_id") or ""),
                str(row.get("model") or ""),
                language,
            ]
        )
        by_task.setdefault(task_key, []).append(_row_hallucinated(row))
        status = str(row.get("execution_status") or "").strip()
        if not status:
            status = _infer_execution_status(
                str(row.get("model_output_execution") or row.get("execution") or "")
            )
        status_counts[status] += 1

    avg_hallucinated_per_task = (
        sum(sum(flags) / len(flags) for flags in by_task.values()) / len(by_task)
        if by_task
        else 0.0
    )

    return {
        "n_rows": len(rows),
        "by_dataset": dict(
            Counter(str(row.get("dataset") or "") for row in rows if row.get("dataset"))
        ),
        "by_model": dict(
            Counter(str(row.get("model") or "") for row in rows if row.get("model"))
        ),
        "by_language": dict(
            Counter(
                str(row.get("target_language") or row.get("language") or "")
                for row in rows
                if row.get("target_language") or row.get("language")
            )
        ),
        "by_status": dict(status_counts),
        "hallucinated_pct": (
            (sum(hallucinated_flags) / len(hallucinated_flags)) * 100.0
            if hallucinated_flags
            else 0.0
        ),
        "avg_hallucinated_pct_per_k_samples": avg_hallucinated_per_task * 100.0,
        "k_samples_groups": len(by_task),
        "statistics": compute_dataset_statistics(rows),
    }


def _as_meta_dict(meta: Any) -> Dict[str, Any]:
    if isinstance(meta, dict):
        return meta
    if isinstance(meta, str):
        try:
            parsed = json.loads(meta)
        except json.JSONDecodeError:
            return {}
        if isinstance(parsed, dict):
            return parsed
    return {}


def _question_from_meta(meta: Any) -> str:
    parsed = _as_meta_dict(meta)
    return str(parsed.get("text") or "")


def _tests_from_meta(meta: Any) -> Dict[str, str]:
    parsed = _as_meta_dict(meta)
    tests = str(parsed.get("test") or "")
    setup = str(parsed.get("test_setup_code") or "")
    test_list = parsed.get("test_list")
    extras: Dict[str, str] = {}
    if tests.strip():
        extras["Tests"] = tests
    if setup.strip():
        extras["Test setup"] = setup
    if test_list not in (None, "", []):
        extras["Test list"] = (
            test_list
            if isinstance(test_list, str)
            else json.dumps(test_list, indent=2, ensure_ascii=False, default=str)
        )
    return extras


_TRANSLATION_PROMPT_LABELS = (
    ("system", "System"),
    ("prompt_instructions", "Prompt instructions"),
    ("solution_instructions", "Solution instructions"),
    ("test_instructions", "Test instructions"),
)


def _translation_prompts(meta: Any) -> Dict[str, str]:
    parsed = _as_meta_dict(meta)
    translation = parsed.get("translation")
    if not isinstance(translation, dict):
        return {}
    prompts: Dict[str, str] = {}
    seen = set()
    for key, label in _TRANSLATION_PROMPT_LABELS:
        seen.add(key)
        value = translation.get(key)
        if value is None or str(value).strip() == "":
            continue
        prompts[label] = str(value)
    for key, value in translation.items():
        if key in seen or value is None or str(value).strip() == "":
            continue
        prompts[str(key).replace("_", " ").strip() or key] = str(value)
    return prompts


_LANGUAGE_NAMES = {
    "go": "Go",
    "golang": "Go",
    "python": "Python",
    "py": "Python",
    "java": "Java",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "ts": "TypeScript",
    "c": "C",
    "cpp": "C++",
    "c++": "C++",
    "csharp": "C#",
    "c#": "C#",
    "rust": "Rust",
    "ruby": "Ruby",
    "php": "PHP",
    "kotlin": "Kotlin",
    "swift": "Swift",
    "scala": "Scala",
    "r": "R",
    "racket": "Racket",
}


def _display_language(name: str) -> str:
    key = name.strip().lower()
    if not key:
        return ""
    return _LANGUAGE_NAMES.get(key, name.strip().title())


def _language_from_meta(meta: Any) -> str:
    parsed = _as_meta_dict(meta)
    direct = parsed.get("language") or parsed.get("target_language")
    if isinstance(direct, str) and direct.strip():
        return _display_language(direct)

    translation = parsed.get("translation")
    if isinstance(translation, dict):
        blob = " ".join(
            str(translation.get(key) or "")
            for key in (
                "prompt_instructions",
                "solution_instructions",
                "test_instructions",
            )
        )
        match = re.search(r"\binto\s+([A-Za-z+#]+)\b", blob)
        if match:
            return _display_language(match.group(1))

    start_code = str(parsed.get("start_code") or "")
    lowered = start_code.lower()
    if re.search(r"\bpackage\s+\w+", start_code) or re.search(r"\bfunc\s+\w+\s*\(", start_code):
        return "Go"
    if re.search(r"^\s*def\s+\w+\s*\(", start_code, re.M) or "import " in lowered:
        return "Python"
    if "public class" in lowered or "public static" in lowered:
        return "Java"
    return ""


def _sampling_prompt_from_meta(meta: Any) -> Dict[str, str]:
    parsed = _as_meta_dict(meta)
    mop = parsed.get("model_output_prompt")
    system = ""
    user_parts: List[str] = []
    if isinstance(mop, dict):
        content = mop.get("content")
        if isinstance(content, list):
            for message in content:
                if not isinstance(message, dict):
                    continue
                role = str(message.get("role") or "").strip().lower()
                body = str(message.get("content") or "")
                if role == "system":
                    system = body if not system else f"{system}\n\n{body}"
                else:
                    user_parts.append(body)
        elif isinstance(content, str) and content.strip():
            user_parts.append(content)
    user = "\n\n".join(part for part in user_parts if str(part).strip())
    if not user:
        user = str(parsed.get("text") or "")
    return {"system": system, "user": user}


def _prompt_from_meta(meta: Any) -> str:
    parsed = _as_meta_dict(meta)
    mop = parsed.get("model_output_prompt")
    if isinstance(mop, dict):
        content = mop.get("content")
        if isinstance(content, list):
            parts: List[str] = []
            for message in content:
                if not isinstance(message, dict):
                    continue
                role = str(message.get("role") or "message")
                body = str(message.get("content") or "")
                parts.append(f"[{role}]\n{body}".rstrip())
            if parts:
                return "\n\n".join(parts)
        if isinstance(content, str) and content.strip():
            return content
    return str(parsed.get("text") or "")


def _infer_execution_status(execution: str) -> str:
    lowered = execution.lower()
    if not lowered.strip():
        return "unknown"
    if "timeout" in lowered:
        return "timeout"
    if any(
        token in lowered
        for token in (
            "assertionerror",
            "traceback",
            "syntax error",
            "error",
            "fail",
            "failed",
        )
    ):
        return "fail"
    if any(token in lowered for token in ("pass", "passed", "ok")):
        return "pass"
    return "unknown"


class VisualizerApp:
    def __init__(self, roots: Sequence[Path]):
        self.roots = [Path(root).expanduser().resolve() for root in roots]
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._id_to_path: Dict[str, Path] = {}

    def refresh_catalog(self) -> List[Dict[str, Any]]:
        entries = [
            catalog_entry(path, roots=self.roots)
            for path in discover_dataset_dirs(self.roots)
        ]
        used: Dict[str, int] = {}
        self._id_to_path = {}
        for entry in entries:
            base = entry["id"]
            count = used.get(base, 0)
            used[base] = count + 1
            if count:
                entry["id"] = f"{base}#{count + 1}"
            self._id_to_path[entry["id"]] = Path(entry["path"])
        return entries

    def _resolve_path(self, dataset_id: str) -> Path:
        path = self._id_to_path.get(dataset_id)
        if path is None:
            self.refresh_catalog()
            path = self._id_to_path.get(dataset_id)
        if path is None:
            raise FileNotFoundError(f"Unknown dataset id: {dataset_id}")
        return path

    def _cached_dataset(self, dataset_id: str) -> Dict[str, Any]:
        path = self._resolve_path(dataset_id)
        cache_key = str(path)
        mtime = path.stat().st_mtime
        cached = self._cache.get(cache_key)
        if cached and cached.get("mtime") == mtime:
            return cached

        records, splits = _load_dataset_records(path)
        index = _load_differential_index(path)
        list_rows = [_list_row(row, row_id=i) for i, row in enumerate(records)]
        search_texts = [
            _list_search_text(
                row,
                language=str(list_row.get("language") or ""),
                tags=list_row.get("augmentation_tags") or [],
            )
            for row, list_row in zip(records, list_rows)
        ]
        summary = summarize(records)
        if splits:
            summary["statistics_by_split"] = {
                split_name: compute_dataset_statistics(
                    [row for row in records if row.get("split") == split_name]
                )
                for split_name in splits
            }
        payload = {
            "id": dataset_id,
            "source": str(path),
            "summary": summary,
            "splits": splits,
            "rows": list_rows,
        }
        entry = {
            "mtime": mtime,
            "payload": payload,
            "records": records,
            "search_texts": search_texts,
            "differential_index": index,
            "detail_cache": {},
        }
        self._cache[cache_key] = entry
        return entry

    def dataset_payload(self, dataset_id: str) -> Dict[str, Any]:
        return self._cached_dataset(dataset_id)["payload"]

    def search_payload(self, dataset_id: str, query: str) -> Dict[str, Any]:
        cached = self._cached_dataset(dataset_id)
        needle = str(query or "").strip().lower()
        if not needle:
            return {"query": "", "row_ids": [row["row_id"] for row in cached["payload"]["rows"]]}
        row_ids = [
            row_id
            for row_id, text in enumerate(cached["search_texts"])
            if needle in text
        ]
        return {"query": needle, "row_ids": row_ids}

    def sample_payload(self, dataset_id: str, row_id: int) -> Dict[str, Any]:
        cached = self._cached_dataset(dataset_id)
        records: List[Dict[str, Any]] = cached["records"]
        if row_id < 0 or row_id >= len(records):
            raise IndexError(f"row_id out of range: {row_id}")
        detail_cache: Dict[int, Dict[str, Any]] = cached["detail_cache"]
        hit = detail_cache.get(row_id)
        if hit is not None:
            return hit
        row = _normalize_row(
            _with_differential(dict(records[row_id]), cached["differential_index"])
        )
        row["row_id"] = row_id
        detail_cache[row_id] = row
        return row


def _send(
    handler: BaseHTTPRequestHandler,
    status: int,
    body: bytes,
    content_type: str,
    *,
    cache_control: str = "no-store",
) -> None:
    handler.send_response(status)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", cache_control)
    handler.end_headers()
    handler.wfile.write(body)


def _static_mime_type(path: Path) -> str:
    return _STATIC_MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def _resolve_static_file(url_path: str) -> Optional[Path]:
    if not url_path.startswith("/static/"):
        return None
    relative = url_path[len("/static/") :]
    if not relative or ".." in relative.split("/"):
        return None
    candidate = (STATIC_DIR / relative).resolve()
    try:
        candidate.relative_to(STATIC_DIR.resolve())
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _send_json(handler: BaseHTTPRequestHandler, status: int, payload: Dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    _send(handler, status, body, "application/json; charset=utf-8")


def make_handler(app: VisualizerApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path in ("/", "/index.html"):
                html = HTML_PATH.read_text(encoding="utf-8").encode("utf-8")
                _send(self, 200, html, "text/html; charset=utf-8")
                return

            if path == "/api/datasets":
                datasets = app.refresh_catalog()
                _send_json(
                    self,
                    200,
                    {
                        "roots": [str(root) for root in app.roots],
                        "datasets": datasets,
                    },
                )
                return

            if path.startswith("/api/datasets/"):
                remainder = path[len("/api/datasets/") :].strip("/")
                if not remainder:
                    _send_json(self, 400, {"error": "Missing dataset id"})
                    return
                row_match = re.fullmatch(r"(.+)/rows/(\d+)", remainder)
                search_match = re.fullmatch(r"(.+)/search", remainder)
                try:
                    if row_match is not None:
                        dataset_id = row_match.group(1)
                        row_id = int(row_match.group(2))
                        payload = app.sample_payload(dataset_id, row_id)
                    elif search_match is not None:
                        query = parse_qs(parsed.query).get("q", [""])[0]
                        payload = app.search_payload(search_match.group(1), query)
                    else:
                        payload = app.dataset_payload(remainder)
                except FileNotFoundError as exc:
                    _send_json(self, 404, {"error": str(exc)})
                    return
                except IndexError as exc:
                    _send_json(self, 404, {"error": str(exc)})
                    return
                except Exception as exc:  # pylint: disable=broad-except
                    _send_json(self, 500, {"error": str(exc)})
                    return
                _send_json(self, 200, payload)
                return

            static_path = _resolve_static_file(path)
            if static_path is not None:
                body = static_path.read_bytes()
                _send(
                    self,
                    200,
                    body,
                    _static_mime_type(static_path),
                    cache_control="public, max-age=86400",
                )
                return

            _send_json(self, 404, {"error": f"Not found: {path}"})

    return Handler


def serve_app(
    *,
    roots: Sequence[Path],
    host: str,
    port: int,
    preselect: Optional[str] = None,
) -> None:
    if not HTML_PATH.is_file():
        raise SystemExit(f"Visualizer HTML missing: {HTML_PATH}")

    # Catalog scan happens in the browser via /api/datasets after the page opens.
    # Dataset selection is manual in the UI; CLI preselect is ignored.
    _ = preselect
    app = VisualizerApp(roots)
    server = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"http://{host}:{port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


def _preselect_id(dataset: Optional[str], roots: Sequence[Path]) -> Optional[str]:
    if not dataset:
        return None
    raw = Path(dataset)
    if raw.exists():
        resolved = raw.resolve()
        for root in roots:
            try:
                return resolved.relative_to(Path(root).resolve()).as_posix()
            except ValueError:
                continue
        return resolved.name
    return dataset.replace("\\", "/")


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    root = repo_root()
    roots = [Path(item) for item in (args.roots or [root / "artifacts"])]
    resolved_roots: List[Path] = []
    for item in roots:
        resolved_roots.append(item if item.is_absolute() else (root / item).resolve())

    serve_app(
        roots=resolved_roots,
        host=args.host,
        port=args.port,
        preselect=_preselect_id(args.dataset, resolved_roots),
    )


if __name__ == "__main__":
    main()
