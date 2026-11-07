"""Augmentation stages: fixed -> obfuscation -> commentary -> junk.

Every stage copies all rows produced so far and appends its tag to
``augmentation_tags``. Text edits are applied to the clean code while the
defect-tag spans are remapped through the edits, then the standard annotation
post-processing re-tokenizes and re-labels the row, so inserted text is
always labelled "no defect".
"""

from __future__ import annotations

import copy
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ..postprocess import _infer_execution_status, postprocess_row
from .commentary import add_commentary
from .config import AugmentationConfig
from .junk import add_junk
from .lexer import SUPPORTED_LANGUAGES, normalize_language
from .obfuscation import plan_renames, rename_code, rename_edits, rename_words
from .spans import AnnotatedCode, AugmentationError

LOGGER = logging.getLogger(__name__)

TAG_FIXED = "fixed"
TAG_OBFUSCATED = "obfuscated"
TAG_COMMENTED = "commented"
TAG_JUNK = "junk"

AUGMENTATION_FIELDS = [
    pa.field("augmentation_tags", pa.list_(pa.string())),
    pa.field("augmentation_parent_idx", pa.int64()),
    pa.field("augmentation_info", pa.string()),
]

StageFn = Callable[[Dict[str, Any], random.Random], Optional[Tuple[AnnotatedCode, Dict[str, Any], Dict[str, Any]]]]


def run_augmentation(config: AugmentationConfig, *, repo_root: Path) -> Path:
    input_path = _resolve(repo_root, config.input_dataset)
    output_path = _resolve(repo_root, str(config.resolved_output(input_path)))
    files = sorted(p for p in input_path.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files in {input_path}")
    if output_path.resolve() == input_path.resolve():
        raise ValueError("output_dataset must differ from input_dataset")
    output_path.mkdir(parents=True, exist_ok=True)
    for file_path in files:
        table = pq.read_table(file_path)
        rows = table.to_pylist()
        if config.limit:
            rows = rows[: config.limit]
        augmented = augment_rows(rows, config)
        schema = _output_schema(table.schema)
        out_file = output_path / file_path.name
        pq.write_table(pa.Table.from_pylist(augmented, schema=schema), out_file)
        LOGGER.info("wrote %d rows (from %d) to %s", len(augmented), len(rows), out_file)
    return output_path


def augment_rows(rows: List[Dict[str, Any]], config: AugmentationConfig) -> List[Dict[str, Any]]:
    out = [_with_augmentation_defaults(row) for row in rows]
    next_idx = max((int(r.get("idx") or 0) for r in out), default=-1) + 1

    stages: List[Tuple[str, str, StageFn]] = []
    if config.stages.fixed:
        stages.append(("fixed", TAG_FIXED, _stage_fixed))
    if config.stages.obfuscation:
        stages.append(("obfuscation", TAG_OBFUSCATED, _stage_obfuscation))
    if config.stages.commentary:
        stages.append(("commentary", TAG_COMMENTED, _stage_commentary))
    if config.stages.junk:
        stages.append(("junk", TAG_JUNK, _stage_junk))

    for stage_name, tag, stage_fn in stages:
        produced: List[Dict[str, Any]] = []
        skipped: Counter[str] = Counter()
        seen_fixed: Dict[Tuple[str, str], set] = {}
        if stage_name == "fixed":
            for row in out:
                if _passes(row):
                    seen_fixed.setdefault(_task_key(row), set()).add(_code_key(row["model_output"]))
        for row in tqdm(out, desc=f"augment:{stage_name}", leave=False):
            if not _eligible(row, config):
                skipped["ineligible"] += 1
                continue
            rng = random.Random(f"{config.seed}:{stage_name}:{row['idx']}")
            try:
                result = stage_fn(row, rng)
            except AugmentationError as exc:
                skipped[f"error: {str(exc)[:60]}"] += 1
                continue
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.debug("stage %s failed for idx=%s", stage_name, row.get("idx"), exc_info=True)
                skipped[f"exception: {type(exc).__name__}"] += 1
                continue
            if result is None:
                skipped["not applicable"] += 1
                continue
            ac, updates, info = result
            if ac.code == _normalize(row["model_output"]):
                skipped["unchanged"] += 1
                continue
            if stage_name == "fixed":
                key = _code_key(ac.code)
                bucket = seen_fixed.setdefault(_task_key(row), set())
                if key in bucket:
                    skipped["duplicate"] += 1
                    continue
                bucket.add(key)
            try:
                ac.validate()
                derived = _derive(
                    row, ac, tag=tag, stage=stage_name, idx=next_idx, updates=updates, info=info
                )
            except AugmentationError as exc:
                skipped[f"error: {str(exc)[:60]}"] += 1
                continue
            produced.append(derived)
            next_idx += 1
        LOGGER.info(
            "stage %s: +%d rows (total %d); skipped %s",
            stage_name,
            len(produced),
            len(out) + len(produced),
            dict(skipped),
        )
        out = insert_after_parents(out, produced)
    return out


def insert_after_parents(
    rows: List[Dict[str, Any]],
    children: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Place each child immediately after its parent (``augmentation_parent_idx``).

    Sibling order among children of the same parent is preserved. Parents are
    walked in their current list order, so later stages nest under earlier ones.
    """
    if not children:
        return list(rows)
    by_parent: Dict[int, List[Dict[str, Any]]] = {}
    for child in children:
        parent_idx = int(child.get("augmentation_parent_idx", -1))
        by_parent.setdefault(parent_idx, []).append(child)

    merged: List[Dict[str, Any]] = []
    for row in rows:
        merged.append(row)
        merged.extend(by_parent.pop(int(row.get("idx", -1)), []))
    for leftover in by_parent.values():
        merged.extend(leftover)
    return merged


def reorder_by_parent(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Depth-first order: each sample, then its augmented children recursively."""
    by_idx = {int(row.get("idx", -1)): row for row in rows}
    children: Dict[int, List[Dict[str, Any]]] = {}
    roots: List[Dict[str, Any]] = []
    for row in rows:
        parent_idx = int(
            row.get("augmentation_parent_idx")
            if row.get("augmentation_parent_idx") is not None
            else -1
        )
        if parent_idx < 0 or parent_idx not in by_idx:
            roots.append(row)
            continue
        children.setdefault(parent_idx, []).append(row)

    ordered: List[Dict[str, Any]] = []

    def visit(row: Dict[str, Any]) -> None:
        ordered.append(row)
        for child in children.get(int(row.get("idx", -1)), []):
            visit(child)

    for root in roots:
        visit(root)
    return ordered


# --------------------------------------------------------------------- stages


def _stage_fixed(row: Dict[str, Any], rng: random.Random):
    if _passes(row):
        return None
    fixed = _normalize(row.get("fixed_sample") or "")
    if not fixed.strip() or fixed == _normalize(row.get("model_output") or ""):
        return None
    if _infer_execution_status(str(row.get("fixed_sample_execution") or "")) != "pass":
        return None
    analysis = row.get("correctness_analysis")
    if isinstance(analysis, dict):
        analysis = dict(analysis)
        analysis.update(
            {"label": "positive", "failure_stage": "none", "failure_kind": "none", "reason_codes": []}
        )
    updates = {
        "fixed_sample": fixed,
        "model_output_execution": str(row.get("fixed_sample_execution") or ""),
        "model_output_execution_status": "pass",
        "final_correctness_status": "pass",
        "differential_execution_status": "not_available",
        "hallucinated": False,
        "correctness_analysis": analysis,
        "defect_explanations": "{}",
        "defect_fixes": "{}",
        "annotator_analysis": "",
        "fix_review_feedback": "",
        "span_review_feedback": "",
        "annotation_review_feedback": "",
        "annotation_approved": True,
        "flawed": False,
        "flawed_reason": "",
    }
    return AnnotatedCode(code=fixed, spans=[]), updates, {"source_idx": row["idx"]}


def _stage_obfuscation(row: Dict[str, Any], rng: random.Random):
    ac = _annotated(row)
    language = _language(row)
    fixed = _normalize(row.get("fixed_sample") or "")
    plan = plan_renames(
        ac.code,
        language,
        protected=_protected_names(row),
        rng=rng,
        extra_texts=[fixed],
    )
    edits = rename_edits(ac.code, plan)
    straddling = {
        ac.code[e.start : e.end]
        for e in edits
        for s in ac.spans
        if e.start < s.start < e.end or e.start < s.end < e.end
    }
    if straddling:
        for name in straddling:
            plan.mapping.pop(name, None)
        edits = rename_edits(ac.code, plan)
    if not edits:
        return None
    new_ac = ac.apply(edits)
    updates: Dict[str, Any] = {
        "fixed_sample": rename_code(fixed, plan) if ac.spans and fixed else new_ac.code,
        "defect_explanations": _rename_json_values(row.get("defect_explanations"), plan.mapping),
        "defect_fixes": _rename_json_values(row.get("defect_fixes"), plan.mapping),
    }
    return new_ac, updates, {"rename_map": plan.mapping}


def _stage_commentary(row: Dict[str, Any], rng: random.Random):
    ac = _annotated(row)
    info = _info(row)
    rename = (info.get("obfuscation") or {}).get("rename_map") or {}
    edits, details = add_commentary(
        ac,
        language=_language(row),
        raw_model_output=str(row.get("raw_model_output") or ""),
        fn_name=_fn_name(row),
        rename=rename,
        rng=rng,
    )
    if not edits:
        return None
    new_ac = ac.apply(edits)
    return new_ac, _clean_fixed_updates(row, new_ac), details


def _stage_junk(row: Dict[str, Any], rng: random.Random):
    ac = _annotated(row)
    result = add_junk(ac, language=_language(row), rng=rng)
    if result is None:
        return None
    edits, details = result
    new_ac = ac.apply(edits)
    return new_ac, _clean_fixed_updates(row, new_ac), details


# -------------------------------------------------------------------- helpers


def _derive(
    row: Dict[str, Any],
    ac: AnnotatedCode,
    *,
    tag: str,
    stage: str,
    idx: int,
    updates: Dict[str, Any],
    info: Dict[str, Any],
) -> Dict[str, Any]:
    new = copy.deepcopy(row)
    new.update(updates)
    merged_info = _info(row)
    merged_info[stage] = info
    new.update(
        {
            "idx": idx,
            "model_output": ac.code,
            "annotated_sample": ac.render(),
            "augmentation_tags": list(row["augmentation_tags"]) + [tag],
            "augmentation_parent_idx": int(row["idx"]),
            "augmentation_info": json.dumps(merged_info, ensure_ascii=False),
            "annotation_source_id": f"{row.get('annotation_source_id') or ''}#{tag}",
        }
    )
    if not ac.spans:
        new["fixed_sample"] = ac.code
    processed = postprocess_row(new)
    return {key: processed.get(key) for key in new}


def _clean_fixed_updates(row: Dict[str, Any], new_ac: AnnotatedCode) -> Dict[str, Any]:
    return {} if new_ac.spans else {"fixed_sample": new_ac.code}


def _with_augmentation_defaults(row: Dict[str, Any]) -> Dict[str, Any]:
    item = dict(row)
    item.setdefault("augmentation_tags", [])
    item["augmentation_tags"] = list(item.get("augmentation_tags") or [])
    if item.get("augmentation_parent_idx") is None:
        item["augmentation_parent_idx"] = -1
    item.setdefault("augmentation_info", "{}")
    item["augmentation_info"] = item.get("augmentation_info") or "{}"
    return item


def _eligible(row: Dict[str, Any], config: AugmentationConfig) -> bool:
    if _language(row) not in SUPPORTED_LANGUAGES:
        return False
    if not str(row.get("model_output") or "").strip():
        return False
    if config.augment_flawed:
        return True
    return not bool(row.get("flawed")) and bool(row.get("annotation_approved", True))


def _passes(row: Dict[str, Any]) -> bool:
    status = str(row.get("final_correctness_status") or "").strip().lower()
    if status:
        return status == "pass"
    return not bool(row.get("hallucinated"))


def _annotated(row: Dict[str, Any]) -> AnnotatedCode:
    return AnnotatedCode.from_row(
        annotated_sample=str(row.get("annotated_sample") or row.get("model_output") or ""),
        model_output=str(row.get("model_output") or ""),
    )


def _language(row: Dict[str, Any]) -> str:
    return normalize_language(str(row.get("target_language") or ""))


def _fn_name(row: Dict[str, Any]) -> str:
    meta = row.get("meta") or {}
    return str(meta.get("fn_name") or "") if isinstance(meta, dict) else ""


_CALLED_NAME_RE = re.compile(r"([A-Za-z_][\w\-?!*<>=/]*)\s*\(")
_RACKET_CALLED_NAME_RE = re.compile(r"\(\s*([^\s()\[\]{}\"',`;#|]+)")


def _protected_names(row: Dict[str, Any]) -> set:
    """Names the tests (or the task signature) reach from outside the sample."""
    names = {_fn_name(row)}
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    translated = row.get("translated") if isinstance(row.get("translated"), dict) else {}
    texts = [
        str(meta.get("fn_def") or ""),
        str(meta.get("start_code") or ""),
        str(translated.get("tests") or meta.get("test") or ""),
    ]
    pattern = _RACKET_CALLED_NAME_RE if _language(row) == "racket" else _CALLED_NAME_RE
    for text in texts:
        names.update(pattern.findall(text))
    names.discard("")
    return names


def _info(row: Dict[str, Any]) -> Dict[str, Any]:
    try:
        value = json.loads(row.get("augmentation_info") or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _rename_json_values(raw: Any, mapping: Dict[str, str]) -> Any:
    if not mapping or not raw:
        return raw
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return raw
    if not isinstance(parsed, dict):
        return raw
    renamed = {k: rename_words(v, mapping) if isinstance(v, str) else v for k, v in parsed.items()}
    return json.dumps(renamed, ensure_ascii=False)


def _normalize(text: str) -> str:
    return str(text or "").replace("\r\n", "\n").replace("\r", "\n")


def _code_key(code: str) -> str:
    return re.sub(r"\s+", "", _normalize(code))


def _task_key(row: Dict[str, Any]) -> Tuple[str, str]:
    return str(row.get("dataset") or ""), str(row.get("task_id") or "")


def _output_schema(schema: pa.Schema) -> pa.Schema:
    for field in AUGMENTATION_FIELDS:
        if schema.get_field_index(field.name) < 0:
            schema = schema.append(field)
    return schema


def _resolve(repo_root: Path, path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else (repo_root / candidate)
