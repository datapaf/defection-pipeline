"""Deterministic post-processing shared by annotation and augmentation.

Kept free of LLM / crewai imports so offline tools can reuse it.
"""

from __future__ import annotations

import logging
from typing import Any, Dict

from .defect_tags import serialize_defect_explanations, serialize_defect_fixes
from .defects_mapping import DefectMappingError, map_defects_to_tokens, tokenize_model_labels
from .full_sequence import build_full_sequence_fields
from .tokenizer_registry import get_tokenizer

LOGGER = logging.getLogger(__name__)


def _infer_execution_status(execution: str) -> str:
    lowered = str(execution or "").lower()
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


def postprocess_row(row: Dict[str, Any]) -> Dict[str, Any]:
    """Apply deterministic post-processing to a single annotated row.

    Shared by :meth:`AnnotationPipeline._postprocess_row` and offline dataset
    regeneration so the on-disk artifacts stay in sync with the pipeline.
    """
    result = dict(row)
    model_output = str(row.get("model_output") or "")
    annotated_sample = str(row.get("annotated_sample") or model_output)
    model_name = str(row.get("model") or "")

    tokenizer = get_tokenizer(model_name)
    try:
        tokenized_sample, uncertainty_labels = map_defects_to_tokens(
            annotated_sample=annotated_sample,
            model_output=model_output,
            tokenizer=tokenizer,
        )
    except DefectMappingError as exc:
        LOGGER.warning(
            "Defect mapping failed for idx=%s: %s; using all-zero labels",
            row.get("idx"),
            exc,
        )
        tokenized_sample, uncertainty_labels = tokenize_model_labels(
            model_output,
            tokenizer,
        )

    question, reply, full_input, input_ids, prompt_tokens, prompt_len = (
        build_full_sequence_fields(row, tokenizer)
    )

    if len(uncertainty_labels) < len(input_ids):
        prompt_len = len(input_ids) - len(uncertainty_labels)
        uncertainty_labels = [-100] * prompt_len + uncertainty_labels

    result.update(
        {
            "annotated_sample": annotated_sample,
            "fixed_sample": str(row.get("fixed_sample") or model_output),
            "fixed_sample_execution": str(row.get("fixed_sample_execution") or ""),
            "annotator_analysis": "",
            "defect_explanations": serialize_defect_explanations(
                row.get("defect_explanations")
            ),
            "defect_fixes": serialize_defect_fixes(row.get("defect_fixes")),
            "fix_review_feedback": str(row.get("fix_review_feedback") or ""),
            "model_output_clean_review_feedback": str(
                row.get("model_output_clean_review_feedback") or ""
            ),
            "fixed_sample_clean_review_feedback": str(
                row.get("fixed_sample_clean_review_feedback") or ""
            ),
            "span_review_feedback": str(row.get("span_review_feedback") or ""),
            "annotation_review_feedback": str(
                row.get("annotation_review_feedback") or ""
            ),
            "annotation_approved": bool(row.get("annotation_approved")),
            "flawed": bool(row.get("flawed")),
            "flawed_reason": str(row.get("flawed_reason") or ""),
            "tokenized_sample": tokenized_sample,
            "uncertainty_labels": uncertainty_labels,
            "prompt_tokens": prompt_tokens,
            "prompt_len": int(prompt_len),
            "question": question,
            "reply": reply,
            "full_input": full_input,
            "input_ids": input_ids,
        }
    )
    return result
