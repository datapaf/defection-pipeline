from __future__ import annotations

from typing import Any, List, Tuple

from .defect_tags import DefectSpan, DefectTagParseError, parse_defect_spans
from .tokenizer_registry import tokenize_with_offsets


class DefectMappingError(ValueError):
    pass


def tokenize_model_labels(
    model_output: str,
    tokenizer: Any,
) -> tuple[list[str], list[int]]:
    """Tokenize ``model_output`` and return all-zero uncertainty labels."""
    model_output = model_output.replace("\r\n", "\n").replace("\r", "\n")
    tokenized_sample, _token_spans = tokenize_with_offsets(model_output, tokenizer)
    return tokenized_sample, [0] * len(tokenized_sample)


def map_defects_to_tokens(
    *,
    annotated_sample: str,
    model_output: str,
    tokenizer: Any,
) -> tuple[list[str], list[int]]:
    model_output = model_output.replace("\r\n", "\n").replace("\r", "\n")
    annotated_sample = annotated_sample.replace("\r\n", "\n").replace("\r", "\n")

    try:
        spans = parse_defect_spans(annotated_sample, model_output)
    except DefectTagParseError as exc:
        raise DefectMappingError(str(exc)) from exc

    tokenized_sample, token_spans = tokenize_with_offsets(model_output, tokenizer)
    if not tokenized_sample:
        return tokenized_sample, []

    if not spans:
        return tokenized_sample, [0] * len(tokenized_sample)

    _ensure_character_coverage(model_output, token_spans, spans)
    labels = _labels_from_spans(model_output, spans, token_spans)
    return tokenized_sample, labels


def _labels_from_spans(
    model_output: str,
    spans: List[DefectSpan],
    token_spans: List[Tuple[int, int]],
) -> List[int]:
    """Assign per-token labels with RWRT priority over RM over INSRT on overlaps."""
    rwrt_ranges = [(span.start, span.end) for span in spans if span.kind == "RWRT"]
    rm_ranges = [(span.start, span.end) for span in spans if span.kind == "RM"]
    insrt_anchors = {
        span.start
        for span in spans
        if span.kind == "INSRT" and span.end > span.start
    }
    eof_insrt = any(
        span.kind == "INSRT" and span.start == span.end for span in spans
    )

    labels: List[int] = []
    for start, end in token_spans:
        if end <= start:
            labels.append(0)
            continue

        label = 0
        for pos in range(start, min(end, len(model_output))):
            if _position_in_ranges(pos, rwrt_ranges):
                label = 1
                break
        if label == 0:
            for pos in range(start, min(end, len(model_output))):
                if _position_in_ranges(pos, rm_ranges):
                    label = 3
                    break
        if label == 0:
            for pos in range(start, min(end, len(model_output))):
                if pos in insrt_anchors:
                    label = 2
                    break
        labels.append(label)

    if eof_insrt and labels and labels[-1] == 0:
        labels[-1] = 2

    return labels


def _position_in_ranges(pos: int, ranges: List[Tuple[int, int]]) -> bool:
    return any(start <= pos < end for start, end in ranges)


def _ensure_character_coverage(
    model_output: str,
    token_spans: List[Tuple[int, int]],
    spans: List[DefectSpan],
) -> None:
    covered = [False] * len(model_output)
    for start, end in token_spans:
        for pos in range(start, min(end, len(model_output))):
            covered[pos] = True

    for span in spans:
        if span.start == span.end:
            continue
        for pos in range(span.start, span.end):
            if pos < len(covered) and not covered[pos]:
                raise DefectMappingError(
                    f"Character {pos} in model_output is not covered by any token"
                )
