from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, List, Sequence, Tuple

from .defect_tags import TagKind, apply_defect_spans, DefectSpan, strip_defect_tags
from .tokenizer_registry import tokenize_with_offsets

WS_SENTINEL = "\0WS"


@dataclass(frozen=True)
class _NormToken:
    value: str
    orig_lo: int
    orig_hi: int
    is_ws: bool


@dataclass(frozen=True)
class PreliminarySpanInfo:
    tag_index: int
    kind: TagKind
    start: int
    end: int
    model_text: str
    fix_text: str


def compute_preliminary_spans(
    *,
    model_output: str,
    fixed_sample: str,
    tokenizer: Any,
    disable_normalization: bool = False,
) -> str:
    """Build preliminary annotated sample via token-level Myers diff (§8.3.1 / §9.4)."""
    annotated, _ = analyze_preliminary_spans(
        model_output=model_output,
        fixed_sample=fixed_sample,
        tokenizer=tokenizer,
        disable_normalization=disable_normalization,
    )
    return annotated


def analyze_preliminary_spans(
    *,
    model_output: str,
    fixed_sample: str,
    tokenizer: Any,
    disable_normalization: bool = False,
) -> Tuple[str, List[PreliminarySpanInfo]]:
    model_output = model_output.replace("\r\n", "\n").replace("\r", "\n")
    fixed_sample = fixed_sample.replace("\r\n", "\n").replace("\r", "\n")
    if model_output == fixed_sample:
        return model_output, []

    _, fail_offsets = tokenize_with_offsets(model_output, tokenizer)
    _, fix_offsets = tokenize_with_offsets(fixed_sample, tokenizer)

    sequence_builder = _raw_sequence if disable_normalization else _normalize_sequence
    fail_norm = sequence_builder(model_output, fail_offsets)
    fix_norm = sequence_builder(fixed_sample, fix_offsets)

    matcher = SequenceMatcher(
        a=[item.value for item in fail_norm],
        b=[item.value for item in fix_norm],
        autojunk=False,
    )

    raw_spans: List[Tuple[str, int, int, str]] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue

        fail_lo, fail_hi = _expand_orig_range(fail_norm, i1, i2)
        fix_lo, fix_hi = _expand_orig_range(fix_norm, j1, j2)
        content_a = _has_non_ws_content(fail_norm, fail_lo, fail_hi)
        content_b = _has_non_ws_content(fix_norm, fix_lo, fix_hi)
        if not content_a and not content_b:
            continue

        fix_start, fix_end = _char_span_for_tokens(
            fixed_sample, fix_offsets, fix_lo, fix_hi
        )
        fix_text = fixed_sample[fix_start:fix_end]

        if tag in {"replace", "delete"} and fail_hi > fail_lo:
            char_start, char_end = _char_span_for_tokens(
                model_output, fail_offsets, fail_lo, fail_hi
            )
            if char_end > char_start:
                if tag == "delete" or not fix_text:
                    raw_spans.append(("RM", char_start, char_end, ""))
                else:
                    raw_spans.append(("RWRT", char_start, char_end, fix_text))
            continue

        if tag == "insert":
            anchor = _insert_anchor_char(
                model_output,
                fail_offsets,
                fail_lo,
                fail_hi,
            )
            if anchor is None:
                raw_spans.append(
                    ("INSRT", len(model_output), len(model_output), fix_text)
                )
            else:
                raw_spans.append(("INSRT", anchor, anchor + 1, fix_text))

    span_infos = _merge_raw_spans(model_output, raw_spans)
    spans = [
        DefectSpan(
            global_index=item.tag_index,
            kind=item.kind,
            start=item.start,
            end=item.end,
        )
        for item in span_infos
    ]
    annotated = apply_defect_spans(model_output, spans)
    if strip_defect_tags(annotated) != model_output:
        raise ValueError(
            "Preliminary span generation violated the tag-stripping invariant"
        )
    return annotated, span_infos


def _raw_sequence(
    source: str,
    offsets: Sequence[Tuple[int, int]],
) -> List[_NormToken]:
    norm: List[_NormToken] = []
    for index, (ts, te) in enumerate(offsets):
        if not _valid_offset(source, ts, te):
            continue
        norm.append(
            _NormToken(
                source[ts:te],
                index,
                index + 1,
                _is_ws_token(source, ts, te),
            )
        )
    return norm


def _normalize_sequence(
    source: str,
    offsets: Sequence[Tuple[int, int]],
) -> List[_NormToken]:
    norm: List[_NormToken] = []
    index = 0
    n = len(offsets)
    while index < n:
        ts, te = offsets[index]
        if not _valid_offset(source, ts, te):
            index += 1
            continue
        if _is_ws_token(source, ts, te):
            start = index
            index += 1
            while index < n:
                nts, nte = offsets[index]
                if not _valid_offset(source, nts, nte) or not _is_ws_token(source, nts, nte):
                    break
                index += 1
            norm.append(_NormToken(WS_SENTINEL, start, index, True))
        else:
            norm.append(
                _NormToken(source[ts:te], index, index + 1, False)
            )
            index += 1
    return norm


def _valid_offset(source: str, start: int, end: int) -> bool:
    if start == 0 and end == 0:
        return False
    return end > start


def _is_ws_token(source: str, start: int, end: int) -> bool:
    return end > start and source[start:end].isspace()


def _expand_orig_range(
    norm: Sequence[_NormToken],
    lo: int,
    hi: int,
) -> Tuple[int, int]:
    if lo >= hi:
        return lo, lo
    return norm[lo].orig_lo, norm[hi - 1].orig_hi


def _has_non_ws_content(
    norm: Sequence[_NormToken],
    lo: int,
    hi: int,
) -> bool:
    for item in norm[lo:hi]:
        if not item.is_ws:
            return True
    return False


def _char_span_for_tokens(
    source: str,
    offsets: Sequence[Tuple[int, int]],
    lo: int,
    hi: int,
) -> Tuple[int, int]:
    if lo >= hi:
        return lo, lo
    start = offsets[lo][0]
    end = offsets[hi - 1][1]
    return start, end


def _insert_anchor_char(
    source: str,
    offsets: Sequence[Tuple[int, int]],
    fail_lo: int,
    fail_hi: int,
) -> int | None:
    if fail_lo < len(offsets):
        ts, te = offsets[fail_lo]
        if te > ts:
            return ts
    if fail_lo > 0:
        _, prev_end = offsets[fail_lo - 1]
        if prev_end < len(source):
            return prev_end
    if source:
        return len(source) - 1
    return None


def _merge_raw_spans(
    model_output: str,
    raw: List[Tuple[str, int, int, str]],
) -> List[PreliminarySpanInfo]:
    if not raw:
        return []

    rwrt_parts: List[Tuple[int, int, str]] = []
    rm_parts: List[Tuple[int, int, str]] = []
    insrt_parts: List[Tuple[int, int, str]] = []
    for kind, start, end, fix_text in raw:
        if kind == "INSRT":
            if end == start:
                insrt_parts.append((start, end, fix_text))
            else:
                insrt_parts.append((start, min(start + 1, end), fix_text))
            continue
        if kind == "RM" and end > start:
            rm_parts.append((start, end, fix_text))
            continue
        if end > start:
            rwrt_parts.append((start, end, fix_text))

    rwrt_parts.sort(key=lambda item: (item[0], item[1]))
    merged_rwrt: List[Tuple[int, int, str]] = []
    for start, end, fix_text in rwrt_parts:
        if merged_rwrt and start <= merged_rwrt[-1][1]:
            prev_start, prev_end, prev_fix = merged_rwrt[-1]
            merged_rwrt[-1] = (prev_start, max(prev_end, end), prev_fix + fix_text)
        else:
            merged_rwrt.append((start, end, fix_text))

    merged_rm: List[Tuple[int, int, str]] = []
    for start, end, fix_text in rm_parts:
        if merged_rm and start <= merged_rm[-1][1]:
            prev_start, prev_end, _prev_fix = merged_rm[-1]
            merged_rm[-1] = (prev_start, max(prev_end, end), "")
        else:
            merged_rm.append((start, end, ""))

    filtered_insrt: List[Tuple[int, int, str]] = []
    for start, end, fix_text in insrt_parts:
        if end == start:
            if start == len(model_output):
                filtered_insrt.append((start, end, fix_text))
            continue
        anchor = start
        if any(rwrt_start <= anchor < rwrt_end for rwrt_start, rwrt_end, _ in merged_rwrt):
            continue
        if any(rm_start <= anchor < rm_end for rm_start, rm_end, _ in merged_rm):
            continue
        filtered_insrt.append((start, end, fix_text))

    combined: List[Tuple[str, int, int, str]] = [
        ("INSRT", start, end, fix_text) for start, end, fix_text in filtered_insrt
    ] + [
        ("RWRT", start, end, fix_text) for start, end, fix_text in merged_rwrt
    ] + [
        ("RM", start, end, fix_text) for start, end, fix_text in merged_rm
    ]
    combined.sort(key=lambda item: (item[2], 0 if item[0] == "INSRT" else 1, item[3]))

    span_infos: List[PreliminarySpanInfo] = []
    for tag_index, (kind, start, end, fix_text) in enumerate(combined):
        if kind in {"RWRT", "RM"}:
            model_text = model_output[start:end]
        elif end > start:
            model_text = model_output[start:end]
        else:
            model_text = ""
        span_infos.append(
            PreliminarySpanInfo(
                tag_index=tag_index,
                kind=kind,  # type: ignore[arg-type]
                start=start,
                end=end,
                model_text=model_text,
                fix_text=fix_text,
            )
        )
    return span_infos
