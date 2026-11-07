from __future__ import annotations

import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterator, List, Literal, Optional, Tuple

_EXPLANATION_KEY_RE = re.compile(
    r"^(?:(?:RWRT|INSRT)_(\d+)|(\d+)_(?:rwrt|insrt|ins))$",
    re.IGNORECASE,
)


TagKind = Literal["RWRT", "INSRT"]


@dataclass(frozen=True)
class DefectSpan:
    global_index: int
    kind: TagKind
    start: int
    end: int


class DefectTagParseError(ValueError):
    pass


class FixedSampleValidationError(ValueError):
    pass


def strip_defect_tags(annotated_sample: str) -> str:
    """Remove all defect tags, yielding the underlying model_output text."""
    if not annotated_sample:
        return ""
    out: List[str] = []
    i = 0
    n = len(annotated_sample)
    while i < n:
        if annotated_sample[i] == "<" and not _in_string_at(annotated_sample, i):
            tag = _try_parse_opening_tag(annotated_sample, i)
            if tag is not None:
                kind, index, close_open, inner_start = tag
                close_tag = f"</{kind}_{index}>"
                close_idx = annotated_sample.find(close_tag, close_open)
                if close_idx < 0:
                    raise DefectTagParseError(
                        f"Unclosed tag {kind}_{index} at position {i}"
                    )
                inner = annotated_sample[inner_start:close_idx]
                out.append(inner)
                i = close_idx + len(close_tag)
                continue
        out.append(annotated_sample[i])
        i += 1
    return "".join(out)


def parse_defect_spans(
    annotated_sample: str,
    model_output: str,
) -> List[DefectSpan]:
    """Parse defect spans from tagged text aligned to ``model_output``."""
    model_output = _normalize_newlines(model_output)
    annotated_sample = _normalize_newlines(annotated_sample)

    if annotated_sample == model_output:
        return []

    stripped = strip_defect_tags(annotated_sample)
    if stripped != model_output:
        raise DefectTagParseError(
            "Stripping tags from annotated_sample does not reproduce model_output"
        )

    spans: List[DefectSpan] = []
    pos = 0
    global_index = 0
    rwrt_seen = 0
    insrt_seen = 0
    i = 0
    n = len(annotated_sample)

    while i < n:
        if annotated_sample[i] == "<" and not _in_string_at(annotated_sample, i):
            tag = _try_parse_opening_tag(annotated_sample, i)
            if tag is not None:
                kind, index, close_open, inner_start = tag
                close_tag = f"</{kind}_{index}>"
                close_idx = annotated_sample.find(close_tag, close_open)
                if close_idx < 0:
                    raise DefectTagParseError(
                        f"Unclosed tag {kind}_{index} at position {i}"
                    )
                inner = annotated_sample[inner_start:close_idx]
                if kind == "RWRT":
                    if index != rwrt_seen:
                        raise DefectTagParseError(
                            f"Expected RWRT_{rwrt_seen}, got RWRT_{index}"
                        )
                    if not inner:
                        raise DefectTagParseError("RWRT span must be non-empty")
                    start = pos
                    end = pos + len(inner)
                    spans.append(
                        DefectSpan(
                            global_index=global_index,
                            kind="RWRT",
                            start=start,
                            end=end,
                        )
                    )
                    pos = end
                    rwrt_seen += 1
                else:
                    if index != insrt_seen:
                        raise DefectTagParseError(
                            f"Expected INSRT_{insrt_seen}, got INSRT_{index}"
                        )
                    if inner == "":
                        close_end = close_idx + len(close_tag)
                        if close_end != n or pos != len(model_output):
                            raise DefectTagParseError(
                                "Empty INSRT tag is only allowed at EOF"
                            )
                        spans.append(
                            DefectSpan(
                                global_index=global_index,
                                kind="INSRT",
                                start=len(model_output),
                                end=len(model_output),
                            )
                        )
                    elif len(inner) != 1:
                        raise DefectTagParseError(
                            "INSRT tag must wrap exactly one character or be empty at EOF"
                        )
                    else:
                        start = pos
                        end = pos + 1
                        spans.append(
                            DefectSpan(
                                global_index=global_index,
                                kind="INSRT",
                                start=start,
                                end=end,
                            )
                        )
                        pos = end
                    insrt_seen += 1
                global_index += 1
                i = close_idx + len(close_tag)
                continue

        if pos >= len(model_output):
            raise DefectTagParseError(
                "Annotated sample has extra characters beyond model_output"
            )
        if annotated_sample[i] != model_output[pos]:
            raise DefectTagParseError(
                f"Mismatch at annotated pos {i} / model_output pos {pos}"
            )
        i += 1
        pos += 1

    if pos != len(model_output):
        raise DefectTagParseError(
            f"Parser ended at model_output pos {pos}, expected {len(model_output)}"
        )

    _validate_spans(spans, model_output)
    return spans


def _validate_spans(spans: List[DefectSpan], model_output: str) -> None:
    for span in spans:
        if span.kind == "RWRT" and span.end <= span.start:
            raise DefectTagParseError("RWRT span must be non-empty")
        if span.kind == "INSRT":
            width = span.end - span.start
            if width not in {0, 1}:
                raise DefectTagParseError("Invalid INSRT span width")
            if width == 0 and span.start != len(model_output):
                raise DefectTagParseError("Zero-width INSRT must be at EOF")

    for left, right in zip(spans, spans[1:]):
        if right.start < left.end:
            raise DefectTagParseError("Overlapping defect spans detected")


def _parse_explanation_key(key: object) -> Optional[int]:
    if isinstance(key, bool):
        return None
    if isinstance(key, int):
        return key
    text = str(key).strip()
    if not text:
        return None
    try:
        return int(text)
    except (TypeError, ValueError):
        pass
    match = _EXPLANATION_KEY_RE.match(text)
    if match:
        return int(match.group(1) or match.group(2))
    return None


def parse_stored_defect_explanations(raw: object) -> dict[int, str]:
    """Parse defect_explanations from JSON text or a dict (e.g. HF dataset row)."""
    if not raw:
        return {}
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return {}
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            return {}
        if not isinstance(parsed, dict):
            return {}
        raw = parsed
    elif not isinstance(raw, dict):
        return {}

    result: dict[int, str] = {}
    for key, value in raw.items():
        if value is None:
            continue
        text = str(value).strip()
        if not text or text.lower() == "none":
            continue
        idx = _parse_explanation_key(key)
        if idx is not None:
            result[idx] = text
    return result


def serialize_defect_explanations(raw: object) -> str:
    """Serialize defect_explanations as JSON for HF storage (variable-length, no padding)."""
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return "{}"
        parsed = parse_stored_defect_explanations(stripped)
        if not parsed and stripped not in ("", "{}"):
            return stripped
        raw = parsed
    else:
        raw = parse_stored_defect_explanations(raw)

    payload = {str(idx): text for idx, text in sorted(raw.items())}
    return json.dumps(payload, ensure_ascii=False)


serialize_defect_fixes = serialize_defect_explanations


def defect_explanation_format_guidance() -> str:
    return """Each explanation must use this exact format:

<essence>

EDIT/INSERT:
<suggested code>

- <essence>: one short sentence stating the true core issue (what is wrong).
- Blank line between essence and the action label.
- Action label line must be exactly "EDIT:" for RWRT defects or "INSERT:" for INSRT defects.
- <suggested code>: replacement text for EDIT, or insertion text for INSERT, on the
  following line(s).

Example (RWRT):
The termination condition incorrectly uses is_balanced on the current group.

EDIT:
open_count == 0

Example (INSRT):
Missing return statement before the result expression.

INSERT:
return """


def validate_defect_explanation_format(text: str) -> None:
    normalized = _normalize_newlines(text).strip()
    if not normalized:
        raise ValueError("defect explanation is empty")
    if "\n\n" not in normalized:
        raise ValueError(
            "defect explanation must separate essence and EDIT/INSERT with a blank line"
        )
    essence_part, action_part = normalized.split("\n\n", 1)
    if not essence_part.strip():
        raise ValueError("defect explanation essence is empty")
    action_lines = action_part.splitlines()
    if not action_lines:
        raise ValueError("defect explanation is missing EDIT:/INSERT: section")
    header = action_lines[0].rstrip()
    if header not in ("EDIT:", "INSERT:"):
        raise ValueError(
            "defect explanation action line must be exactly EDIT: or INSERT:"
        )
    code = "\n".join(action_lines[1:]).strip()
    if not code:
        raise ValueError(
            "defect explanation is missing suggested code after EDIT:/INSERT:"
        )


def normalize_defect_explanations(
    raw: object,
    *,
    spans: Optional[List[DefectSpan]] = None,
) -> dict[int, str]:
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("defect_explanations must be a dict")

    parsed: dict[int, str] = {}
    unparsed: list[tuple[object, str]] = []
    for key, value in raw.items():
        text = str(value or "").strip()
        if not text:
            raise ValueError(f"Empty explanation for defect {key!r}")
        idx = _parse_explanation_key(key)
        if idx is None:
            unparsed.append((key, text))
        elif idx in parsed:
            if len(text) > len(parsed[idx]):
                parsed[idx] = text
        else:
            parsed[idx] = text

    if unparsed and spans:
        span_mapped = _explanations_for_spans(raw, spans)
        for idx, text in span_mapped.items():
            parsed.setdefault(idx, text)
        unparsed = [
            (key, text)
            for key, text in unparsed
            if _parse_explanation_key(key) is None
            and text not in parsed.values()
        ]

    if unparsed:
        next_idx = max(parsed.keys(), default=-1) + 1
        for key, text in unparsed:
            while next_idx in parsed:
                next_idx += 1
            parsed[next_idx] = text
            next_idx += 1

    return parsed


def _explanations_for_spans(
    raw: object,
    spans: List[DefectSpan],
) -> dict[int, str]:
    if not isinstance(raw, dict):
        return {}
    parsed: dict[int, str] = {}
    for span in spans:
        value = raw.get(span.global_index, raw.get(str(span.global_index)))
        text = str(value or "").strip()
        if text:
            parsed[span.global_index] = text
    return parsed


def validate_defect_explanations(
    explanations: dict[int, str],
    spans: List[DefectSpan],
) -> None:
    expected = list(range(len(spans)))
    keys = sorted(explanations)
    if keys != expected:
        raise ValueError(
            f"defect_explanations keys {keys} do not match expected {expected}"
        )


def validate_fixed_sample_edits(
    model_output: str,
    fixed_sample: str,
    spans: List[DefectSpan],
) -> None:
    """Verify ``fixed_sample`` only edits RWRT spans or inserts before INSRT anchors."""
    model_output = _normalize_newlines(model_output)
    fixed_sample = _normalize_newlines(fixed_sample)

    if not spans:
        if model_output != fixed_sample:
            raise FixedSampleValidationError(
                "fixed_sample must equal model_output when there are no defect spans"
            )
        return

    mo_i = 0
    fx_i = 0

    for idx, span in enumerate(spans):
        untagged_len = span.start - mo_i
        if untagged_len < 0:
            raise FixedSampleValidationError(
                f"defect span {span.global_index} overlaps a previous edit region"
            )
        if model_output[mo_i:span.start] != fixed_sample[fx_i : fx_i + untagged_len]:
            raise FixedSampleValidationError(
                "fixed_sample modifies code outside defect spans"
            )
        mo_i = span.start
        fx_i += untagged_len

        if span.kind == "RWRT":
            mo_i = span.end
            next_anchor = (
                spans[idx + 1].start if idx + 1 < len(spans) else len(model_output)
            )
            sync_text = model_output[span.end:next_anchor]
            if sync_text:
                pos = fixed_sample.find(sync_text, fx_i)
                if pos < 0:
                    raise FixedSampleValidationError(
                        f"fixed_sample RWRT_{span.global_index} rewrite extends into "
                        "untagged code"
                    )
                fx_i = pos
            elif span.end >= len(model_output):
                fx_i = len(fixed_sample)
        else:
            if span.end == span.start:
                if mo_i != len(model_output):
                    raise FixedSampleValidationError(
                        "empty INSRT tag must appear at EOF in model_output"
                    )
                mo_i = len(model_output)
                fx_i = len(fixed_sample)
            else:
                next_anchor = (
                    spans[idx + 1].start if idx + 1 < len(spans) else len(model_output)
                )
                sync_text = model_output[mo_i:next_anchor]
                pos = fixed_sample.find(sync_text, fx_i)
                if pos < 0:
                    raise FixedSampleValidationError(
                        f"fixed_sample INSRT_{span.global_index} insertion is invalid"
                    )
                mo_i = next_anchor
                fx_i = pos + len(sync_text)

    if model_output[mo_i:] != fixed_sample[fx_i:]:
        raise FixedSampleValidationError(
            "fixed_sample modifies code outside defect spans"
        )


def apply_defect_spans(model_output: str, spans: List[DefectSpan]) -> str:
    """Wrap ``model_output`` defect spans with indexed RWRT/INSRT tags."""
    model_output = _normalize_newlines(model_output)
    if not spans:
        return model_output

    parts: List[str] = []
    pos = 0
    rwrt_index = 0
    insrt_index = 0
    for span in spans:
        parts.append(model_output[pos : span.start])
        inner = model_output[span.start : span.end]
        if span.kind == "RWRT":
            parts.append(f"<RWRT_{rwrt_index}>{inner}</RWRT_{rwrt_index}>")
            rwrt_index += 1
        elif span.end == span.start:
            parts.append(f"<INSRT_{insrt_index}></INSRT_{insrt_index}>")
            insrt_index += 1
        else:
            parts.append(f"<INSRT_{insrt_index}>{inner}</INSRT_{insrt_index}>")
            insrt_index += 1
        pos = span.end
    parts.append(model_output[pos:])
    return "".join(parts)


def repair_annotated_sample(
    *,
    model_output: str,
    annotated_sample: str,
    fixed_sample: str,
    defect_explanations: object,
) -> dict[str, object]:
    """Re-anchor defect tags on ``model_output``, rebuilding from diff if needed."""
    model_output = _normalize_newlines(model_output)
    annotated_sample = _normalize_newlines(annotated_sample)
    fixed_sample = _normalize_newlines(fixed_sample)

    try:
        spans = parse_defect_spans(annotated_sample, model_output)
        validate_fixed_sample_edits(model_output, fixed_sample, spans)
        explanations = normalize_defect_explanations(
            _explanations_for_spans(defect_explanations, spans)
        )
        if spans:
            validate_defect_explanations(explanations, spans)
        return {
            "annotated_sample": apply_defect_spans(model_output, spans),
            "defect_explanations": explanations,
        }
    except (DefectTagParseError, FixedSampleValidationError, ValueError):
        pass

    if not fixed_sample.strip():
        raise DefectTagParseError(
            "Cannot repair annotated_sample without a non-empty fixed_sample"
        )

    spans = _character_diff_to_spans(model_output, fixed_sample)
    validate_fixed_sample_edits(model_output, fixed_sample, spans)
    explanations = _remap_explanations(defect_explanations, len(spans))
    if spans:
        validate_defect_explanations(explanations, spans)
    return {
        "annotated_sample": apply_defect_spans(model_output, spans),
        "defect_explanations": explanations,
    }


def revise_annotation_against_fixed(
    *,
    model_output: str,
    annotated_sample: str,
    fixed_sample: str,
    defect_explanations: object,
) -> dict[str, object]:
    """Shrink defect spans to exclude model text unchanged in ``fixed_sample``."""
    model_output = _normalize_newlines(model_output)
    annotated_sample = _normalize_newlines(annotated_sample)
    fixed_sample = _normalize_newlines(fixed_sample)

    spans = parse_defect_spans(annotated_sample, model_output)
    validate_fixed_sample_edits(model_output, fixed_sample, spans)
    explanations = _explanations_for_spans(defect_explanations, spans)
    trimmed_spans, trimmed_explanations = trim_spans_against_fixed(
        model_output,
        fixed_sample,
        spans,
        explanations,
    )
    if trimmed_spans:
        validate_defect_explanations(trimmed_explanations, trimmed_spans)
    return {
        "annotated_sample": apply_defect_spans(model_output, trimmed_spans),
        "defect_explanations": trimmed_explanations,
    }


def trim_spans_against_fixed(
    model_output: str,
    fixed_sample: str,
    spans: List[DefectSpan],
    explanations: dict[int, str],
) -> tuple[List[DefectSpan], dict[int, str]]:
    """Return defect spans limited to model text that differs from ``fixed_sample``."""
    model_output = _normalize_newlines(model_output)
    fixed_sample = _normalize_newlines(fixed_sample)

    revised_spans: List[DefectSpan] = []
    revised_explanations: dict[int, str] = {}
    next_global = 0

    for span, rewrite_mo, rewrite_fx, insert_text in _iter_span_alignments(
        model_output,
        fixed_sample,
        spans,
    ):
        explanation = explanations.get(span.global_index)
        if explanation is None:
            continue

        if span.kind == "RWRT":
            insrt_offset = _try_insrt_anchor_offset(rewrite_mo, rewrite_fx)
            if insrt_offset is not None:
                anchor_start = span.start + insrt_offset
                revised_spans.append(
                    DefectSpan(
                        global_index=next_global,
                        kind="INSRT",
                        start=anchor_start,
                        end=anchor_start + 1,
                    )
                )
                revised_explanations[next_global] = explanation
                next_global += 1
                continue

            for local_start, local_end in _changed_ranges_in_rewrite(
                rewrite_mo,
                rewrite_fx,
            ):
                local_mo = rewrite_mo[local_start:local_end]
                local_fx = _fixed_text_for_model_range(
                    rewrite_mo,
                    rewrite_fx,
                    local_start,
                    local_end,
                )
                insrt_offset = _try_insrt_anchor_offset(local_mo, local_fx)
                if insrt_offset is not None:
                    anchor_start = span.start + local_start + insrt_offset
                    revised_spans.append(
                        DefectSpan(
                            global_index=next_global,
                            kind="INSRT",
                            start=anchor_start,
                            end=anchor_start + 1,
                        )
                    )
                    revised_explanations[next_global] = explanation
                    next_global += 1
                    continue

                revised_spans.append(
                    DefectSpan(
                        global_index=next_global,
                        kind="RWRT",
                        start=span.start + local_start,
                        end=span.start + local_end,
                    )
                )
                revised_explanations[next_global] = explanation
                next_global += 1
            continue

        if not insert_text:
            continue

        revised_spans.append(
            DefectSpan(
                global_index=next_global,
                kind="INSRT",
                start=span.start,
                end=span.end,
            )
        )
        revised_explanations[next_global] = explanation
        next_global += 1

    return revised_spans, revised_explanations


def _iter_span_alignments(
    model_output: str,
    fixed_sample: str,
    spans: List[DefectSpan],
) -> Iterator[tuple[DefectSpan, str, str, str]]:
    mo_i = 0
    fx_i = 0

    for idx, span in enumerate(spans):
        untagged_len = span.start - mo_i
        if untagged_len < 0:
            raise FixedSampleValidationError(
                f"defect span {span.global_index} overlaps a previous edit region"
            )
        if model_output[mo_i : span.start] != fixed_sample[fx_i : fx_i + untagged_len]:
            raise FixedSampleValidationError(
                "fixed_sample modifies code outside defect spans"
            )
        mo_i = span.start
        fx_i += untagged_len

        if span.kind == "RWRT":
            rewrite_mo = model_output[span.start : span.end]
            mo_i = span.end
            next_anchor = (
                spans[idx + 1].start if idx + 1 < len(spans) else len(model_output)
            )
            sync_text = model_output[span.end : next_anchor]
            if sync_text:
                pos = fixed_sample.find(sync_text, fx_i)
                if pos < 0:
                    raise FixedSampleValidationError(
                        f"fixed_sample RWRT_{span.global_index} rewrite extends into "
                        "untagged code"
                    )
            elif span.end >= len(model_output):
                pos = len(fixed_sample)
            else:
                pos = fx_i
            yield span, rewrite_mo, fixed_sample[fx_i:pos], ""
            fx_i = pos
            continue

        if span.end == span.start:
            if mo_i != len(model_output):
                raise FixedSampleValidationError(
                    "empty INSRT tag must appear at EOF in model_output"
                )
            yield span, "", "", fixed_sample[fx_i:]
            mo_i = len(model_output)
            fx_i = len(fixed_sample)
            continue

        next_anchor = (
            spans[idx + 1].start if idx + 1 < len(spans) else len(model_output)
        )
        sync_text = model_output[mo_i:next_anchor]
        pos = fixed_sample.find(sync_text, fx_i)
        if pos < 0:
            raise FixedSampleValidationError(
                f"fixed_sample INSRT_{span.global_index} insertion is invalid"
            )
        yield span, model_output[mo_i : span.end], "", fixed_sample[fx_i:pos]
        mo_i = next_anchor
        fx_i = pos + len(sync_text)

    if model_output[mo_i:] != fixed_sample[fx_i:]:
        raise FixedSampleValidationError(
            "fixed_sample modifies code outside defect spans"
        )


def _changed_ranges_in_rewrite(rewrite_mo: str, rewrite_fx: str) -> List[tuple[int, int]]:
    if not rewrite_mo:
        return []

    mo_lines = _split_lines_keepends(rewrite_mo)
    if not mo_lines:
        return [(0, len(rewrite_mo))]

    fx_lines = _split_lines_keepends(rewrite_fx)
    matcher = SequenceMatcher(
        None,
        [line.lstrip() for line in mo_lines],
        [line.lstrip() for line in fx_lines],
    )
    line_starts = _line_start_offsets(mo_lines)

    ranges: List[tuple[int, int]] = []
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag in {"delete", "replace"} and i1 < i2:
            start = line_starts[i1]
            end = line_starts[i2 - 1] + len(mo_lines[i2 - 1])
            ranges.append((start, end))
    return _merge_ranges(ranges)


def _try_insrt_anchor_offset(rewrite_mo: str, rewrite_fx: str) -> Optional[int]:
    """Return anchor offset when ``rewrite_fx`` inserts text before one model character."""
    if not rewrite_mo or rewrite_mo == rewrite_fx:
        return None

    for anchor_offset in range(len(rewrite_mo) - 1, -1, -1):
        prefix = rewrite_mo[:anchor_offset]
        anchor = rewrite_mo[anchor_offset]
        suffix = rewrite_mo[anchor_offset + 1 :]
        if not rewrite_fx.startswith(prefix) or not rewrite_fx.endswith(suffix):
            continue
        insert_and_anchor = rewrite_fx[len(prefix) : len(rewrite_fx) - len(suffix)]
        if not insert_and_anchor.endswith(anchor):
            continue
        insert_text = insert_and_anchor[:-1]
        if insert_text:
            return anchor_offset
    return None


def _fixed_text_for_model_range(
    rewrite_mo: str,
    rewrite_fx: str,
    start: int,
    end: int,
) -> str:
    if start == 0 and end == len(rewrite_mo):
        return rewrite_fx

    matcher = SequenceMatcher(None, rewrite_mo, rewrite_fx)
    chunks: List[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "insert":
            if start <= i1 < end:
                chunks.append(rewrite_fx[j1:j2])
            continue

        overlap_start = max(i1, start)
        overlap_end = min(i2, end)
        if overlap_start >= overlap_end:
            continue

        if tag == "equal":
            chunks.append(rewrite_mo[overlap_start:overlap_end])
            continue

        if tag != "replace" or i2 <= i1:
            continue

        mo_len = i2 - i1
        fx_len = j2 - j1
        rel_start = overlap_start - i1
        rel_end = overlap_end - i1
        fx_start = j1 + (fx_len * rel_start) // mo_len
        fx_end = j1 + (fx_len * rel_end) // mo_len
        if fx_start < fx_end:
            chunks.append(rewrite_fx[fx_start:fx_end])

    return "".join(chunks)


def _split_lines_keepends(text: str) -> List[str]:
    if not text:
        return []
    lines = text.splitlines(keepends=True)
    if not lines:
        return [text]
    if not text.endswith(("\n", "\r\n", "\r")) and not lines[-1].endswith(("\n", "\r\n", "\r")):
        return lines
    return lines


def _line_start_offsets(lines: List[str]) -> List[int]:
    offsets: List[int] = []
    pos = 0
    for line in lines:
        offsets.append(pos)
        pos += len(line)
    return offsets


def _merge_ranges(ranges: List[tuple[int, int]]) -> List[tuple[int, int]]:
    if not ranges:
        return []

    merged = [ranges[0]]
    for start, end in ranges[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _character_diff_to_spans(
    model_output: str,
    fixed_sample: str,
) -> List[DefectSpan]:
    """Derive RWRT/INSRT spans from a character diff between model and fixed code."""
    model_output = _normalize_newlines(model_output)
    fixed_sample = _normalize_newlines(fixed_sample)
    if model_output == fixed_sample:
        return []

    matcher = SequenceMatcher(None, model_output, fixed_sample, autojunk=False)
    raw: List[Tuple[str, int, int]] = []
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag in {"replace", "delete"} and i2 > i1:
            raw.append(("RWRT", i1, i2))
            continue
        if tag == "insert":
            anchor = min(i1, len(model_output))
            if anchor >= len(model_output):
                raw.append(("INSRT", len(model_output), len(model_output)))
            else:
                raw.append(("INSRT", anchor, anchor + 1))

    return _merge_diff_spans(model_output, raw)


def _normalize_insrt_bounds(start: int, end: int) -> Tuple[int, int]:
    """INSRT spans must be empty (EOF) or exactly one character wide."""
    if start == end:
        return start, end
    if end - start == 1:
        return start, end
    return start, start + 1


def _merge_diff_spans(
    model_output: str,
    raw: List[Tuple[str, int, int]],
) -> List[DefectSpan]:
    if not raw:
        return []

    merged: List[Tuple[str, int, int]] = []
    for kind, start, end in sorted(raw, key=lambda item: (item[1], item[2])):
        if kind == "INSRT":
            if merged and merged[-1][0] == "INSRT" and merged[-1][1:] == (start, end):
                continue
            merged.append((kind, start, end))
            continue
        if merged and merged[-1][0] == kind and start <= merged[-1][2]:
            merged[-1] = (kind, merged[-1][1], max(merged[-1][2], end))
            continue
        merged.append((kind, start, end))

    collapsed: List[Tuple[str, int, int]] = []
    for kind, start, end in merged:
        if kind != "RWRT" or not collapsed or collapsed[-1][0] != "RWRT":
            collapsed.append((kind, start, end))
            continue
        previous_kind, previous_start, previous_end = collapsed[-1]
        gap = model_output[previous_end:start]
        if gap and not gap.strip():
            collapsed[-1] = (previous_kind, previous_start, end)
        else:
            collapsed.append((kind, start, end))

    spans: List[DefectSpan] = []
    for global_index, (kind, start, end) in enumerate(collapsed):
        if kind == "INSRT":
            start, end = _normalize_insrt_bounds(start, end)
        spans.append(
            DefectSpan(
                global_index=global_index,
                kind=kind,  # type: ignore[arg-type]
                start=start,
                end=end,
            )
        )
    _validate_spans(spans, model_output)
    return spans


def _remap_explanations(raw: object, span_count: int) -> dict[int, str]:
    if span_count == 0:
        return {}

    parsed = _explanations_for_spans(
        raw,
        [
            DefectSpan(global_index=index, kind="RWRT", start=0, end=1)
            for index in range(span_count)
        ],
    )
    fallback = next(
        (text for text in parsed.values() if text.strip()),
        "Incorrect generated code.",
    )
    return {index: parsed.get(index, fallback) for index in range(span_count)}


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _try_parse_opening_tag(
    text: str,
    start: int,
) -> Optional[Tuple[TagKind, int, int, int]]:
    for kind in ("RWRT", "INSRT"):
        prefix = f"<{kind}_"
        if not text.startswith(prefix, start):
            continue
        j = start + len(prefix)
        digits: List[str] = []
        while j < len(text) and text[j].isdigit():
            digits.append(text[j])
            j += 1
        if not digits or j >= len(text) or text[j] != ">":
            continue
        index = int("".join(digits))
        return kind, index, j + 1, j + 1
    return None


def _in_string_at(text: str, index: int) -> bool:
    """Return True if ``index`` lies inside a string literal in ``text``."""
    i = 0
    n = len(text)
    while i < n:
        if i >= index:
            return False
        ch = text[i]
        if ch in {"'", '"'}:
            quote = ch
            if text.startswith(quote * 3, i):
                quote *= 3
                i += 3
                while i < n:
                    if text.startswith(quote, i):
                        i += 3
                        break
                    if text[i] == "\\" and len(quote) == 1:
                        i += 2
                        continue
                    i += 1
                continue
            i += 1
            escaped = False
            while i < n:
                if escaped:
                    escaped = False
                    i += 1
                    continue
                if text[i] == "\\":
                    escaped = True
                    i += 1
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "#":
            while i < n and text[i] != "\n":
                if i >= index:
                    return False
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            while i < n and text[i] != "\n":
                if i >= index:
                    return False
                i += 1
            continue
        i += 1
    return False
