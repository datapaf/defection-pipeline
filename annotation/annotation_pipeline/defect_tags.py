from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Set, Tuple

_EXPLANATION_KEY_RE = re.compile(r"^(\d+)_(?:rwrt|insrt|ins|rm)$", re.IGNORECASE)

TagKind = Literal["RWRT", "INSRT", "RM"]


@dataclass(frozen=True)
class DefectSpan:
    global_index: int
    kind: TagKind
    start: int
    end: int


@dataclass(frozen=True)
class TaggedDefect:
    tag_index: int
    kind: TagKind
    start: int
    end: int


class DefectTagParseError(ValueError):
    pass


def strip_defect_tags(annotated_sample: str) -> str:
    if not annotated_sample:
        return ""
    out: List[str] = []
    i = 0
    n = len(annotated_sample)
    while i < n:
        if annotated_sample[i] == "<" and not _in_string_at(annotated_sample, i):
            tag = _try_parse_opening_tag(annotated_sample, i)
            if tag is not None:
                index, kind, close_open, inner_start = tag
                close_tag = f"</{index}_{kind}>"
                close_idx = annotated_sample.find(close_tag, close_open)
                if close_idx < 0:
                    raise DefectTagParseError(
                        f"Unclosed tag {index}_{kind} at position {i}"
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
    model_output = _normalize_newlines(model_output)
    annotated_sample = _normalize_newlines(annotated_sample)

    if annotated_sample == model_output:
        return []

    stripped = strip_defect_tags(annotated_sample)
    if stripped != model_output:
        raise DefectTagParseError(
            "Stripping tags from annotated_sample does not reproduce model_output"
        )

    tagged = _parse_tagged_defects(annotated_sample, model_output)
    spans = [
        DefectSpan(
            global_index=index,
            kind=item.kind,
            start=item.start,
            end=item.end,
        )
        for index, item in enumerate(tagged)
    ]
    _validate_spans(spans, model_output)
    return spans


def _parse_tagged_defects(
    annotated_sample: str,
    model_output: str,
) -> List[TaggedDefect]:
    defects: List[TaggedDefect] = []
    pos = 0
    expected_index = 0
    i = 0
    n = len(annotated_sample)

    while i < n:
        if annotated_sample[i] == "<" and not _in_string_at(annotated_sample, i):
            tag = _try_parse_opening_tag(annotated_sample, i)
            if tag is not None:
                tag_index, kind, close_open, inner_start = tag
                if tag_index != expected_index:
                    raise DefectTagParseError(
                        f"Expected tag index {expected_index}, got {tag_index}"
                    )
                close_tag = f"</{tag_index}_{kind}>"
                close_idx = annotated_sample.find(close_tag, close_open)
                if close_idx < 0:
                    raise DefectTagParseError(
                        f"Unclosed tag {tag_index}_{kind} at position {i}"
                    )
                inner = annotated_sample[inner_start:close_idx]

                if kind == "RWRT":
                    if not inner:
                        raise DefectTagParseError("RWRT span must be non-empty")
                    start = pos
                    end = pos + len(inner)
                    defects.append(
                        TaggedDefect(
                            tag_index=tag_index,
                            kind="RWRT",
                            start=start,
                            end=end,
                        )
                    )
                    pos = end
                elif kind == "RM":
                    if not inner:
                        raise DefectTagParseError("RM span must be non-empty")
                    start = pos
                    end = pos + len(inner)
                    defects.append(
                        TaggedDefect(
                            tag_index=tag_index,
                            kind="RM",
                            start=start,
                            end=end,
                        )
                    )
                    pos = end
                else:
                    if inner == "":
                        if close_idx + len(close_tag) != n or pos != len(model_output):
                            raise DefectTagParseError(
                                "Empty INSRT tag is only allowed at EOF"
                            )
                        defects.append(
                            TaggedDefect(
                                tag_index=tag_index,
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
                        defects.append(
                            TaggedDefect(
                                tag_index=tag_index,
                                kind="INSRT",
                                start=start,
                                end=end,
                            )
                        )
                        pos = end

                expected_index += 1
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
    return defects


def apply_defect_spans(model_output: str, spans: Sequence[DefectSpan]) -> str:
    model_output = _normalize_newlines(model_output)
    if not spans:
        return model_output

    parts: List[str] = []
    pos = 0
    for span in spans:
        parts.append(model_output[pos : span.start])
        inner = model_output[span.start : span.end]
        if span.kind == "RWRT":
            parts.append(
                f"<{span.global_index}_RWRT>{inner}</{span.global_index}_RWRT>"
            )
        elif span.kind == "RM":
            parts.append(
                f"<{span.global_index}_RM>{inner}</{span.global_index}_RM>"
            )
        elif span.end == span.start:
            parts.append(
                f"<{span.global_index}_INSRT></{span.global_index}_INSRT>"
            )
        else:
            parts.append(
                f"<{span.global_index}_INSRT>{inner}</{span.global_index}_INSRT>"
            )
        pos = span.end
    parts.append(model_output[pos:])
    return "".join(parts)


def remove_preliminary_spans(
    *,
    model_output: str,
    preliminary_sample: str,
    spans_to_remove: Sequence[int],
) -> str:
    """Remove preliminary spans and re-index survivors as global defect tags."""
    model_output = _normalize_newlines(model_output)
    preliminary_sample = _normalize_newlines(preliminary_sample)
    remove_set: Set[int] = {int(index) for index in spans_to_remove}

    tagged = _parse_tagged_defects(preliminary_sample, model_output)
    survivors = [item for item in tagged if item.tag_index not in remove_set]
    rebuilt = [
        DefectSpan(global_index=index, kind=item.kind, start=item.start, end=item.end)
        for index, item in enumerate(survivors)
    ]
    return apply_defect_spans(model_output, rebuilt)


def filter_defect_fixes(
    *,
    model_output: str,
    preliminary_sample: str,
    preliminary_fixes: dict[int, str],
    spans_to_remove: Sequence[int],
) -> dict[int, str]:
    """Re-index preliminary defect fixes after span filtering."""
    model_output = _normalize_newlines(model_output)
    preliminary_sample = _normalize_newlines(preliminary_sample)
    remove_set: Set[int] = {int(index) for index in spans_to_remove}

    tagged = _parse_tagged_defects(preliminary_sample, model_output)
    survivors = [item for item in tagged if item.tag_index not in remove_set]
    result: dict[int, str] = {}
    for new_index, item in enumerate(survivors):
        fix_text = preliminary_fixes.get(item.tag_index)
        if fix_text is not None:
            result[new_index] = fix_text
    return result


def defect_verbatim(model_output: str, span: DefectSpan) -> str:
    model_output = _normalize_newlines(model_output)
    if span.kind in {"RWRT", "RM"}:
        return model_output[span.start : span.end]
    if span.end > span.start:
        return model_output[span.start : span.end]
    return ""


def format_defect_list_section(
    *,
    model_output: str,
    annotated_sample: str,
    defect_fixes: dict[int, str],
) -> str:
    spans = parse_defect_spans(annotated_sample, model_output)
    if not spans:
        return "List of defects:\n\n(none)"

    blocks: List[str] = []
    for span in spans:
        verbatim = defect_verbatim(model_output, span)
        fix = defect_fixes.get(span.global_index, "")
        blocks.append(
            "\n".join(
                [
                    f"- Defect {span.global_index}",
                    f"Defect type: {span.kind}",
                    f"Defect verbatim: {verbatim}",
                    f"Defect fix: {fix}",
                ]
            )
        )
    return "List of defects:\n\n" + "\n\n".join(blocks)


def strip_defect_fix_suffix(explanation: str) -> str:
    text = str(explanation).rstrip()
    markers = (
        "\n\nINSERT here the following code:",
        "\n\nREPLACE this code with the following code:",
        "\n\nREMOVE this code.",
        "\n[Suggestion]",
        "\n\nInsert: `",
        "\n\nReplace with: `",
    )
    earliest = -1
    for marker in markers:
        index = text.find(marker)
        if index >= 0 and (earliest < 0 or index < earliest):
            earliest = index
    if earliest >= 0:
        return text[:earliest].rstrip()
    return text


def format_fix_text_for_display(fix_text: str) -> str:
    return fix_text.replace("\n", "\\n\n")


def _format_fix_code_fence(displayed_fix: str) -> str:
    fence = f"```\n{displayed_fix}"
    if not displayed_fix.endswith("\n"):
        fence += "\n"
    return fence + "```"


def format_defect_fix_suffix(kind: TagKind, fix_text: str) -> str:
    displayed_fix = format_fix_text_for_display(fix_text)
    if kind == "INSRT":
        return (
            "\n\nINSERT here the following code:\n"
            + _format_fix_code_fence(displayed_fix)
        )
    if kind == "RM":
        return "\n\nREMOVE this code."
    if not fix_text:
        return "\n\nREMOVE this code."
    return (
        "\n\nREPLACE this code with the following code:\n"
        + _format_fix_code_fence(displayed_fix)
    )


def postprocess_defect_explanations(
    *,
    model_output: str,
    annotated_sample: str,
    defect_explanations: dict[int, str],
    defect_fixes: dict[int, str],
) -> dict[int, str]:
    if not defect_explanations:
        return {}

    spans = parse_defect_spans(annotated_sample, model_output)
    span_kinds = {span.global_index: span.kind for span in spans}
    result: dict[int, str] = {}
    for index in sorted(defect_explanations):
        explanation = strip_defect_fix_suffix(defect_explanations[index])
        kind = span_kinds.get(index)
        if kind is not None and index in defect_fixes:
            explanation = explanation + format_defect_fix_suffix(
                kind,
                defect_fixes[index],
            )
        result[index] = explanation
    return result


def _validate_spans(spans: List[DefectSpan], model_output: str) -> None:
    for span in spans:
        if span.kind in {"RWRT", "RM"} and span.end <= span.start:
            raise DefectTagParseError(f"{span.kind} span must be non-empty")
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
        return int(match.group(1))
    return None


def parse_stored_defect_explanations(raw: object) -> dict[int, str]:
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


parse_stored_defect_fixes = parse_stored_defect_explanations
serialize_defect_fixes = serialize_defect_explanations


def normalize_defect_explanations(
    raw: object,
    *,
    span_count: Optional[int] = None,
) -> dict[int, str]:
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("defect_explanations must be a dict")

    parsed: dict[int, str] = {}
    for key, value in raw.items():
        text = str(value or "").strip()
        if not text:
            raise ValueError(f"Empty explanation for defect {key!r}")
        idx = _parse_explanation_key(key)
        if idx is None:
            raise ValueError(f"Invalid defect explanation key: {key!r}")
        parsed[idx] = text

    if span_count is not None:
        validate_defect_explanations(parsed, span_count)
    return parsed


def validate_defect_explanations(
    explanations: dict[int, str],
    span_count: int,
) -> None:
    expected = list(range(span_count))
    keys = sorted(explanations)
    if keys != expected:
        raise ValueError(
            f"defect_explanations keys {keys} do not match expected {expected}"
        )


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _try_parse_opening_tag(
    text: str,
    start: int,
) -> Optional[Tuple[int, TagKind, int, int]]:
    if start >= len(text) or text[start] != "<":
        return None
    j = start + 1
    digits: List[str] = []
    while j < len(text) and text[j].isdigit():
        digits.append(text[j])
        j += 1
    if not digits or j >= len(text) or text[j] != "_":
        return None
    j += 1
    for kind in ("RWRT", "INSRT", "RM"):
        if text.startswith(kind, j):
            close = j + len(kind)
            if close < len(text) and text[close] == ">":
                return int("".join(digits)), kind, close + 1, close + 1
    return None


def _in_string_at(text: str, index: int) -> bool:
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
