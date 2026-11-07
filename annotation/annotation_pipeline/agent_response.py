from __future__ import annotations

import json
import re
from typing import Any, Dict, Mapping, Optional, Sequence

from defection_agents.utils import parse_json_blob

_PRODUCER_STRING_KEYS = (
    "producer_analysis",
    "fixed_sample",
    "model_output",
    "span_analysis",
)


def parse_producer_json(
    text: str,
    *,
    required_keys: Sequence[str],
) -> Dict[str, Any]:
    raw = str(text or "").strip()
    if not raw:
        return {}

    parsed: Dict[str, Any] = dict(parse_json_blob(raw))
    for key, value in _extract_string_fields(raw, _PRODUCER_STRING_KEYS).items():
        parsed.setdefault(key, value)

    if "spans_to_remove" in required_keys and "spans_to_remove" not in parsed:
        extracted = _extract_spans_to_remove(raw)
        if extracted is not None:
            parsed["spans_to_remove"] = extracted

    if "defect_explanations" in required_keys:
        explanations = _extract_defect_explanations(raw)
        if explanations is not None:
            parsed.setdefault("defect_explanations", explanations)

    if not all(_has_required_value(parsed, key) for key in required_keys):
        return {}
    return _normalize_producer_parsed(parsed)


def producer_parse_retry_hint(
    text: str,
    *,
    required_keys: Sequence[str],
) -> str:
    raw = str(text or "").strip()
    missing = [key for key in required_keys if not _field_present(raw, key)]
    if missing:
        return (
            "Your previous reply was not valid JSON or omitted required keys "
            f"({', '.join(missing)}). Return ONLY a single JSON object with keys: "
            f"{', '.join(required_keys)}. No markdown, no prose, no code fences."
        )
    return (
        "Your previous reply was not valid JSON. Return ONLY a single JSON object "
        f"with keys: {', '.join(required_keys)}. No markdown, no prose, no code fences."
    )


def parse_reviewer_json(text: str) -> Dict[str, Any]:
    parsed = parse_json_blob(str(text or ""))
    if not parsed:
        return {}
    approved = parsed.get("approved")
    feedback = str(parsed.get("feedback") or "").strip()
    if isinstance(approved, str):
        approved = approved.strip().lower() in {"true", "1", "yes"}
    return {"approved": bool(approved), "feedback": feedback}


def _normalize_producer_parsed(parsed: Mapping[str, Any]) -> Dict[str, Any]:
    normalized: Dict[str, Any] = {}
    for key, value in parsed.items():
        if key == "defect_explanations":
            if isinstance(value, dict):
                normalized[key] = {
                    str(k): str(v)
                    for k, v in value.items()
                    if v is not None and str(v).strip()
                }
            continue
        if key == "spans_to_remove":
            if isinstance(value, list):
                normalized[key] = [int(item) for item in value]
            continue
        if value is None:
            continue
        normalized[str(key)] = str(value) if key != "spans_to_remove" else value
    return normalized


def _has_required_value(parsed: Mapping[str, Any], key: str) -> bool:
    if key not in parsed:
        return False
    value = parsed[key]
    if key == "defect_explanations":
        return isinstance(value, dict)
    if key == "spans_to_remove":
        return isinstance(value, list)
    return str(value or "").strip() != ""


def _field_present(raw: str, key: str) -> bool:
    return re.search(rf'["\']{re.escape(key)}["\']\s*:', raw) is not None


def _extract_string_fields(raw: str, keys: Sequence[str]) -> Dict[str, str]:
    extracted: Dict[str, str] = {}
    for key in keys:
        value = _extract_json_string_field(raw, key)
        if value is not None:
            extracted[key] = value
    return extracted


def _extract_json_string_field(raw: str, key: str) -> Optional[str]:
    pattern = rf'["\']{re.escape(key)}["\']\s*:\s*"'
    match = re.search(pattern, raw)
    if not match:
        return None
    start = match.end()
    chars: list[str] = []
    escape = False
    for ch in raw[start:]:
        if escape:
            chars.append(ch)
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            return _decode_json_string("".join(chars))
        chars.append(ch)
    if not chars:
        return None
    return _decode_json_string("".join(chars))


def _decode_json_string(value: str) -> str:
    try:
        return str(json.loads(f'"{value}"'))
    except json.JSONDecodeError:
        return (
            value.replace("\\n", "\n")
            .replace("\\t", "\t")
            .replace('\\"', '"')
            .replace("\\\\", "\\")
        )


def _extract_spans_to_remove(raw: str) -> Optional[list[int]]:
    match = re.search(r'["\']spans_to_remove["\']\s*:\s*\[', raw)
    if not match:
        return None
    start = match.end() - 1
    blob = _extract_balanced_array(raw, start)
    if not blob:
        return None
    try:
        parsed = json.loads(_relax_json_syntax(blob))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, list):
        return None
    return [int(item) for item in parsed]


def _extract_defect_explanations(raw: str) -> Optional[Dict[str, str]]:
    match = re.search(r'["\']defect_explanations["\']\s*:\s*\{', raw)
    if not match:
        return None
    start = match.end() - 1
    blob = _extract_balanced_object(raw, start)
    if not blob:
        return None
    try:
        parsed = json.loads(_relax_json_syntax(blob))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    return {str(key): str(value) for key, value in parsed.items() if value is not None}


def _extract_balanced_object(text: str, start: int) -> str:
    if start < 0 or start >= len(text) or text[start] != "{":
        return ""
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        ch = text[index]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return ""


def _extract_balanced_array(text: str, start: int) -> str:
    if start < 0 or start >= len(text) or text[start] != "[":
        return ""
    depth = 0
    in_string = False
    escape = False
    for index in range(start, len(text)):
        ch = text[index]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return ""


def _relax_json_syntax(blob: str) -> str:
    softened = blob
    softened = re.sub(r"\bTrue\b", "true", softened)
    softened = re.sub(r"\bFalse\b", "false", softened)
    softened = re.sub(r"\bNone\b", "null", softened)
    softened = re.sub(r",\s*([}\]])", r"\1", softened)
    return softened
