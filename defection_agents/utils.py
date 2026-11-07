from __future__ import annotations

import re
from typing import Any, Dict, Optional

CODE_BLOCK_RE = re.compile(r"```(?:[\w.+-]+)?\s*(.*?)```", re.DOTALL)

_LANGUAGE_START_PATTERNS = {
    "python": [
        re.compile(r"^\s*(?:from|import)\s+\S+"),
        re.compile(r"^\s*@\w+"),
        re.compile(r"^\s*(?:async\s+def|def|class)\s+\w+"),
    ],
    "go": [
        re.compile(r"^\s*package\s+\w+"),
        re.compile(r"^\s*import\s*(?:\(|[\"`])"),
        re.compile(r"^\s*func\s+(?:\([^)]*\)\s*)?\w+\s*\("),
        re.compile(r"^\s*type\s+\w+\s+(?:struct|interface)"),
    ],
    "racket": [
        re.compile(r"^\s*#lang\b"),
        re.compile(r"^\s*\(\s*define\b"),
        re.compile(r"^\s*\(\s*provide\b"),
        re.compile(r"^\s*\(\s*require\b"),
    ],
}

_LANG_DIRECTIVE_RE = re.compile(r"(?m)^(#lang[^\n]*)$")

_INTO_LANGUAGE_RE = re.compile(r"\binto\s+([A-Za-z+#]+)\b", re.IGNORECASE)
_LANGUAGE_ALIASES = {
    "golang": "go",
    "py": "python",
    "js": "javascript",
    "ts": "typescript",
    "c++": "cpp",
}


def canonical_language_name(name: str) -> str:
    key = (name or "").strip().lower()
    if not key:
        return ""
    return _LANGUAGE_ALIASES.get(key, key)


def infer_target_language(meta: Optional[Dict[str, Any]] = None, *, fallback: str = "") -> str:
    """Best-effort target language from stored meta (for backfill / older rows)."""
    parsed = meta if isinstance(meta, dict) else {}
    for key in ("target_language", "language"):
        value = canonical_language_name(str(parsed.get(key) or ""))
        if value:
            return value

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
        match = _INTO_LANGUAGE_RE.search(blob)
        if match:
            return canonical_language_name(match.group(1))

    start_code = str(parsed.get("start_code") or "")
    for language, patterns in _LANGUAGE_START_PATTERNS.items():
        for line in start_code.splitlines()[:30]:
            if any(pattern.search(line) for pattern in patterns):
                return language
    return canonical_language_name(fallback)


_REFINE_MARKERS = (
    "\nPrevious translation was rejected.",
    "\n\nPrevious translation was rejected.",
)


def _strip_translation_refine_tail(text: str) -> str:
    trimmed = text or ""
    cut = len(trimmed)
    for marker in _REFINE_MARKERS:
        idx = trimmed.find(marker)
        if 0 <= idx < cut:
            cut = idx
    return trimmed[:cut].strip()


def extract_after_header(text: str, header: str) -> str:
    blob = text or ""
    idx = blob.rfind(header)
    if idx < 0:
        return ""
    return _strip_translation_refine_tail(blob[idx + len(header) :])


def recover_original_artifacts(meta: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Recover original prompt/solution/tests from stored translation messages."""
    parsed = meta if isinstance(meta, dict) else {}
    translation = parsed.get("translation")
    if not isinstance(translation, dict):
        translation = {}
    prompt_instructions = str(translation.get("prompt_instructions") or "")
    solution_instructions = str(translation.get("solution_instructions") or "")
    test_instructions = str(translation.get("test_instructions") or "")

    original_prompt = extract_after_header(prompt_instructions, "Original prompt:\n")
    if not original_prompt:
        original_prompt = str(parsed.get("text") or "").strip()

    original_solution = extract_after_header(solution_instructions, "Reference solution:")
    original_tests = extract_after_header(test_instructions, "\nTests:")
    if not original_tests:
        original_tests = extract_after_header(test_instructions, "Tests:\n")

    return {
        "original_prompt": original_prompt,
        "original_solution": original_solution,
        "original_tests": original_tests,
    }


_PROSE_PREFIX_RE = re.compile(
    r"^\s*(?:here(?:'s| is)|below is|the following is|this is|sure[,!:]*)\b",
    re.IGNORECASE,
)


def extract_code_snippet(text: str, language: Optional[str] = None) -> str:
    if not text:
        return ""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    match = CODE_BLOCK_RE.search(normalized)
    if match:
        code = match.group(1).strip()
        # Models often emit `#lang ...` before a fenced body. Keep it.
        before = normalized[: match.start()]
        directive = _LANG_DIRECTIVE_RE.findall(before)
        if (
            directive
            and not _LANG_DIRECTIVE_RE.search(code)
            and (language or "").strip().lower() in {"", "racket"}
        ):
            code = f"{directive[-1]}\n{code}"
        return code
    cleaned = _strip_leading_prose(normalized)
    return _extract_code_region(cleaned, language=language).strip()


def _extract_balanced_json_object(text: str) -> str:
    """Return the first {...} span with balanced braces, respecting strings."""
    start = text.find("{")
    if start < 0:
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


def _relax_json_syntax(blob: str) -> str:
    import re

    softened = blob
    softened = re.sub(r"\bTrue\b", "true", softened)
    softened = re.sub(r"\bFalse\b", "false", softened)
    softened = re.sub(r"\bNone\b", "null", softened)
    softened = re.sub(r",\s*([}\]])", r"\1", softened)
    return softened


def _regex_extract_json_fields(text: str) -> dict:
    """Last-resort field extraction when JSON parsing fails."""
    import json
    import re

    if not (text or "").strip():
        return {}
    blob = text
    result: Dict[str, Any] = {}
    for key in ("approved", "invalid_sampler_action"):
        match = re.search(
            rf'["\']{re.escape(key)}["\']\s*:\s*(true|false|True|False)\b',
            blob,
        )
        if match:
            result[key] = match.group(1).lower() == "true"
    feedback_match = re.search(
        r'["\']feedback["\']\s*:\s*"((?:[^"\\]|\\.)*)"',
        blob,
        re.DOTALL,
    )
    if feedback_match:
        try:
            result["feedback"] = json.loads(f'"{feedback_match.group(1)}"')
        except json.JSONDecodeError:
            result["feedback"] = feedback_match.group(1)
    return result if result else {}


def parse_json_blob(text: str) -> dict:
    """Best-effort extract of a JSON object from an agent response."""
    import ast
    import json
    import re

    raw = (text or "").strip()
    if not raw:
        return {}
    fence = CODE_BLOCK_RE.search(raw)
    if fence:
        raw = fence.group(1).strip()

    def _as_dict(value: object) -> dict:
        return value if isinstance(value, dict) else {}

    def _try_load(blob: str) -> dict:
        if not blob:
            return {}
        for candidate in (blob, _relax_json_syntax(blob)):
            try:
                parsed = _as_dict(json.loads(candidate))
                if parsed:
                    return parsed
            except json.JSONDecodeError:
                pass
        try:
            return _as_dict(ast.literal_eval(blob))
        except (SyntaxError, ValueError):
            pass
        softened = _relax_json_syntax(blob).replace("'", '"')
        try:
            return _as_dict(json.loads(softened))
        except json.JSONDecodeError:
            return {}

    parsed = _try_load(raw)
    if parsed:
        return parsed

    blob = _extract_balanced_json_object(raw)
    if not blob:
        start = raw.find("{")
        end = raw.rfind("}")
        if start >= 0 and end > start:
            blob = raw[start : end + 1]
    parsed = _try_load(blob)
    if parsed:
        return parsed

    return _regex_extract_json_fields(blob or raw)

def _strip_leading_prose(text: str) -> str:
    lines = text.splitlines()
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if _PROSE_PREFIX_RE.match(stripped):
            continue
        return "\n".join(lines[index:]).strip()
    return text.strip()


def merge_with_start_code(
    completion: str,
    *,
    start_code: Optional[str],
    language: Optional[str] = None,
) -> str:
    """Ensure the returned code includes ``start_code`` preamble.

    Many code LLMs emit only the continuation body when the prompt already
    provides the signature; execution needs the full source.
    """
    if not start_code or not str(start_code).strip():
        return completion

    sc_full = str(start_code).replace("\r\n", "\n").replace("\r", "\n")
    sc_full = sc_full.rstrip("\r\n") + "\n"
    sc_compare = sc_full.rstrip()

    comp = (completion or "").replace("\r\n", "\n").replace("\r", "\n")
    comp_stripped = comp.lstrip("\n")
    if not comp_stripped.strip():
        return sc_full

    if sc_compare in comp_stripped:
        idx = comp_stripped.find(sc_compare)
        sliced = comp_stripped[idx:]
        if sliced.startswith(sc_compare):
            remainder = sliced[len(sc_compare) :]
            remainder = remainder.lstrip(" \t")
            if remainder.startswith("\n"):
                remainder = remainder[1:]
            return _dedupe_repeated_preamble(
                sc_full + remainder, start_code=sc_full, language=language
            )
        return sliced.lstrip("\n")

    if comp_stripped.startswith(sc_compare):
        remainder = comp_stripped[len(sc_compare) :]
        remainder = remainder.lstrip(" \t")
        if remainder.startswith("\n"):
            remainder = remainder[1:]
        return _dedupe_repeated_preamble(
            sc_full + remainder, start_code=sc_full, language=language
        )

    if (language or "").strip().lower() == "python":
        comp_stripped = _indent_python_continuation(comp_stripped)
    return _dedupe_repeated_preamble(
        sc_full + comp_stripped, start_code=sc_full, language=language
    )


def _indent_python_continuation(text: str) -> str:
    """Restore body indentation commonly removed by ``str.strip()`` upstream."""
    lines = text.splitlines()
    nonempty = [line for line in lines if line.strip()]
    positive = [len(line) - len(line.lstrip()) for line in nonempty if line[:1].isspace()]
    body_indent = min(positive) if positive else 4
    return "\n".join(
        (" " * body_indent + line) if line.strip() and not line[:1].isspace() else line
        for line in lines
    ) + ("\n" if text.endswith("\n") else "")


def align_to_start_code(
    text: str,
    *,
    start_code: Optional[str],
    language: Optional[str] = None,
) -> str:
    """Rebuild ``text`` so it starts with ``start_code`` and keeps only the body."""
    if not start_code or not str(start_code).strip():
        return text

    sc_full = str(start_code).replace("\r\n", "\n").replace("\r", "\n")
    sc_full = sc_full.rstrip("\r\n") + "\n"
    sc_compare = sc_full.rstrip()
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")

    if sc_compare in normalized:
        idx = normalized.find(sc_compare)
        remainder = normalized[idx + len(sc_compare) :]
        remainder = remainder.lstrip(" \t")
        if remainder.startswith("\n"):
            remainder = remainder[1:]
        return sc_full + remainder

    body = _implementation_body(normalized, language=language)
    if body is None:
        return sc_full + normalized.lstrip("\n")
    return sc_full + body


def _dedupe_repeated_preamble(
    text: str,
    *,
    start_code: str,
    language: Optional[str],
) -> str:
    lang = (language or "").strip().lower()
    if lang not in {"go", "golang"}:
        return text

    func_match = re.search(r"func\s+([A-Za-z_]\w*)\s*\(", start_code)
    if not func_match:
        return text
    func_name = func_match.group(1)
    signature_pattern = re.compile(rf"func\s+{re.escape(func_name)}\s*\(")
    matches = list(signature_pattern.finditer(text))
    if len(matches) <= 1:
        return text

    last_func_start = matches[-1].start()
    package_start = text.rfind("package ", 0, last_func_start)
    if package_start != -1:
        return text[package_start:].lstrip("\n")
    return text[last_func_start:].lstrip("\n")


def _implementation_body(text: str, *, language: Optional[str]) -> Optional[str]:
    lang = (language or "").strip().lower()
    if lang in {"go", "golang"}:
        match = re.search(r"func\s+[A-Za-z_]\w*\s*\(", text)
        if not match:
            return None
        brace_pos = text.find("{", match.start())
        if brace_pos == -1:
            return None
        remainder = text[brace_pos + 1 :]
        remainder = remainder.lstrip(" \t")
        if remainder.startswith("\n"):
            remainder = remainder[1:]
        return remainder
    if lang == "python":
        match = re.search(r"(?m)^\s*(?:async\s+)?def\s+\w+\s*\(", text)
        if not match:
            return None
        line_end = text.find("\n", match.start())
        if line_end == -1:
            return ""
        return text[line_end + 1 :]
    return None


def _extract_code_region(text: str, *, language: Optional[str]) -> str:
    lines = text.splitlines()
    if not lines:
        return text
    lang = (language or "").strip().lower()
    patterns = _LANGUAGE_START_PATTERNS.get(lang, [])
    start = 0
    for i, line in enumerate(lines):
        if any(p.search(line) for p in patterns):
            start = i
            break
    return "\n".join(lines[start:]).strip()


def strip_code_comments(code: str, *, language: Optional[str] = None) -> str:
    """Remove comments from source code while preserving string literals.

    Supports Python (``#``), Go/Java (``//`` and ``/* */``), and Racket
    (``;`` and ``#| |#``). Unknown languages are returned unchanged.
    """
    if not code:
        return ""
    normalized = code.replace("\r\n", "\n").replace("\r", "\n")
    lang = (language or "").strip().lower()
    if lang in {"go", "golang", "java"}:
        cleaned = _strip_c_style_comments(normalized)
    elif lang == "python":
        cleaned = _strip_hash_comments(normalized)
    elif lang == "racket":
        cleaned = _strip_racket_comments(normalized)
    else:
        return normalized
    return _collapse_blank_lines(cleaned)


def _collapse_blank_lines(code: str) -> str:
    lines = code.split("\n")
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if line.strip():
            collapsed.append(line.rstrip())
            blank_run = 0
        else:
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
    return "\n".join(collapsed).strip() + ("\n" if code.endswith("\n") else "")


def _strip_c_style_comments(code: str) -> str:
    """Strip ``//`` and ``/* */`` comments, respecting quotes and raw strings."""
    out: list[str] = []
    i = 0
    n = len(code)
    in_string: Optional[str] = None
    escaped = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_string is not None:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\" and in_string != "`":
                escaped = True
            elif ch == in_string:
                in_string = None
            i += 1
            continue

        if ch in {"'", '"', "`"}:
            in_string = ch
            out.append(ch)
            i += 1
            continue

        if ch == "/" and nxt == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue

        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(i + 2, n)
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _strip_hash_comments(code: str) -> str:
    """Strip Python ``#`` comments, respecting quotes and escapes."""
    out: list[str] = []
    i = 0
    n = len(code)
    in_string: Optional[str] = None
    escaped = False

    while i < n:
        ch = code[i]

        if in_string is not None:
            if len(in_string) == 3 and code.startswith(in_string, i):
                out.append(in_string)
                i += 3
                in_string = None
                continue
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif len(in_string) == 1 and ch == in_string:
                in_string = None
            i += 1
            continue

        if ch in {"'", '"'}:
            if code.startswith(ch * 3, i):
                in_string = ch * 3
                out.append(ch * 3)
                i += 3
                continue
            in_string = ch
            out.append(ch)
            i += 1
            continue

        if ch == "#":
            at_line_start = i == 0 or code[i - 1] == "\n"
            if at_line_start and code.startswith("#!", i):
                while i < n and code[i] != "\n":
                    out.append(code[i])
                    i += 1
                continue
            while i < n and code[i] != "\n":
                i += 1
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def _strip_racket_comments(code: str) -> str:
    """Strip Racket ``;`` line comments and ``#| |#`` block comments."""
    out: list[str] = []
    i = 0
    n = len(code)
    in_string = False
    escaped = False

    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""

        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue

        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue

        if ch == ";" and not (i > 0 and code[i - 1] == "\\"):
            while i < n and code[i] != "\n":
                i += 1
            continue

        if ch == "#" and nxt == "|":
            i += 2
            while i + 1 < n and not (code[i] == "|" and code[i + 1] == "#"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            i = min(i + 2, n)
            continue

        out.append(ch)
        i += 1

    return "".join(out)
