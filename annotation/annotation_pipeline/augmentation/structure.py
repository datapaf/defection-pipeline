"""Bracket / brace structure shared by the obfuscation and junk stages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .lexer import Token

D_AGGREGATE_KEYWORDS = {"struct", "class", "union", "interface", "enum", "template"}
D_BLOCK_HEAD_END = {
    ")", "else", "do", "try", "finally", "body", "in", "out", "unittest", "debug", "scope",
}
GO_BLOCK_HEAD_START = {"if", "for", "func", "else", "go", "defer"}

_OPEN = {"(": ")", "[": "]", "{": "}"}
_CLOSE = {")": "(", "]": "[", "}": "{"}


@dataclass
class BraceInfo:
    """Per-token bracket context for brace languages (Go, D)."""

    # kind of every "{" token, by token index: block | agg | switch | literal
    brace_kind: Dict[int, str] = field(default_factory=dict)
    # stack of open bracket kinds *before* each token (by token index);
    # parens/brackets appear as "(" / "["
    stack_before: List[List[str]] = field(default_factory=list)
    # index of matching close token for every open token
    match: Dict[int, int] = field(default_factory=dict)


def analyze_braces(tokens: List[Token], language: str) -> BraceInfo:
    """``tokens`` must include newline tokens; comments are ignored."""
    info = BraceInfo()
    stack: List[tuple[str, int]] = []
    head: List[Token] = []
    for index, token in enumerate(tokens):
        info.stack_before.append([kind for kind, _ in stack])
        if token.kind == "comment":
            continue
        if token.kind == "newline":
            if language == "go" and not any(kind in {"(", "["} for kind, _ in stack[-1:]):
                head = []
            continue
        text = token.text if token.kind == "op" else None
        if text in {"(", "["}:
            stack.append((text, index))
            head.append(token)
            continue
        if text == "{":
            kind = _classify_brace(head, language)
            info.brace_kind[index] = kind
            stack.append((kind, index))
            head = []
            continue
        if text in {")", "]", "}"}:
            want = _CLOSE[text]
            for pos in range(len(stack) - 1, -1, -1):
                kind, open_index = stack[pos]
                is_brace = kind not in {"(", "["}
                if (want == "{" and is_brace) or kind == want:
                    info.match[open_index] = index
                    del stack[pos:]
                    break
            if text == "}":
                head = []
            else:
                head.append(token)
            continue
        if text == ";" and not any(kind in {"(", "["} for kind, _ in stack[-1:]):
            if language == "d":
                head = []
                continue
        head.append(token)
    return info


def _classify_brace(head: List[Token], language: str) -> str:
    words = [t.text for t in head]
    if language == "go":
        first = words[0] if words else ""
        if first in {"switch", "select"}:
            return "switch"
        if words and words[-1] in {"struct", "interface"}:
            return "agg"
        if first in GO_BLOCK_HEAD_START or "func" in words or not words:
            return "block"
        return "literal"
    if any(word in D_AGGREGATE_KEYWORDS for word in words) and "=" not in words:
        return "agg"
    if "switch" in words:
        return "switch"
    if not words or words[-1] in D_BLOCK_HEAD_END:
        return "block"
    return "literal"


def matching_close(tokens: List[Token], open_index: int) -> Optional[int]:
    open_text = tokens[open_index].text
    close_text = _OPEN.get(open_text)
    if close_text is None:
        return None
    depth = 0
    for index in range(open_index, len(tokens)):
        token = tokens[index]
        if token.kind != "op":
            continue
        if token.text == open_text:
            depth += 1
        elif token.text == close_text:
            depth -= 1
            if depth == 0:
                return index
    return None
