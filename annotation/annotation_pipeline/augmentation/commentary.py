"""Insert comments / docstrings recovered from the raw model output."""

from __future__ import annotations

import random
import re
import textwrap
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .lexer import Token, code_mask, normalize_language, significant, tokenize
from .obfuscation import rename_words
from .spans import AnnotatedCode, Edit, line_indent, line_starts

_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)(?:```|\Z)", re.S)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_SKIP_SENTENCE_RE = re.compile(
    r"^(here\s+is|here's|below\s+is|this\s+is\s+the\s+code|i\s+hope|hope\s+this|let\s+me|sure\b|certainly\b)",
    re.I,
)
LINE_COMMENT_PREFIX = {"python": "#", "go": "//", "d": "//", "racket": ";"}
DOC_PREFIX = {"go": "//", "d": "///", "racket": ";;"}

TEMPLATE_COMMENTS = {
    "loop": [
        "Iterate over the input values.",
        "Walk through every element.",
        "Process the items one by one.",
    ],
    "branch": [
        "Check the current condition.",
        "Handle this case separately.",
        "Decide which branch to take.",
    ],
    "return": [
        "Return the computed result.",
        "Produce the final answer.",
    ],
    "define": [
        "Helper definition used below.",
        "Bind an intermediate value.",
    ],
}
_TEMPLATE_KEYWORDS = {
    "loop": {"for", "while", "foreach", "foreach_reverse", "for/list", "for/fold", "for*/list", "do"},
    "branch": {"if", "elif", "switch", "cond", "when", "unless", "case", "match"},
    "return": {"return"},
    "define": {"define", "let", "let*", "letrec", "var", "auto", "const"},
}


@dataclass
class RawMaterial:
    comments: List[Tuple[str, str, bool]] = field(default_factory=list)  # (anchor_key, text, trailing)
    prose: List[str] = field(default_factory=list)


def sanitize_comment(text: str) -> str:
    # The defect-tag parser treats quotes as string delimiters, so quotes in
    # inserted comments would hide the tags that follow them.
    text = text.replace("\\", "/").replace("'", "\u2019").replace('"', "\u201d")
    text = text.replace("*/", "* /").replace("|#", "| #").replace("\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_raw_material(raw_model_output: str, language: str, rename: Dict[str, str]) -> RawMaterial:
    raw = str(raw_model_output or "").replace("\r\n", "\n")
    material = RawMaterial()
    for block in _FENCE_RE.findall(raw):
        material.comments.extend(_block_comments(block, language, rename))
    prose_text = _FENCE_RE.sub(" ", raw)
    prose_text = re.sub(r"[*_#>]+", " ", prose_text)
    for paragraph in re.split(r"\n\s*\n", prose_text):
        paragraph = " ".join(paragraph.split())
        for sentence in _SENTENCE_SPLIT_RE.split(paragraph):
            sentence = sentence.strip()
            if not (20 <= len(sentence) <= 300) or sentence.endswith(":"):
                continue
            if _SKIP_SENTENCE_RE.match(sentence):
                continue
            if sentence.count("`") % 2 or sentence.count("(") != sentence.count(")"):
                continue
            material.prose.append(sanitize_comment(rename_words(sentence, rename)))
    return material


def _anchor_key(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _comment_body(token: Token, language: str) -> str:
    text = token.text
    if language == "python":
        text = text.lstrip("#")
    elif language == "racket":
        text = text.lstrip(";")
        if text.startswith("#|"):
            text = text[2:-2]
    else:
        if text.startswith("/*"):
            text = text[2:-2]
        else:
            text = text.lstrip("/")
    lines = [line.strip().lstrip("*").strip() for line in text.split("\n")]
    return " ".join(line for line in lines if line)


def _line_code_text(code: str, tokens: List[Token]) -> Dict[int, str]:
    """Map line number -> code text of that line with comments removed."""
    starts = line_starts(code)
    out: Dict[int, List[str]] = {}
    line = 0
    for token in tokens:
        if token.kind in {"comment", "newline"}:
            continue
        while line + 1 < len(starts) and starts[line + 1] <= token.start:
            line += 1
        out.setdefault(line, []).append(code[token.start : token.end])
    return {k: "".join(v) for k, v in out.items()}


def _block_comments(block: str, language: str, rename: Dict[str, str]) -> List[Tuple[str, str, bool]]:
    tokens = tokenize(block, language)
    code_by_line = _line_code_text(block, tokens)
    starts = line_starts(block)
    out: List[Tuple[str, str, bool]] = []
    line_of = lambda pos: max(i for i, s in enumerate(starts) if s <= pos)  # noqa: E731
    for token in tokens:
        if token.kind != "comment":
            continue
        body = sanitize_comment(rename_words(_comment_body(token, language), rename))
        if not body or body.startswith("!") or body.lower().startswith(("lang ", "go:")):
            continue
        line = line_of(token.start)
        trailing = line in code_by_line and block[starts[line] : token.start].strip() != ""
        target = line if trailing else next((l for l in sorted(code_by_line) if l > line), None)
        if target is None:
            continue
        key = _anchor_key(rename_words(code_by_line[target], rename))
        out.append((key, body, trailing))
    return out


def add_commentary(
    ac: AnnotatedCode,
    *,
    language: str,
    raw_model_output: str,
    fn_name: str,
    rename: Dict[str, str],
    rng: random.Random,
) -> Tuple[List[Edit], Dict[str, object]]:
    language = normalize_language(language)
    code = ac.code
    tokens = tokenize(code, language)
    mask = code_mask(code, tokens)
    starts = line_starts(code)
    code_by_line = _line_code_text(code, tokens)
    lines_with_comment = {
        max(i for i, s in enumerate(starts) if s <= t.start) for t in tokens if t.kind == "comment"
    }
    existing_comments = " ".join(t.text for t in tokens if t.kind == "comment")
    prefix = LINE_COMMENT_PREFIX[language]

    inserts: Dict[int, List[str]] = {}

    def line_start_ok(line: int) -> bool:
        pos = starts[line]
        return (pos == 0 or mask[pos - 1]) and ac.insertion_allowed(pos)

    def add_line_comment(line: int, text: str) -> bool:
        if not line_start_ok(line):
            return False
        indent = line_indent(code, starts[line])
        inserts.setdefault(starts[line], []).append(f"{indent}{prefix} {text}\n")
        return True

    def add_trailing_comment(line: int, text: str) -> bool:
        end = starts[line + 1] - 1 if line + 1 < len(starts) else len(code)
        if line in lines_with_comment or end in inserts:
            return False
        if code[starts[line] : end].rstrip().endswith("\\"):
            return False
        if end < len(code) and not mask[end]:
            return False
        if not ac.insertion_allowed(end):
            return False
        inserts.setdefault(end, []).append(f"  {prefix} {text}")
        lines_with_comment.add(line)
        return True

    material = extract_raw_material(raw_model_output, language, rename)
    source = "raw"
    added = 0
    keyed_lines = sorted((line, _anchor_key(text)) for line, text in code_by_line.items())
    cursor = 0
    for key, body, trailing in material.comments:
        if body in existing_comments:
            continue
        for offset in range(cursor, len(keyed_lines)):
            line, line_key = keyed_lines[offset]
            if line_key == key:
                ok = add_trailing_comment(line, body) if trailing else add_line_comment(line, body)
                if ok:
                    added += 1
                    cursor = offset
                break

    doc_added = _add_doc(
        ac, code, tokens, mask, starts, language, fn_name, material.prose, inserts
    )

    if not added and not doc_added:
        source = "template"
        candidates = []
        for line, text in code_by_line.items():
            first = re.match(r"[\s(\[{}]*([\w*/!?<>=-]+)", text)
            word = first.group(1) if first else ""
            for category, words in _TEMPLATE_KEYWORDS.items():
                if word in words:
                    candidates.append((line, category))
                    break
        rng.shuffle(candidates)
        for line, category in candidates[:3]:
            if add_line_comment(line, rng.choice(TEMPLATE_COMMENTS[category])):
                added += 1

    edits = [Edit(pos, pos, "".join(texts)) for pos, texts in sorted(inserts.items())]
    info = {"comments": added, "docstring": doc_added, "source": source}
    return edits, info


def _wrap(text: str, width: int = 72) -> List[str]:
    return textwrap.wrap(text, width=width) or [text]


def _add_doc(
    ac: AnnotatedCode,
    code: str,
    tokens: List[Token],
    mask: List[bool],
    starts: List[int],
    language: str,
    fn_name: str,
    prose: List[str],
    inserts: Dict[int, List[str]],
) -> bool:
    if not prose:
        return False
    text = " ".join(prose[:3])
    sig = significant(tokens)
    line_of = lambda pos: max(i for i, s in enumerate(starts) if s <= pos)  # noqa: E731

    if language == "python":
        for index, token in enumerate(sig):
            if token.text != "def" or index + 1 >= len(sig):
                continue
            if fn_name and sig[index + 1].text != fn_name:
                continue
            depth = 0
            colon = None
            for j in range(index + 2, len(sig)):
                t = sig[j]
                if t.text in "([{" and t.kind == "op":
                    depth += 1
                elif t.text in ")]}" and t.kind == "op":
                    depth -= 1
                elif t.text == ":" and depth == 0:
                    colon = j
                    break
            if colon is None or colon + 1 >= len(sig):
                return False
            body_first = sig[colon + 1]
            if line_of(body_first.start) == line_of(sig[colon].start) or body_first.kind == "string":
                return False
            body_line = line_of(body_first.start)
            pos = starts[body_line]
            if not (mask[pos - 1] and ac.insertion_allowed(pos)):
                return False
            indent = line_indent(code, pos)
            if len(indent) <= len(line_indent(code, starts[line_of(token.start)])):
                return False
            text = text.replace('"""', "").rstrip('"')
            wrapped = _wrap(text)
            if len(wrapped) == 1:
                doc = f'{indent}"""{wrapped[0]}"""\n'
            else:
                doc = f'{indent}"""{wrapped[0]}\n' + "".join(
                    f"{indent}{line}\n" for line in wrapped[1:]
                ) + f'{indent}"""\n'
            inserts.setdefault(pos, []).insert(0, doc)
            return True
        return False

    anchor: Optional[Token] = None
    for index, token in enumerate(sig):
        nxt = sig[index + 1] if index + 1 < len(sig) else None
        if language == "go" and token.text == "func" and nxt is not None and nxt.text == fn_name:
            anchor = token
        elif language == "d" and token.text == fn_name and nxt is not None and nxt.text == "(" and index > 0:
            anchor = sig[index - 1]
        elif language == "racket" and token.text in {"define", "define/contract"} and index >= 1:
            if nxt is not None and nxt.text == "(" and index + 2 < len(sig) and sig[index + 2].text == fn_name:
                anchor = sig[index - 1]
        if anchor is not None:
            break
    if anchor is None:
        return False
    line = line_of(anchor.start)
    pos = starts[line]
    if not ((pos == 0 or mask[pos - 1]) and ac.insertion_allowed(pos)):
        return False
    indent = line_indent(code, pos)
    prefix = DOC_PREFIX[language]
    doc = "".join(f"{indent}{prefix} {chunk}\n" for chunk in _wrap(text))
    inserts.setdefault(pos, []).insert(0, doc)
    return True
