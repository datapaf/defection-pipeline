"""Small, forgiving lexers for the target languages.

They only need to tell identifiers apart from strings/comments and to track
bracket structure; they must never raise on malformed (defective) samples.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

SUPPORTED_LANGUAGES = ("python", "go", "d", "racket")

_C_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_NUMBER_RE = re.compile(r"[0-9][0-9A-Za-z_.]*")
_RACKET_DELIMS = set("()[]{}\",'`;")
_RACKET_NUMBER_RE = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?(/\d+)?")

_C_OPERATORS = sorted(
    [
        ":=", "==", "!=", "<=", ">=", "&&", "||", "++", "--", "+=", "-=", "*=",
        "/=", "%=", "&=", "|=", "^=", "<<", ">>", "=>", "->", "..", "...", "**",
        "//", "<-", "::",
    ],
    key=len,
    reverse=True,
)


@dataclass(frozen=True)
class Token:
    kind: str  # ident | number | string | comment | op | newline
    text: str
    start: int
    end: int


def normalize_language(language: str) -> str:
    key = str(language or "").strip().lower()
    aliases = {"py": "python", "python3": "python", "golang": "go", "rkt": "racket", "dlang": "d"}
    return aliases.get(key, key)


def tokenize(code: str, language: str) -> List[Token]:
    language = normalize_language(language)
    if language == "racket":
        return _tokenize_racket(code)
    if language == "python":
        return _tokenize_c_like(code, language="python")
    return _tokenize_c_like(code, language=language)


def code_mask(code: str, tokens: List[Token]) -> List[bool]:
    """True for characters that are plain code (not inside a string/comment)."""
    mask = [True] * len(code)
    for token in tokens:
        if token.kind in {"string", "comment"}:
            for pos in range(token.start, token.end):
                mask[pos] = False
    return mask


def significant(tokens: List[Token]) -> List[Token]:
    return [t for t in tokens if t.kind not in {"comment", "newline"}]


def _tokenize_c_like(code: str, *, language: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "\n":
            tokens.append(Token("newline", ch, i, i + 1))
            i += 1
            continue
        if ch in " \t\r\f\v":
            i += 1
            continue
        if language == "python" and ch == "#":
            end = _line_end(code, i)
            tokens.append(Token("comment", code[i:end], i, end))
            i = end
            continue
        if language in {"go", "d"} and code.startswith("//", i):
            end = _line_end(code, i)
            tokens.append(Token("comment", code[i:end], i, end))
            i = end
            continue
        if language in {"go", "d"} and code.startswith("/*", i):
            end = code.find("*/", i + 2)
            end = n if end < 0 else end + 2
            tokens.append(Token("comment", code[i:end], i, end))
            i = end
            continue
        if language == "d" and code.startswith("/+", i):
            end = _nested_comment_end(code, i, "/+", "+/")
            tokens.append(Token("comment", code[i:end], i, end))
            i = end
            continue

        string_end, fstring = _string_at(code, i, language)
        if string_end is not None:
            tokens.append(Token("string", code[i:string_end], i, string_end))
            if fstring:
                tokens.extend(_fstring_expression_tokens(code, i, string_end))
            i = string_end
            continue

        if ch.isdigit():
            match = _NUMBER_RE.match(code, i)
            end = match.end() if match else i + 1
            if language == "d" and ".." in code[i:end]:
                end = i + code[i:end].index("..")
            tokens.append(Token("number", code[i:end], i, end))
            i = end
            continue
        if ch.isalpha() or ch == "_":
            match = _C_IDENT_RE.match(code, i)
            end = match.end() if match else i + 1
            while end < n and (code[end].isalnum() or code[end] == "_"):
                end += 1
            tokens.append(Token("ident", code[i:end], i, end))
            i = end
            continue
        for op in _C_OPERATORS:
            if code.startswith(op, i):
                if op == "//" and language != "python":
                    continue
                tokens.append(Token("op", op, i, i + len(op)))
                i += len(op)
                break
        else:
            tokens.append(Token("op", ch, i, i + 1))
            i += 1
    return tokens


def _line_end(code: str, start: int) -> int:
    end = code.find("\n", start)
    return len(code) if end < 0 else end


def _nested_comment_end(code: str, start: int, open_: str, close: str) -> int:
    depth = 0
    i = start
    n = len(code)
    while i < n:
        if code.startswith(open_, i):
            depth += 1
            i += len(open_)
            continue
        if code.startswith(close, i):
            depth -= 1
            i += len(close)
            if depth == 0:
                return i
            continue
        i += 1
    return n


def _quoted_end(code: str, start: int, quote: str, *, escapes: bool, multiline: bool) -> int:
    i = start
    n = len(code)
    while i < n:
        if escapes and code[i] == "\\":
            i += 2
            continue
        if code.startswith(quote, i):
            return i + len(quote)
        if not multiline and code[i] == "\n":
            return i
        i += 1
    return n


def _string_at(code: str, i: int, language: str) -> tuple[Optional[int], bool]:
    """Return (end, is_python_fstring) if a string/char literal starts at ``i``."""
    ch = code[i]
    if language == "python":
        match = re.match(r"([rRbBuUfF]{0,2})('''|\"\"\"|'|\")", code[i : i + 5])
        if not match:
            return None, False
        prefix, quote = match.group(1), match.group(2)
        if prefix and i > 0 and (code[i - 1].isalnum() or code[i - 1] == "_"):
            return None, False
        body_start = i + len(prefix) + len(quote)
        end = _quoted_end(code, body_start, quote, escapes=True, multiline=len(quote) == 3)
        return end, "f" in prefix.lower()
    if language == "go":
        if ch == "`":
            return _quoted_end(code, i + 1, "`", escapes=False, multiline=True), False
        if ch in {'"', "'"}:
            return _quoted_end(code, i + 1, ch, escapes=True, multiline=False), False
        return None, False
    if language == "d":
        if ch == "`":
            return _quoted_end(code, i + 1, "`", escapes=False, multiline=True), False
        if ch in {"r", "q", "x"} and code.startswith('"', i + 1):
            if i > 0 and (code[i - 1].isalnum() or code[i - 1] == "_"):
                return None, False
            end = _quoted_end(code, i + 2, '"', escapes=ch == "x", multiline=True)
            return _d_string_suffix(code, end), False
        if ch == '"':
            end = _quoted_end(code, i + 1, '"', escapes=True, multiline=True)
            return _d_string_suffix(code, end), False
        if ch == "'":
            return _quoted_end(code, i + 1, "'", escapes=True, multiline=False), False
        return None, False
    return None, False


def _d_string_suffix(code: str, end: int) -> int:
    if end < len(code) and code[end] in "cwd" and not (
        end + 1 < len(code) and (code[end + 1].isalnum() or code[end + 1] == "_")
    ):
        return end + 1
    return end


def _fstring_expression_tokens(code: str, start: int, end: int) -> List[Token]:
    """Lex the ``{...}`` replacement fields of a Python f-string."""
    out: List[Token] = []
    i = start
    while i < end and code[i] not in "'\"":
        i += 1
    i += 1
    while i < end:
        if code.startswith("{{", i):
            i += 2
            continue
        if code[i] == "{":
            depth = 1
            j = i + 1
            while j < end and depth:
                if code[j] == "{":
                    depth += 1
                elif code[j] == "}":
                    depth -= 1
                j += 1
            inner_end = j - 1
            k = i + 1
            bracket = 0
            stop = inner_end
            while k < inner_end:
                c = code[k]
                if c in "([{":
                    bracket += 1
                elif c in ")]}":
                    bracket -= 1
                elif bracket == 0 and (c == "!" and code[k + 1 : k + 2] != "=" or c == ":"):
                    stop = k
                    break
                elif c in "'\"":
                    break
                k += 1
            for token in _tokenize_c_like(code[i + 1 : stop], language="python"):
                if token.kind in {"ident", "op", "number"}:
                    out.append(
                        Token(token.kind, token.text, token.start + i + 1, token.end + i + 1)
                    )
            i = j
            continue
        i += 1
    return out


def _tokenize_racket(code: str) -> List[Token]:
    tokens: List[Token] = []
    i = 0
    n = len(code)
    while i < n:
        ch = code[i]
        if ch == "\n":
            tokens.append(Token("newline", ch, i, i + 1))
            i += 1
            continue
        if ch.isspace():
            i += 1
            continue
        if ch == ";":
            end = _line_end(code, i)
            tokens.append(Token("comment", code[i:end], i, end))
            i = end
            continue
        if code.startswith("#|", i):
            end = _nested_comment_end(code, i, "#|", "|#")
            tokens.append(Token("comment", code[i:end], i, end))
            i = end
            continue
        if ch == '"':
            end = _quoted_end(code, i + 1, '"', escapes=True, multiline=True)
            tokens.append(Token("string", code[i:end], i, end))
            i = end
            continue
        if code.startswith("#\\", i):
            j = i + 3
            while j < n and code[j].isalnum():
                j += 1
            end = min(max(j, i + 3), n)
            tokens.append(Token("string", code[i:end], i, end))
            i = end
            continue
        if ch in "()[]{}'`":
            tokens.append(Token("op", ch, i, i + 1))
            i += 1
            continue
        if ch == ",":
            end = i + 2 if code.startswith(",@", i) else i + 1
            tokens.append(Token("op", code[i:end], i, end))
            i = end
            continue
        j = i
        while j < n and not code[j].isspace() and code[j] not in _RACKET_DELIMS:
            if code[j] == "|":
                close = code.find("|", j + 1)
                j = n if close < 0 else close + 1
                continue
            j += 1
        if j == i:
            j = i + 1
        text = code[i:j]
        if text.startswith("#"):
            kind = "op"
        elif _RACKET_NUMBER_RE.fullmatch(text):
            kind = "number"
        else:
            kind = "ident"
        tokens.append(Token(kind, text, i, j))
        i = j
    return tokens
