"""Rename user-declared identifiers to random letter sequences.

Only names *declared in the sample itself* are renamed; library names, struct
fields / methods (reachable through ``.``) and the task entry point stay intact,
so the obfuscated code keeps its behaviour and its defect labels.
"""

from __future__ import annotations

import ast
import builtins
import keyword
import random
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set

from .lexer import Token, normalize_language, significant, tokenize
from .spans import Edit
from .structure import analyze_braces, matching_close

PYTHON_RESERVED = set(keyword.kwlist) | set(getattr(keyword, "softkwlist", [])) | set(dir(builtins))
PYTHON_RESERVED |= {"self", "cls", "_"}

GO_RESERVED = {
    "break", "case", "chan", "const", "continue", "default", "defer", "else",
    "fallthrough", "for", "func", "go", "goto", "if", "import", "interface", "map",
    "package", "range", "return", "select", "struct", "switch", "type", "var",
    "append", "cap", "clear", "close", "complex", "copy", "delete", "imag", "len",
    "make", "max", "min", "new", "panic", "print", "println", "real", "recover",
    "any", "bool", "byte", "comparable", "complex64", "complex128", "error",
    "float32", "float64", "int", "int8", "int16", "int32", "int64", "rune",
    "string", "uint", "uint8", "uint16", "uint32", "uint64", "uintptr", "true",
    "false", "nil", "iota", "main", "init", "_",
}

D_KEYWORDS = {
    "abstract", "alias", "align", "asm", "assert", "auto", "body", "bool", "break",
    "byte", "case", "cast", "catch", "cdouble", "cent", "cfloat", "char", "class",
    "const", "continue", "creal", "dchar", "debug", "default", "delegate", "delete",
    "deprecated", "do", "double", "else", "enum", "export", "extern", "false",
    "final", "finally", "float", "for", "foreach", "foreach_reverse", "function",
    "goto", "idouble", "if", "ifloat", "immutable", "import", "in", "inout", "int",
    "interface", "invariant", "ireal", "is", "lazy", "long", "macro", "mixin",
    "module", "new", "nothrow", "null", "out", "override", "package", "pragma",
    "private", "protected", "public", "pure", "real", "ref", "return", "scope",
    "shared", "short", "static", "struct", "super", "switch", "synchronized",
    "template", "this", "throw", "true", "try", "typeid", "typeof", "ubyte",
    "ucent", "uint", "ulong", "union", "unittest", "ushort", "version", "void",
    "wchar", "while", "with", "__traits", "__gshared",
}
D_TYPE_PREV = {
    "int", "long", "short", "byte", "ubyte", "ushort", "uint", "ulong", "float",
    "double", "real", "bool", "char", "wchar", "dchar", "void", "auto", "const",
    "immutable", "shared", "ref", "scope", "lazy", "enum", "alias", "static",
    "final", "inout", "out", "in",
}
D_RESERVED = D_KEYWORDS | {
    "string", "wstring", "dstring", "size_t", "ptrdiff_t", "Object", "Exception",
    "main", "std", "core", "object", "_",
}

RACKET_RESERVED = {
    "define", "lambda", "λ", "let", "let*", "letrec", "if", "cond", "else", "when",
    "unless", "and", "or", "not", "begin", "set!", "quote", "list", "cons", "car",
    "cdr", "first", "rest", "second", "third", "last", "empty", "null", "length",
    "append", "reverse", "map", "filter", "foldl", "foldr", "apply", "sort",
    "member", "assoc", "range", "string", "string-length", "substring", "number",
    "max", "min", "abs", "sum", "add1", "sub1", "zero?", "even?", "odd?", "equal?",
    "eq?", "eqv?", "values", "void", "vector", "hash", "error", "exn", "struct",
    "provide", "require", "module", "module+", "for", "in-range", "in-list",
    "string-append", "number->string", "string->number", "display", "displayln",
    "printf", "format", "char", "string-ref", "list-ref", "take", "drop",
    "remove", "count", "index-of", "exact", "inexact", "round", "floor", "ceiling",
    "quotient", "remainder", "modulo", "expt", "sqrt", "true", "false", "identity",
    "set", "hash-ref", "hash-set!", "hash-set", "vector-ref", "vector-set!",
    "string-split", "string-join", "list->string", "string->list", "char->integer",
    "integer->char", "match", "define-values", "case", "do", "_",
}
RACKET_LET_FORMS = {
    "let", "let*", "letrec", "letrec*", "let-values", "let*-values", "letrec-values",
}
RACKET_DEFINE_FORMS = {"define", "define/contract", "define/public", "define/private"}
RACKET_LAMBDA_FORMS = {"lambda", "λ", "case-lambda"}

_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


@dataclass
class RenamePlan:
    language: str
    mapping: Dict[str, str]
    ufcs_names: Set[str]
    python_params: Set[str]


def plan_renames(
    code: str,
    language: str,
    *,
    protected: Iterable[str],
    rng: random.Random,
    extra_texts: Sequence[str] = (),
) -> RenamePlan:
    language = normalize_language(language)
    tokens = tokenize(code, language)
    protected_set = set(protected)
    declared: List[str] = []
    ufcs: Set[str] = set()
    params: Set[str] = set()
    if language == "python":
        declared, guarded, params = _python_declared(code, tokens)
        protected_set |= guarded | PYTHON_RESERVED
        protected_set |= {name for name in declared if name.startswith("__")}
    elif language == "go":
        declared, guarded = _go_declared(tokens)
        protected_set |= guarded | GO_RESERVED
    elif language == "d":
        declared, guarded, ufcs = _d_declared(tokens)
        protected_set |= guarded | D_RESERVED
    elif language == "racket":
        declared, guarded = _racket_declared(tokens)
        protected_set |= guarded | RACKET_RESERVED

    existing = {t.text for t in tokens if t.kind == "ident"}
    for text in extra_texts:
        existing |= {t.text for t in tokenize(text, language) if t.kind == "ident"}
    reserved_targets = existing | protected_set | _reserved_for(language)

    mapping: Dict[str, str] = {}
    for name in declared:
        if name in mapping or name in protected_set:
            continue
        mapping[name] = _fresh_name(rng, reserved_targets)
        reserved_targets.add(mapping[name])
    return RenamePlan(
        language=language,
        mapping=mapping,
        ufcs_names={n for n in ufcs if n in mapping},
        python_params=params,
    )


def rename_edits(code: str, plan: RenamePlan) -> List[Edit]:
    if not plan.mapping:
        return []
    tokens = tokenize(code, plan.language)
    sig = significant(tokens)
    quoted = _racket_quoted_indices(sig) if plan.language == "racket" else set()
    paren_kinds: List[str] = []
    edits: List[Edit] = []
    for index, token in enumerate(sig):
        prev = sig[index - 1] if index > 0 else None
        nxt = sig[index + 1] if index + 1 < len(sig) else None
        if plan.language == "python" and token.kind == "op":
            if token.text == "(":
                is_def = index >= 2 and sig[index - 2].text == "def"
                paren_kinds.append("def" if is_def else "call")
            elif token.text == ")" and paren_kinds:
                paren_kinds.pop()
            continue
        if token.kind != "ident" or token.text not in plan.mapping:
            continue
        if index in quoted:
            continue
        if prev is not None and prev.kind == "op" and prev.text == "." and plan.language != "racket":
            if token.text not in plan.ufcs_names:
                continue
        if plan.language == "python" and nxt is not None and nxt.text == "=" and paren_kinds:
            if paren_kinds[-1] == "call" and token.text not in plan.python_params:
                continue
        if plan.language == "go" and nxt is not None and nxt.text == ":" and prev is not None:
            if prev.text in {"{", ","}:
                continue
        edits.append(Edit(token.start, token.end, plan.mapping[token.text]))
    return edits


def rename_code(code: str, plan: RenamePlan) -> str:
    edits = rename_edits(code, plan)
    out: List[str] = []
    cursor = 0
    for edit in edits:
        out.append(code[cursor : edit.start])
        out.append(edit.text)
        cursor = edit.end
    out.append(code[cursor:])
    return "".join(out)


def rename_words(text: str, mapping: Dict[str, str]) -> str:
    """Rename whole-word mentions in prose (comments, explanations)."""
    if not mapping or not text:
        return text
    pattern = re.compile(
        r"(?<![\w\-?!])(" + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True)) + r")(?![\w\-?!])"
    )
    return pattern.sub(lambda m: mapping[m.group(1)], text)


def _reserved_for(language: str) -> Set[str]:
    return {
        "python": PYTHON_RESERVED,
        "go": GO_RESERVED,
        "d": D_RESERVED,
        "racket": RACKET_RESERVED,
    }.get(language, set())


def _fresh_name(rng: random.Random, taken: Set[str]) -> str:
    for attempt in range(1000):
        length = rng.randint(2, 4) + attempt // 200
        name = "".join(rng.choice(_ALPHABET) for _ in range(length))
        if name not in taken:
            return name
    raise RuntimeError("could not generate a fresh identifier")


# --------------------------------------------------------------------- python


def _python_declared(code: str, tokens: List[Token]) -> tuple[List[str], Set[str], Set[str]]:
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return _python_declared_fallback(code, tokens)

    declared: List[str] = []
    guarded: Set[str] = set()
    params: Set[str] = set()

    def add(name: Optional[str]) -> None:
        if name:
            declared.append(name)

    def visit(node: ast.AST, in_class: bool) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            (guarded.add if in_class else declared.append)(node.name)
            arguments = node.args
            for arg in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]:
                add(arg.arg)
                params.add(arg.arg)
            for arg in (arguments.vararg, arguments.kwarg):
                if arg is not None:
                    add(arg.arg)
            for child in ast.iter_child_nodes(node):
                visit(child, False)
            return
        if isinstance(node, ast.ClassDef):
            (guarded.add if in_class else declared.append)(node.name)
            for child in node.body:
                visit(child, True)
            for child in [*node.bases, *node.keywords, *node.decorator_list]:
                visit(child, False)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            (guarded.add if in_class else declared.append)(node.id)
        elif isinstance(node, ast.Lambda):
            for arg in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                add(arg.arg)
            for arg in (node.args.vararg, node.args.kwarg):
                if arg is not None:
                    add(arg.arg)
        elif isinstance(node, ast.ExceptHandler):
            add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.asname:
                    add(alias.asname)
                guarded.add(alias.name.split(".")[0])
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            declared.extend(node.names)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)):
            add(node.name)
        elif isinstance(node, ast.MatchMapping):
            add(node.rest)
        for child in ast.iter_child_nodes(node):
            visit(child, in_class)

    visit(tree, False)
    return declared, guarded, params


_PY_DEF_RE = re.compile(r"\b(?:def|class)\s+([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?")
_PY_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*(?:[+\-*/%|&^]|//|\*\*)?=(?!=)", re.M)
_PY_FOR_RE = re.compile(r"\bfor\s+\(?\s*([A-Za-z_]\w*(?:\s*,\s*[A-Za-z_]\w*)*)\s*\)?\s+in\b")
_PY_LAMBDA_RE = re.compile(r"\blambda\s+([^:]*):")
_PY_AS_RE = re.compile(r"\bas\s+([A-Za-z_]\w*)")
_PY_IMPORT_RE = re.compile(r"^\s*(?:from\s+\S+\s+)?import\s+(.+)$", re.M)


def _python_declared_fallback(code: str, tokens: List[Token]) -> tuple[List[str], Set[str], Set[str]]:
    masked = _mask_non_code(code, tokens)
    declared: List[str] = []
    params: Set[str] = set()
    guarded: Set[str] = set()
    for match in _PY_DEF_RE.finditer(masked):
        line_indent = len(masked[: match.start()].rsplit("\n", 1)[-1])
        if line_indent and "class " in masked:
            guarded.add(match.group(1))
        else:
            declared.append(match.group(1))
        for part in (match.group(2) or "").split(","):
            name = re.match(r"\s*\**\s*([A-Za-z_]\w*)", part)
            if name:
                declared.append(name.group(1))
                params.add(name.group(1))
    for regex in (_PY_ASSIGN_RE, _PY_FOR_RE):
        for match in regex.finditer(masked):
            declared.extend(n.strip() for n in match.group(1).split(","))
    for match in _PY_LAMBDA_RE.finditer(masked):
        declared.extend(re.findall(r"[A-Za-z_]\w*", match.group(1).split("=")[0]))
    for match in _PY_AS_RE.finditer(masked):
        declared.append(match.group(1))
    for match in _PY_IMPORT_RE.finditer(masked):
        guarded |= set(re.findall(r"[A-Za-z_]\w*", match.group(1).split(" as ")[0]))
    return declared, guarded, params


def _mask_non_code(code: str, tokens: List[Token]) -> str:
    chars = list(code)
    for token in tokens:
        if token.kind in {"string", "comment"}:
            for pos in range(token.start, token.end):
                if chars[pos] != "\n":
                    chars[pos] = " "
    return "".join(chars)


# ------------------------------------------------------------------------- go


def _go_param_names(sig: List[Token], open_index: int) -> tuple[List[str], int]:
    close = matching_close(sig, open_index)
    if close is None:
        return [], len(sig)
    groups: List[List[Token]] = [[]]
    depth = 0
    for token in sig[open_index + 1 : close]:
        if token.text in {"(", "[", "{"}:
            depth += 1
        elif token.text in {")", "]", "}"}:
            depth -= 1
        if depth == 0 and token.text == ",":
            groups.append([])
            continue
        groups[-1].append(token)
    named = any(
        len(group) >= 2 and group[0].kind == "ident" and group[1].text != "."
        for group in groups
    )
    names = [g[0].text for g in groups if named and g and g[0].kind == "ident"]
    return names, close + 1


def _go_declared(tokens: List[Token]) -> tuple[List[str], Set[str]]:
    sig = significant(tokens)
    declared: List[str] = []
    guarded: Set[str] = set()
    for index, token in enumerate(sig):
        if token.kind == "string" and index > 0:
            prev_text = sig[index - 1].text
            path = token.text.strip('"`')
            if prev_text in {"import", "(", ")"} or sig[index - 1].kind in {"ident", "string"}:
                guarded.add(path.rsplit("/", 1)[-1])
                if sig[index - 1].kind == "ident" and sig[index - 1].text != "import":
                    guarded.add(sig[index - 1].text)
        if token.kind == "ident" and index > 0 and sig[index - 1].text == ".":
            guarded.add(token.text)
        if token.text == "func" and token.kind == "ident":
            j = index + 1
            is_method = False
            if j < len(sig) and sig[j].text == "(":
                names, j = _go_param_names(sig, j)
                declared.extend(names)
                is_method = True
            if j < len(sig) and sig[j].kind == "ident":
                (guarded.add if is_method else declared.append)(sig[j].text)
                j += 1
            if j < len(sig) and sig[j].text == "[":
                close = matching_close(sig, j)
                j = (close + 1) if close is not None else j
            if j < len(sig) and sig[j].text == "(":
                names, j = _go_param_names(sig, j)
                declared.extend(names)
            if j < len(sig) and sig[j].text == "(":
                names, _ = _go_param_names(sig, j)
                declared.extend(names)
        elif token.text == ":=":
            k = index - 1
            while k >= 0 and sig[k].kind == "ident":
                declared.append(sig[k].text)
                if k >= 1 and sig[k - 1].text == ",":
                    k -= 2
                else:
                    break
        elif token.text in {"var", "const"} and token.kind == "ident":
            j = index + 1
            if j < len(sig) and sig[j].text == "(":
                close = matching_close(sig, j) or len(sig)
                declared.extend(_go_group_spec_names(tokens, sig[j], sig[close] if close < len(sig) else None))
            else:
                while j < len(sig) and sig[j].kind == "ident":
                    declared.append(sig[j].text)
                    if j + 1 < len(sig) and sig[j + 1].text == ",":
                        j += 2
                    else:
                        break
        elif token.text == "type" and token.kind == "ident":
            if index + 1 < len(sig) and sig[index + 1].kind == "ident":
                declared.append(sig[index + 1].text)
    guarded |= _go_struct_fields(tokens)
    return declared, guarded


def _go_group_spec_names(tokens: List[Token], open_tok: Token, close_tok: Optional[Token]) -> List[str]:
    names: List[str] = []
    end = close_tok.start if close_tok else (tokens[-1].end if tokens else 0)
    at_spec_start = True
    expect_more = False
    for token in tokens:
        if token.start <= open_tok.start or token.start >= end:
            continue
        if token.kind == "comment":
            continue
        if token.kind == "newline" or token.text == ";":
            at_spec_start = True
            continue
        if at_spec_start or expect_more:
            if token.kind == "ident":
                names.append(token.text)
                expect_more = False
                at_spec_start = False
                continue
        if token.text == "," and names and not at_spec_start:
            expect_more = True
            continue
        at_spec_start = False
        expect_more = False
    return names


def _go_struct_fields(tokens: List[Token]) -> Set[str]:
    info = analyze_braces(tokens, "go")
    fields: Set[str] = set()
    prev: Optional[Token] = None
    for index, token in enumerate(tokens):
        if token.kind == "comment":
            continue
        stack = info.stack_before[index]
        if token.kind == "ident" and stack and stack[-1] == "agg":
            if prev is None or prev.kind == "newline" or prev.text in {"{", ",", ";"}:
                fields.add(token.text)
        prev = token
    return fields


# -------------------------------------------------------------------------- d


def _d_declared(tokens: List[Token]) -> tuple[List[str], Set[str], Set[str]]:
    info = analyze_braces(tokens, "d")
    full_index = {id(t): i for i, t in enumerate(tokens)}
    sig = significant(tokens)
    declared: List[str] = []
    guarded: Set[str] = set()
    functions: Set[str] = set()

    in_import = False
    for index, token in enumerate(sig):
        if token.text == "import" and token.kind == "ident":
            in_import = True
        elif token.text == ";":
            in_import = False
        if in_import and token.kind == "ident":
            guarded.add(token.text)
            continue
        if token.kind != "ident" or token.text in D_KEYWORDS:
            if token.text == ")" and index + 1 < len(sig) and sig[index + 1].text == "=>":
                declared.extend(_d_paren_vars(sig, index))
            continue
        prev = sig[index - 1] if index > 0 else None
        nxt = sig[index + 1] if index + 1 < len(sig) else None
        if prev is not None and prev.text == ".":
            continue
        in_aggregate = "agg" in info.stack_before[full_index[id(token)]]
        is_decl = False
        if prev is not None and nxt is not None:
            prev_ok = (prev.kind == "ident" and (prev.text in D_TYPE_PREV or prev.text not in D_KEYWORDS)) or prev.text == "]"
            if prev_ok and nxt.text in {"=", ";", ",", ")", "("}:
                is_decl = True
            if nxt.text == "=>" and prev.text in {"(", ",", "!"}:
                is_decl = True
        if not is_decl:
            continue
        if in_aggregate:
            guarded.add(token.text)
        else:
            declared.append(token.text)
            if nxt is not None and nxt.text == "(":
                depth = sum(1 for kind in info.stack_before[full_index[id(token)]] if kind != "(" and kind != "[")
                if depth == 0:
                    functions.add(token.text)

    for index, token in enumerate(sig):
        if token.text in {"foreach", "foreach_reverse"} and index + 1 < len(sig) and sig[index + 1].text == "(":
            close = matching_close(sig, index + 1) or len(sig)
            part: List[Token] = []
            for inner in sig[index + 2 : close]:
                if inner.text == ";":
                    break
                if inner.text == ",":
                    declared.extend(t.text for t in part[-1:] if t.kind == "ident")
                    part = []
                    continue
                part.append(inner)
            declared.extend(t.text for t in part[-1:] if t.kind == "ident")
    for index, token in enumerate(sig):
        if token.kind == "ident" and index > 0 and sig[index - 1].text == "." and token.text not in functions:
            guarded.add(token.text)
    return declared, guarded, functions


def _d_paren_vars(sig: List[Token], close_index: int) -> List[str]:
    depth = 0
    names: List[str] = []
    part: List[Token] = []
    for index in range(close_index, -1, -1):
        token = sig[index]
        if token.text == ")":
            depth += 1
            if depth == 1:
                continue
        elif token.text == "(":
            depth -= 1
            if depth == 0:
                names.extend(t.text for t in part[:1] if t.kind == "ident")
                return names
        if depth == 1 and token.text == ",":
            names.extend(t.text for t in part[:1] if t.kind == "ident")
            part = []
            continue
        part.append(token)
    return []


# --------------------------------------------------------------------- racket


@dataclass
class _Node:
    items: List[object]
    quoted: bool = False


def _racket_tree(sig: List[Token]) -> List[object]:
    root: List[object] = []
    stack: List[List[object]] = [root]
    for token in sig:
        if token.kind == "op" and token.text in "([{":
            node = _Node(items=[])
            stack[-1].append(node)
            stack.append(node.items)
        elif token.kind == "op" and token.text in ")]}":
            if len(stack) > 1:
                stack.pop()
        else:
            stack[-1].append(token)
    return root


def _racket_quoted_indices(sig: List[Token]) -> Set[int]:
    quoted: Set[int] = set()
    index = 0
    while index < len(sig):
        token = sig[index]
        if token.kind == "op" and token.text in {"'", "`"}:
            j = index + 1
            if j < len(sig) and sig[j].kind == "op" and sig[j].text in "([{":
                close = matching_close(sig, j)
                end = close if close is not None else len(sig) - 1
                unquote_depth = None
                depth = 0
                for k in range(j, end + 1):
                    t = sig[k]
                    if token.text == "`" and t.text in {",", ",@"}:
                        unquote_depth = depth
                        continue
                    if t.text in "([{" and t.kind == "op":
                        depth += 1
                    elif t.text in ")]}" and t.kind == "op":
                        depth -= 1
                        if unquote_depth is not None and depth <= unquote_depth:
                            unquote_depth = None
                    if unquote_depth is None:
                        quoted.add(k)
                index = end + 1
                continue
            if j < len(sig):
                quoted.add(j)
            index = j + 1
            continue
        index += 1
    return quoted


def _racket_declared(tokens: List[Token]) -> tuple[List[str], Set[str]]:
    sig = significant(tokens)
    tree = _racket_tree(sig)
    declared: List[str] = []
    guarded: Set[str] = set()

    def idents(node: object) -> List[str]:
        if isinstance(node, Token):
            return [node.text] if node.kind == "ident" and node.text != "." else []
        if isinstance(node, _Node):
            out: List[str] = []
            for item in node.items:
                out.extend(idents(item))
            return out
        return []

    def binding_names(node: object) -> List[str]:
        out: List[str] = []
        if not isinstance(node, _Node):
            return out
        skip_next = False
        for binding in node.items:
            if skip_next:
                skip_next = False
                continue
            if isinstance(binding, Token) and binding.text.startswith("#:"):
                skip_next = True
                continue
            if isinstance(binding, _Node) and len(binding.items) >= 2:
                out.extend(idents(binding.items[0]))
        return out

    def lambda_args(node: object) -> List[str]:
        if isinstance(node, Token):
            return idents(node)
        out: List[str] = []
        if isinstance(node, _Node):
            for item in node.items:
                if isinstance(item, _Node) and item.items:
                    out.extend(idents(item.items[0]))
                else:
                    out.extend(idents(item))
        return out

    def walk(node: object) -> None:
        if not isinstance(node, _Node):
            return
        items = node.items
        head = items[0] if items else None
        head_text = head.text if isinstance(head, Token) else ""
        if head_text in RACKET_DEFINE_FORMS and len(items) > 1:
            target = items[1]
            if isinstance(target, _Node):
                declared.extend(lambda_args(target))
            else:
                declared.extend(idents(target))
        elif head_text in {"define-values"} and len(items) > 1:
            declared.extend(idents(items[1]))
        elif head_text in RACKET_LAMBDA_FORMS and len(items) > 1:
            declared.extend(lambda_args(items[1]))
        elif head_text in RACKET_LET_FORMS and len(items) > 1:
            if isinstance(items[1], Token):
                declared.extend(idents(items[1]))
                if len(items) > 2:
                    declared.extend(binding_names(items[2]))
            else:
                declared.extend(binding_names(items[1]))
        elif head_text.startswith("for") and len(items) > 1:
            declared.extend(binding_names(items[1]))
            if "fold" in head_text and len(items) > 2:
                declared.extend(binding_names(items[2]))
        elif head_text == "struct" and len(items) > 1:
            guarded.update(idents(items[1]))
            if len(items) > 2:
                guarded.update(idents(items[2]))
        for item in items:
            walk(item)

    for item in tree:
        walk(item)
    return declared, guarded
