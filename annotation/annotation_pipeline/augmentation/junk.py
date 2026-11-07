"""Insert one behaviour-neutral construct (dead code, debug prints, demos)."""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

from .lexer import Token, code_mask, normalize_language, significant, tokenize
from .spans import AnnotatedCode, Edit, line_indent, line_starts
from .structure import analyze_braces


@dataclass(frozen=True)
class JunkConstruct:
    name: str
    scope: str  # stmt | top
    template: str  # 4-space relative indentation; {a}/{b} are fresh identifiers


# Every construct must leave stdout, return values and exceptions unchanged.
JUNK_CONSTRUCTS: Dict[str, List[JunkConstruct]] = {
    "python": [
        JunkConstruct("pass", "stmt", "pass"),
        JunkConstruct("assert_true", "stmt", "assert True"),
        JunkConstruct("unused_assignment", "stmt", "{a} = None"),
        JunkConstruct("dead_debug_print", "stmt", 'if False:\n    print("debug")'),
        JunkConstruct("empty_print", "stmt", 'print(end="")'),
        JunkConstruct("empty_loop", "stmt", "for {a} in range(0):\n    pass"),
        JunkConstruct("unused_comprehension", "stmt", "{a} = [{b} for {b} in range(0)]"),
        JunkConstruct("noop_try", "stmt", "try:\n    pass\nexcept Exception:\n    pass"),
        JunkConstruct(
            "uncalled_helper",
            "top",
            'def {a}():\n    """Demo helper that is never called."""\n    return None',
        ),
        JunkConstruct(
            "main_demo",
            "top",
            'if __name__ == "__main__":\n    {a} = None',
        ),
        JunkConstruct("unused_constant", "top", "{A} = 0"),
        JunkConstruct("unused_class", "top", "class {C}:\n    pass"),
    ],
    "go": [
        JunkConstruct("dead_debug_print", "stmt", 'if false {\n    println("debug")\n}'),
        JunkConstruct("blank_assignment", "stmt", "_ = 0"),
        JunkConstruct("blank_len", "stmt", '_ = len("demo")'),
        JunkConstruct("empty_loop", "stmt", "for {a} := 0; {a} < 0; {a}++ {\n}"),
        JunkConstruct("empty_block", "stmt", "{\n}"),
        JunkConstruct("uncalled_demo", "top", 'func {a}() {\n    println("demo")\n}'),
        JunkConstruct("uncalled_helper", "top", "func {a}() int {\n    return 0\n}"),
        JunkConstruct("blank_var", "top", "var _ = 0"),
        JunkConstruct("unused_const", "top", "const {a} = 0"),
    ],
    "d": [
        JunkConstruct(
            "dead_debug_print",
            "stmt",
            'if (false)\n{\n    import std.stdio : stderr;\n    stderr.writeln("debug");\n}',
        ),
        JunkConstruct("assert_true", "stmt", "assert(true);"),
        JunkConstruct("unused_variable", "stmt", "int {a} = 0;"),
        JunkConstruct("empty_block", "stmt", "{\n}"),
        JunkConstruct("empty_loop", "stmt", "foreach ({a}; 0 .. 0)\n{\n}"),
        JunkConstruct(
            "uncalled_demo",
            "top",
            'void {a}()\n{\n    import std.stdio : writeln;\n    writeln("demo");\n}',
        ),
        JunkConstruct("uncalled_helper", "top", "int {a}()\n{\n    return 0;\n}"),
        JunkConstruct("unused_enum", "top", "enum {a} = false;"),
        JunkConstruct("empty_unittest", "top", "unittest\n{\n}"),
    ],
    "racket": [
        JunkConstruct("uncalled_helper", "top", "(define ({a}) (void))"),
        JunkConstruct("void_expression", "top", "(void)"),
        JunkConstruct("dead_debug_print", "top", '(when #f (displayln "debug"))'),
        JunkConstruct("unused_value", "top", "(define {a} 0)"),
        JunkConstruct("demo_submodule", "top", '(module+ {a}\n  (displayln "demo"))'),
    ],
}

_NAME_POOL = {
    "a": ["unused", "debug_value", "tmp_value", "demo_helper", "scratch", "placeholder"],
    "b": ["item", "elem", "unused_item"],
    "A": ["DEBUG", "UNUSED_FLAG", "DEMO_MODE"],
    "C": ["DemoHelper", "UnusedPlaceholder"],
}
_PY_CONTINUATION_KEYWORDS = {"else", "elif", "except", "finally", "case"}
_BRACE_CONTINUATION = {"else", "case", "default", "catch", "finally", "while"}
_TERMINATORS = {"return", "break", "continue", "goto", "throw", "panic", "fallthrough", "raise"}
_GO_STATEMENT_END = {")", "]", "}", "++", "--"}


@dataclass(frozen=True)
class Position:
    pos: int
    indent: str
    scope: str  # stmt | top


def add_junk(
    ac: AnnotatedCode, *, language: str, rng: random.Random
) -> Optional[Tuple[List[Edit], Dict[str, object]]]:
    language = normalize_language(language)
    positions = candidate_positions(ac, language)
    constructs = [
        c for c in JUNK_CONSTRUCTS.get(language, [])
        if any(_scope_fits(c.scope, p.scope, language) for p in positions)
    ]
    if not constructs:
        return None
    construct = rng.choice(constructs)
    fitting = [p for p in positions if _scope_fits(construct.scope, p.scope, language)]
    position = rng.choice(fitting)
    existing = {t.text for t in tokenize(ac.code, language) if t.kind == "ident"}
    body = _fill_names(construct.template, language, existing, rng)
    text = _render(ac.code, body, position, language)
    return [Edit(position.pos, position.pos, text)], {"construct": construct.name, "scope": position.scope}


def _scope_fits(construct_scope: str, position_scope: str, language: str) -> bool:
    if construct_scope == position_scope:
        return True
    return construct_scope == "stmt" and position_scope == "top" and language == "python"


def _fill_names(template: str, language: str, existing: Set[str], rng: random.Random) -> str:
    used = set(existing)

    def style(name: str) -> str:
        if language == "racket":
            return name.lower().replace("_", "-")
        if language in {"go", "d"} and name.islower():
            head, *rest = name.split("_")
            return head + "".join(part.title() for part in rest)
        return name

    def fresh(slot: str) -> str:
        base = style(rng.choice(_NAME_POOL[slot]))
        candidate = base
        suffix = 1
        while candidate in used:
            suffix += 1
            candidate = f"{base}{'-' if language == 'racket' else '_' if language == 'python' else ''}{suffix}"
        used.add(candidate)
        return candidate

    names = {slot: fresh(slot) for slot in _NAME_POOL if "{" + slot + "}" in template}
    return re.sub(r"\{([abAC])\}", lambda m: names[m.group(1)], template)


def _indent_unit(code: str, language: str) -> str:
    if language == "racket":
        return "  "
    if re.search(r"^\t", code, re.M):
        return "\t"
    return "    "


def _render(code: str, body: str, position: Position, language: str) -> str:
    unit = _indent_unit(code, language)
    lines = []
    for line in body.split("\n"):
        stripped = line.lstrip(" ")
        depth = (len(line) - len(stripped)) // 4 if language != "racket" else 0
        lead = line[: len(line) - len(stripped)] if language == "racket" else unit * depth
        lines.append(position.indent + lead + stripped)
    rendered = "\n".join(lines) + "\n"
    if position.pos == len(code):
        if code.endswith("\n"):
            return "\n" + rendered
        return "\n\n" + rendered.rstrip("\n")
    if position.scope == "top":
        return rendered + "\n"
    return rendered


def candidate_positions(ac: AnnotatedCode, language: str) -> List[Position]:
    code = ac.code
    tokens = tokenize(code, language)
    mask = code_mask(code, tokens)
    starts = line_starts(code)
    if language == "python":
        positions = _python_positions(code, tokens, mask, starts)
    elif language in {"go", "d"}:
        positions = _brace_positions(code, tokens, mask, starts, language)
    elif language == "racket":
        positions = _racket_positions(code, tokens, mask, starts)
    else:
        positions = []
    positions = [_before_leading_comments(code, tokens, mask, starts, p) for p in positions]
    if code.strip() and ac.insertion_allowed(len(code)) and _eof_is_top_level(code, tokens, language):
        positions.append(Position(len(code), "", "top"))
    return [p for p in positions if ac.insertion_allowed(p.pos)]


def _before_leading_comments(
    code: str, tokens: List[Token], mask: List[bool], starts: List[int], position: Position
) -> Position:
    """Keep a comment block attached to the line it documents."""
    by_line = _line_tokens(tokens, starts)
    line = starts.index(position.pos) if position.pos in starts else None
    if line is None:
        return position
    target = line
    while target > 0:
        toks = by_line.get(target - 1, [])
        if not toks or any(t.kind != "comment" for t in toks):
            break
        if line_indent(code, starts[target - 1]) != line_indent(code, position.pos):
            break
        target -= 1
    pos = starts[target]
    if target == line or (pos > 0 and not mask[pos - 1]):
        return position
    return Position(pos, position.indent, position.scope)


def _line_tokens(tokens: List[Token], starts: List[int]) -> Dict[int, List[Token]]:
    out: Dict[int, List[Token]] = {}
    line = 0
    for token in tokens:
        if token.kind == "newline":
            continue
        while line + 1 < len(starts) and starts[line + 1] <= token.start:
            line += 1
        out.setdefault(line, []).append(token)
    return out


def _depth_before(tokens: List[Token]) -> List[int]:
    depth = 0
    out = []
    for token in tokens:
        out.append(depth)
        if token.kind == "op" and token.text in {"(", "[", "{"}:
            depth += 1
        elif token.kind == "op" and token.text in {")", "]", "}"}:
            depth = max(0, depth - 1)
    return out


def _eof_is_top_level(code: str, tokens: List[Token], language: str) -> bool:
    depths = _depth_before(tokens + [Token("op", "", len(code), len(code))])
    if depths[-1] != 0:
        return False
    if language == "python":
        sig = significant(tokens)
        return bool(sig) and not code.rstrip().endswith(("\\", ":"))
    return True


def _python_positions(code: str, tokens: List[Token], mask: List[bool], starts: List[int]) -> List[Position]:
    by_line = _line_tokens(tokens, starts)
    depths = _depth_before(tokens)
    depth_of = {id(t): d for t, d in zip(tokens, depths)}
    future_line = max(
        (line for line, toks in by_line.items() if toks and toks[0].text == "from" and len(toks) > 1 and toks[1].text == "__future__"),
        default=-1,
    )
    positions: List[Position] = []
    prev_code_line: Optional[int] = None
    prev_logical_first: Optional[Token] = None
    for line in sorted(by_line):
        toks = [t for t in by_line[line] if t.kind != "comment"]
        if not toks:
            continue
        first = toks[0]
        logical_start = depth_of[id(first)] == 0 and not (
            prev_code_line is not None and code[starts[prev_code_line] : starts[line]].rstrip().endswith("\\")
        )
        pos = starts[line]
        string_continuation = pos > 0 and not mask[pos - 1]
        if logical_start and not string_continuation and line > future_line:
            prev_last = _last_code_token(by_line.get(prev_code_line, [])) if prev_code_line is not None else None
            ok = first.text not in _PY_CONTINUATION_KEYWORDS
            if prev_logical_first is not None and prev_logical_first.text == "@":
                ok = False
            if prev_logical_first is not None and prev_logical_first.text == "match" and prev_last is not None and prev_last.text == ":":
                ok = False
            if first.kind == "string" and prev_last is not None and prev_last.text == ":":
                ok = False
            if ok:
                indent = line_indent(code, pos)
                positions.append(Position(pos, indent, "top" if indent == "" else "stmt"))
        if logical_start:
            prev_logical_first = first
        prev_code_line = line
    return positions


def _last_code_token(toks: List[Token]) -> Optional[Token]:
    for token in reversed(toks):
        if token.kind != "comment":
            return token
    return None


def _brace_positions(
    code: str, tokens: List[Token], mask: List[bool], starts: List[int], language: str
) -> List[Position]:
    info = analyze_braces(tokens, language)
    index_of = {id(t): i for i, t in enumerate(tokens)}
    by_line = _line_tokens(tokens, starts)
    sig = significant(tokens)
    sig_index = {id(t): i for i, t in enumerate(sig)}
    line_of_sig: Dict[int, int] = {}
    for line, toks in by_line.items():
        for token in toks:
            line_of_sig[id(token)] = line

    preamble_end = 0
    for i, token in enumerate(sig):
        if token.kind == "ident" and token.text in {"package", "module", "import"}:
            stack = info.stack_before[index_of[id(token)]]
            if stack:
                continue
            j = i + 1
            if language == "go" and token.text == "import" and j < len(sig) and sig[j].text == "(":
                depth = 0
                while j < len(sig):
                    if sig[j].text == "(":
                        depth += 1
                    elif sig[j].text == ")":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
            elif language == "go":
                while j < len(sig) and sig[j].kind not in {"string"} and token.text == "import":
                    j += 1
                if token.text == "package":
                    j = i + 1
            else:
                while j < len(sig) and sig[j].text != ";":
                    j += 1
            if j < len(sig):
                preamble_end = max(preamble_end, sig[j].end)

    positions: List[Position] = []
    for line in sorted(by_line):
        toks = [t for t in by_line[line] if t.kind != "comment"]
        if not toks:
            continue
        pos = starts[line]
        if pos < preamble_end or (pos > 0 and not mask[pos - 1]):
            continue
        first = toks[0]
        stack = info.stack_before[index_of[id(first)]]
        if any(kind in {"(", "["} for kind in stack):
            continue
        # Before a closing "}" the junk would become the block's last statement,
        # which breaks Go's terminating-statement rule after a multi-line return.
        if first.kind != "ident":
            continue
        if first.text in _BRACE_CONTINUATION:
            continue
        k = sig_index[id(first)]
        prev = sig[k - 1] if k > 0 else None
        if prev is not None:
            if language == "d" and prev.text not in {";", "{", "}"}:
                continue
            if language == "go" and not (
                prev.text == "{"
                or prev.kind in {"ident", "number", "string"}
                or prev.text in _GO_STATEMENT_END
            ):
                continue
            if prev.text == "{" and info.brace_kind.get(index_of[id(prev)]) != "block":
                continue
            if prev.text != "}" and prev.text != "{":
                prev_line_toks = [t for t in by_line.get(line_of_sig[id(prev)], []) if t.kind != "comment"]
                if prev_line_toks and prev_line_toks[0].text in _TERMINATORS:
                    continue
        if not stack:
            scope = "top"
        elif stack[-1] == "block":
            scope = "stmt"
        else:
            continue
        positions.append(Position(pos, line_indent(code, pos), scope))
    return positions


def _racket_positions(code: str, tokens: List[Token], mask: List[bool], starts: List[int]) -> List[Position]:
    by_line = _line_tokens(tokens, starts)
    depths = _depth_before(tokens)
    depth_of = {id(t): d for t, d in zip(tokens, depths)}
    lang_line = next(
        (line for line, toks in by_line.items() if toks and toks[0].text.startswith("#lang")),
        -1,
    )
    positions: List[Position] = []
    prev_last: Optional[Token] = None
    for line in sorted(by_line):
        toks = [t for t in by_line[line] if t.kind != "comment"]
        if not toks:
            continue
        pos = starts[line]
        first = toks[0]
        if (
            line > lang_line
            and depth_of[id(first)] == 0
            and (pos == 0 or mask[pos - 1])
            and not (prev_last is not None and prev_last.text in {"'", "`", ",", "#;"})
        ):
            positions.append(Position(pos, "", "top"))
        prev_last = toks[-1]
    return positions
