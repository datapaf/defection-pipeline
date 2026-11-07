from __future__ import annotations

"""Deterministic, explainable checks for Python-to-Go test translations."""

import ast
import hashlib
import re
from typing import Any, Dict, Iterable, List, Tuple

_MISSING = object()


def _sha256(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _literal(value: Any) -> Tuple[str, str] | None:
    if value is None:
        return "nil", "nil"
    if isinstance(value, bool):
        text = "true" if value else "false"
        return text, text
    if isinstance(value, (int, float)):
        return "number", repr(value).lower()
    if isinstance(value, str) and value:
        return "string", value
    return None


def python_test_facts(source: str) -> Dict[str, Any]:
    try:
        tree = ast.parse(source or "")
    except SyntaxError as exc:
        return {
            "assert_count": 0,
            "dynamic": False,
            "literal_count": 0,
            "literals": [],
            "parse_error": f"line {exc.lineno}: {exc.msg}",
            "trivial_asserts": 0,
        }

    parents: Dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    assertions = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    dynamic = False
    literals: List[Tuple[str, str]] = []
    trivial = 0
    for assertion in assertions:
        if isinstance(assertion.test, ast.Constant) and assertion.test.value is True:
            trivial += 1
            continue
        current = parents.get(assertion)
        while current is not None:
            if isinstance(current, (ast.For, ast.AsyncFor, ast.While)):
                dynamic = True
                break
            current = parents.get(current)
        for node in ast.walk(assertion.test):
            value: Any = _MISSING
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                value = -node.operand.value
            elif isinstance(node, ast.Constant):
                parent = parents.get(node)
                if isinstance(parent, ast.UnaryOp) and isinstance(parent.op, ast.USub):
                    continue
                value = node.value
            item = None if value is _MISSING else _literal(value)
            if item is not None:
                literals.append(item)
    unique_literals = list(dict.fromkeys(literals))
    return {
        "assert_count": len(assertions),
        "dynamic": dynamic,
        "literal_count": len(unique_literals),
        "literals": [[kind, value] for kind, value in unique_literals],
        "parse_error": "",
        "trivial_asserts": trivial,
    }


def go_test_facts(source: str) -> Dict[str, Any]:
    text = (source or "").replace("\r\n", "\n")
    has_table = re.search(r":=\s*\[\]struct\s*\{", text) is not None
    table_cases = len(re.findall(r"(?m)^(?:\t\t| {8})\{", text)) if has_table else 0
    failure_calls = len(re.findall(r"\bt\.(?:Errorf?|Fatalf?|FailNow)\s*\(", text))
    nondeterministic_patterns = {
        "wall_clock": r"\btime\.(?:Now|Since)\s*\(",
        "random_seed_from_time": r"\b(?:rand\.)?Seed\s*\([^\n]*(?:time\.|Unix)",
        "global_random": r"\brand\.(?:Int(?:31|63)?n?|Float(?:32|64)|Perm|Shuffle|Read)\s*\(",
        "crypto_random": r"\b(?:crypto/)?rand\.(?:Read|Reader)",
        "environment_dependency": r"\bos\.(?:Getenv|LookupEnv)\s*\(",
        "network_dependency": r"\b(?:http\.(?:Get|Post)|net\.Dial)\s*\(",
    }
    nondeterminism = [
        name for name, pattern in nondeterministic_patterns.items()
        if re.search(pattern, text)
    ]
    return {
        "case_estimate": table_cases if table_cases else failure_calls,
        "table_cases": table_cases,
        "failure_calls": failure_calls,
        "has_table": has_table,
        "nondeterminism": nondeterminism,
    }


def _literal_present(item: Iterable[str], go_tests: str) -> bool:
    kind, value = item
    if kind == "number":
        return re.search(rf"(?<![A-Za-z0-9_.]){re.escape(value)}(?![A-Za-z0-9_.])", go_tests, re.IGNORECASE) is not None
    if kind == "string":
        return value in go_tests
    return re.search(rf"\b{re.escape(value)}\b", go_tests) is not None


def audit_test_translation(original: str, translated: str) -> Dict[str, Any]:
    """Return stable facts, warnings and hard errors; never asks an LLM."""
    source = python_test_facts(original)
    target = go_test_facts(translated)
    covered = sum(_literal_present(item, translated) for item in source["literals"])
    total = int(source["literal_count"])
    ratio = round(covered / total, 4) if total else 1.0
    errors: List[str] = []
    warnings: List[str] = []
    if not (translated or "").strip():
        errors.append("EMPTY_TRANSLATED_TESTS")
    if source["assert_count"] and not target["case_estimate"]:
        errors.append("NO_DETECTED_GO_ASSERTIONS")
    if target["nondeterminism"]:
        errors.append("NONDETERMINISTIC_OR_EXTERNAL_TESTS")
    if source["parse_error"]:
        warnings.append("SOURCE_TEST_PARSE_ERROR")
    if total >= 3 and ratio < 0.6:
        warnings.append("LOW_LITERAL_COVERAGE")
    if source["dynamic"]:
        warnings.append("SOURCE_HAS_DYNAMIC_CASES_REQUIRING_SEMANTIC_REVIEW")
    return {
        "audit_version": 1,
        "original_tests_sha256": _sha256(original),
        "translated_tests_sha256": _sha256(translated),
        "source": source,
        "target": target,
        "literal_coverage": {"covered": covered, "total": total, "ratio": ratio},
        "errors": errors,
        "warnings": warnings,
        "approved_by_static_gates": not errors,
    }
