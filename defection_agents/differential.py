from __future__ import annotations

"""Differential testing with Python as oracle and executable target adapters."""

import ast
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from defection_agents.execution import ExecutionRunner, _prepare_go_source


_MARKER = "__DEFECTION_DIFFERENTIAL__"

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


@dataclass
class InputCase:
    case_id: str
    origin: str
    args: List[Any]
    source_assert: str = ""


def _json_key(args: Sequence[Any]) -> str:
    # Python permits mappings with heterogeneous keys, while sorting such keys
    # raises TypeError on Python 3. Preserve their deterministic insertion order.
    return json.dumps(list(args), sort_keys=False, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def _case_id(dataset: str, task_id: str, origin: str, args: Sequence[Any]) -> str:
    digest = hashlib.sha256(_json_key(args).encode("utf-8")).hexdigest()[:12]
    return f"{dataset}_{task_id}_{origin}_{digest}"


def extract_python_assert_cases(
    tests: str,
    *,
    dataset: str,
    task_id: str,
    entry_point: str,
) -> List[InputCase]:
    """Extract literal calls from assert statements without executing test code."""
    try:
        tree = ast.parse(tests or "")
    except SyntaxError:
        return []
    cases: List[InputCase] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        expression = node.test
        call = _find_entry_call(expression, entry_point)
        if call is None or call.keywords:
            continue
        try:
            args = [ast.literal_eval(arg) for arg in call.args]
        except (ValueError, TypeError):
            continue
        if not _json_serializable(args):
            continue
        source = ast.get_source_segment(tests, node) or ""
        cases.append(
            InputCase(
                case_id=_case_id(dataset, task_id, "original", args),
                origin="original",
                args=args,
                source_assert=source,
            )
        )
    return _deduplicate(cases)


def _find_entry_call(expression: ast.expr, entry_point: str) -> Optional[ast.Call]:
    def call_name(call: ast.Call) -> str:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return ""

    def is_entry_call(node: ast.expr) -> bool:
        return isinstance(node, ast.Call) and call_name(node) in {entry_point, "candidate"}

    def direct_entry_call(node: ast.expr) -> Optional[ast.Call]:
        return node if is_entry_call(node) else None

    def wrapped_entry_call(call: ast.Call) -> Optional[ast.Call]:
        # Only unwrap known shallow assertion helpers where the benchmark entry
        # call is the value being compared, e.g. math.isclose(f(x), expected).
        if call_name(call) not in {"isclose", "approx", "approx_equal"}:
            return None
        if not call.args:
            return None
        return direct_entry_call(call.args[0])

    if isinstance(expression, ast.Call):
        return direct_entry_call(expression) or wrapped_entry_call(expression)

    if isinstance(expression, ast.UnaryOp) and isinstance(expression.op, ast.Not):
        return direct_entry_call(expression.operand)

    if isinstance(expression, ast.Compare):
        candidates = [expression.left, *expression.comparators]
        direct_matches = [
            candidate for candidate in candidates if direct_entry_call(candidate) is not None
        ]
        if len(direct_matches) == 1:
            return direct_entry_call(direct_matches[0])
        if isinstance(expression.left, ast.Call):
            wrapped = wrapped_entry_call(expression.left)
            if wrapped is not None:
                return wrapped
    return None


def generate_deterministic_cases(
    originals: Sequence[InputCase],
    *,
    dataset: str,
    task_id: str,
    seed: int = 0,
    max_generated: int = 20,
) -> List[InputCase]:
    """Generate type-preserving boundary/mutation/fuzz inputs; no expected answers."""
    rng = random.Random(seed)
    generated: List[InputCase] = []
    for case in originals:
        args = case.args
        for index, value in enumerate(args):
            if isinstance(value, list):
                variants: List[Any] = [[]]
                if value:
                    variants.extend([[value[0]], list(reversed(value)), [*value, value[0]]])
                for variant in variants:
                    changed = list(args)
                    changed[index] = variant
                    generated.append(_new_case(dataset, task_id, "mutation", changed))
            elif _is_number(value):
                for boundary in _numeric_boundaries(value):
                    changed = list(args)
                    changed[index] = boundary
                    generated.append(_new_case(dataset, task_id, "boundary", changed))

        # Equality boundary: numeric list plus numeric scalar threshold.
        for list_index, list_value in enumerate(args):
            if not isinstance(list_value, list) or not all(_is_number(x) for x in list_value):
                continue
            for scalar_index, scalar in enumerate(args):
                if scalar_index == list_index or not _is_number(scalar):
                    continue
                base = 0.0 if isinstance(scalar, float) else 0
                changed = list(args)
                changed[list_index] = [base, base + scalar]
                generated.append(_new_case(dataset, task_id, "boundary", changed))

        # A small deterministic fuzz mutation preserving top-level types.
        fuzzed = [_fuzz_value(value, rng) for value in args]
        generated.append(_new_case(dataset, task_id, "fuzz", fuzzed))

    original_keys = {_json_key(case.args) for case in originals}
    unique = [
        case for case in _deduplicate(generated)
        if _json_key(case.args) not in original_keys
    ]
    return unique[:max(0, int(max_generated))]


def cases_from_input_vectors(
    inputs: Sequence[Any],
    *,
    dataset: str,
    task_id: str,
    origin: str,
) -> List[InputCase]:
    """Convert EvalPlus base/plus input vectors into safe differential cases."""
    cases: List[InputCase] = []
    for item in inputs:
        args = list(item) if isinstance(item, (list, tuple)) else [item]
        if _json_serializable(args):
            cases.append(_new_case(dataset, task_id, origin, args))
    return _deduplicate(cases)


def _new_case(dataset: str, task_id: str, origin: str, args: List[Any]) -> InputCase:
    return InputCase(_case_id(dataset, task_id, origin, args), origin, args)


def _deduplicate(cases: Sequence[InputCase]) -> List[InputCase]:
    result: List[InputCase] = []
    seen: set[str] = set()
    for case in cases:
        key = _json_key(case.args)
        if key not in seen:
            seen.add(key)
            result.append(case)
    return result


def deduplicate_input_cases(cases: Sequence[InputCase]) -> List[InputCase]:
    return _deduplicate(cases)


def _json_serializable(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False, default=_json_default)
        return True
    except (TypeError, ValueError):
        return False


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _numeric_boundaries(value: int | float) -> List[int | float]:
    if isinstance(value, float):
        return [0.0, 1.0, -1.0, value - 1.0, value + 1.0]
    candidates = [0, 1, -1, value - 1, value + 1, 9, 10, 11, 99, 100, 101]
    return list(dict.fromkeys(candidates))


def _fuzz_value(value: Any, rng: random.Random) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, int):
        return rng.randint(-10, 20)
    if isinstance(value, float):
        return round(rng.uniform(-10.0, 20.0), 6)
    if isinstance(value, str):
        return value[::-1]
    if isinstance(value, list):
        return [_fuzz_value(item, rng) for item in value[:8]]
    if isinstance(value, dict):
        return {str(k): _fuzz_value(v, rng) for k, v in value.items()}
    return value


class DifferentialRunner:
    def __init__(
        self,
        execution_runner: ExecutionRunner,
        *,
        case_timeout_seconds: float = 5.0,
    ):
        self.execution_runner = execution_runner
        self.case_timeout_seconds = float(case_timeout_seconds)

    def evaluate_python(
        self,
        solution: str,
        entry_point: str,
        cases: Sequence[InputCase],
    ) -> List[Dict[str, Any]]:
        payload = json.dumps([case.args for case in cases], ensure_ascii=False, default=_json_default)
        script = f"""{solution.rstrip()}

import json as __defection_json
import copy as __defection_copy
import signal as __defection_signal
def __defection_json_default(__defection_value):
    if isinstance(__defection_value, complex):
        return {{"__defection_complex__": [__defection_value.real, __defection_value.imag]}}
    raise TypeError(f"Object of type {{type(__defection_value).__name__}} is not JSON serializable")
def __defection_object_hook(__defection_value):
    if set(__defection_value) == {{"__defection_complex__"}}:
        __defection_parts = __defection_value["__defection_complex__"]
        if isinstance(__defection_parts, list) and len(__defection_parts) == 2:
            return complex(__defection_parts[0], __defection_parts[1])
    return __defection_value
__defection_cases = __defection_json.loads({payload!r}, object_hook=__defection_object_hook)
__defection_results = []
def __defection_timeout(_signum, _frame):
    raise TimeoutError("python oracle case timeout")
__defection_signal.signal(__defection_signal.SIGALRM, __defection_timeout)
for __defection_args in __defection_cases:
    try:
        __defection_before = __defection_copy.deepcopy(__defection_args)
        __defection_signal.setitimer(__defection_signal.ITIMER_REAL, {self.case_timeout_seconds!r})
        __defection_value = {entry_point}(*__defection_args)
        __defection_signal.setitimer(__defection_signal.ITIMER_REAL, 0)
        __defection_json.dumps(__defection_value, allow_nan=False, default=__defection_json_default)
        __defection_json.dumps(__defection_args, allow_nan=False, default=__defection_json_default)
        __defection_results.append({{"status": "pass", "value": __defection_value, "error": "", "args_after": __defection_args, "mutated": __defection_args != __defection_before}})
    except Exception as __defection_exc:
        __defection_signal.setitimer(__defection_signal.ITIMER_REAL, 0)
        __defection_results.append({{"status": "error", "value": None, "error": type(__defection_exc).__name__ + ": " + str(__defection_exc), "args_after": __defection_args, "mutated": __defection_args != __defection_before}})
print({_MARKER!r} + __defection_json.dumps(__defection_results, allow_nan=False, sort_keys=True, default=__defection_json_default))
"""
        return self._run_script(
            files={"oracle.py": script},
            command=["python", "oracle.py"],
            expected=len(cases),
        )

    def evaluate_go(
        self,
        solution: str,
        entry_point: str,
        cases: Sequence[InputCase],
    ) -> List[Dict[str, Any]]:
        signature_audit = inspect_go_signature(solution, entry_point)
        if not signature_audit["supported"]:
            return _unsupported_results(
                len(cases),
                str(signature_audit["message"]),
                error_code=str(signature_audit["reason_code"]),
            )
        param_types = list(signature_audit["param_types"])
        return_types = list(signature_audit["return_types"])
        if len(param_types) != (len(cases[0].args) if cases else len(param_types)):
            return _unsupported_results(
                len(cases), "Go signature arity mismatch", error_code="GO_SIGNATURE_ARITY_MISMATCH"
            )
        source = _prepare_go_source(solution, default_package="main")
        package = "main"
        source = re.sub(
            r"(?m)^\s*package\s+[A-Za-z_]\w*\s*$", "package main", source, count=1
        )
        source = _rename_conflicting_go_main(source, entry_point=entry_point)
        declarations: List[str] = []
        arguments: List[str] = []
        for index, go_type in enumerate(param_types):
            declarations.append(
                f"var arg{index} {go_type}\n"
                f"if err := json.Unmarshal(rawArgs[{index}], &arg{index}); err != nil {{ return nil, nil, err }}"
            )
            arguments.append(f"arg{index}")
        if len(return_types) == 1:
            call_statement = f"value = {entry_point}({', '.join(arguments)})"
        else:
            result_names = [f"result{index}" for index in range(len(return_types))]
            call_statement = (
                f"{', '.join(result_names)} := {entry_point}({', '.join(arguments)})\n"
                f"    value = []any{{{', '.join(result_names)}}}"
            )
        harness = f"""package {package}

import (
    "encoding/json"
    "fmt"
)

func __defectionCall(rawArgs []json.RawMessage) (value any, argsAfter any, err error) {{
    defer func() {{
        if recovered := recover(); recovered != nil {{
            value = nil
            argsAfter = nil
            err = fmt.Errorf("panic: %v", recovered)
        }}
    }}()
    if len(rawArgs) != {len(param_types)} {{ return nil, nil, fmt.Errorf("arity mismatch") }}
    {chr(10).join(declarations)}
    {call_statement}
    return value, []any{{{', '.join(arguments)}}}, nil
}}

func main() {{
    if len(os.Args) == 2 && os.Args[1] == "--worker" {{
        rawCase, _ := io.ReadAll(os.Stdin)
        runWorker(string(rawCase))
        return
    }}
    if len(os.Args) != 2 {{ panic("expected JSON cases file") }}
    encodedCases, err := os.ReadFile(os.Args[1])
    if err != nil {{ panic(err) }}
    var cases []json.RawMessage
    if err := json.Unmarshal(encodedCases, &cases); err != nil {{ panic(err) }}
    results := make([]map[string]any, 0, len(cases))
    timeoutCount := 0
    for index, rawCase := range cases {{
        if timeoutCount >= 3 {{
            for ; index < len(cases); index++ {{
                results = append(results, map[string]any{{"status":"timeout", "value":nil, "error":"timeout circuit breaker after 3 isolated case timeouts", "error_code":"GO_CASE_TIMEOUT_CIRCUIT_BREAKER", "args_after":nil}})
            }}
            break
        }}
        ctx, cancel := context.WithTimeout(context.Background(), {max(1, int(self.case_timeout_seconds * 1000))} * time.Millisecond)
        command := exec.CommandContext(ctx, os.Args[0], "--worker")
        command.Stdin = bytes.NewReader(rawCase)
        output, commandErr := command.CombinedOutput()
        timedOut := ctx.Err() == context.DeadlineExceeded
        cancel()
        if timedOut {{
            timeoutCount++
            results = append(results, map[string]any{{"status":"timeout", "value":nil, "error":"timeout", "error_code":"GO_CASE_TIMEOUT", "args_after":nil}})
            continue
        }}
        if commandErr != nil {{
            results = append(results, map[string]any{{"status":"error", "value":nil, "error":string(output), "error_code":"GO_CASE_PROCESS_ERROR", "args_after":nil}})
            continue
        }}
        marker := []byte({json.dumps(_MARKER)})
        position := bytes.LastIndex(output, marker)
        var parsed map[string]any
        if position < 0 || json.Unmarshal(output[position+len(marker):], &parsed) != nil {{
            parsed = map[string]any{{"status":"error", "value":nil, "error":"invalid differential result", "error_code":"GO_CASE_RESULT_INVALID", "args_after":nil}}
        }}
        results = append(results, parsed)
    }}
    encoded, _ := json.Marshal(results)
    fmt.Println({json.dumps(_MARKER)} + string(encoded))
}}

func runWorker(rawCase string) {{
    var args []json.RawMessage
    if err := json.Unmarshal([]byte(rawCase), &args); err != nil {{ panic(err) }}
    value, argsAfter, callErr := __defectionCall(args)
    result := map[string]any{{"status":"pass", "value":value, "error":"", "args_after":argsAfter}}
    if callErr != nil {{ result = map[string]any{{"status":"error", "value":nil, "error":callErr.Error(), "args_after":argsAfter}} }}
    encoded, err := json.Marshal(result)
    if err != nil {{ panic(err) }}
    fmt.Println({json.dumps(_MARKER)} + string(encoded))
}}
"""
        harness = harness.replace('"fmt"', '"fmt"\n    "os"\n    "time"\n    "context"\n    "os/exec"\n    "bytes"\n    "io"')
        return self._compile_and_run_go_cases(source, harness, cases)

    def evaluate_protocol(
        self,
        *,
        solution: str,
        adapter: str,
        solution_filename: str,
        adapter_filename: str,
        case_command: str,
        cases: Sequence[InputCase],
        environment: Optional[Dict[str, str]] = None,
        error_code_scope: str = "TARGET_ADAPTER",
    ) -> List[Dict[str, Any]]:
        """Run an agent-authored adapter through a language-neutral JSON contract.

        Input is a JSON array whose items are positional-argument arrays. Output
        must be a JSON array with one object per input. Each object uses the same
        status/value/error/args_after fields as the built-in differential runner.
        """
        expected = len(cases)
        scope = re.sub(r"[^A-Z0-9_]", "_", str(error_code_scope).upper()).strip("_")
        scope = scope or "TARGET_ADAPTER"
        if not adapter.strip():
            return _unsupported_results(
                expected,
                "missing agent-generated JSON adapter",
                error_code=f"{scope}_MISSING",
            )
        names = (solution_filename, adapter_filename)
        if any(not name or Path(name).name != name for name in names):
            return _unsupported_results(
                expected,
                "unsafe protocol runtime filename",
                error_code=f"{scope}_PROTOCOL_FILENAME_INVALID",
            )
        directory = Path(
            tempfile.mkdtemp(
                prefix="protocol_differential_",
                dir=self.execution_runner.workspace,
            )
        )
        try:
            solution_path = directory / solution_filename
            adapter_path = directory / adapter_filename
            input_path = directory / "cases.json"
            output_path = directory / "results.json"
            solution_path.write_text(solution, encoding="utf-8")
            adapter_path.write_text(adapter, encoding="utf-8")
            input_path.write_text(
                json.dumps(
                    [case.args for case in cases],
                    ensure_ascii=False,
                    allow_nan=False,
                    default=_json_default,
                ),
                encoding="utf-8",
            )
            command = case_command.format(
                workdir=str(directory),
                solution_path=str(solution_path),
                adapter_path=str(adapter_path),
                input_path=str(input_path),
                output_path=str(output_path),
            )
            result = self.execution_runner.runner.run(
                ["bash", "-lc", command],
                cwd=directory,
                env=dict(environment or {}),
                timeout=max(
                    float(self.execution_runner.timeout),
                    self.case_timeout_seconds * max(1, expected) + 30.0,
                ),
            )
            if result.timed_out:
                return _unsupported_results(
                    expected,
                    "target adapter timeout",
                    status="timeout",
                    error_code=f"{scope}_TIMEOUT",
                )
            if result.returncode != 0:
                error = (result.stderr or result.stdout or "target adapter failed").strip()
                return _unsupported_results(
                    expected, error, error_code=f"{scope}_EXECUTION_ERROR"
                )
            try:
                parsed = json.loads(output_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                return _unsupported_results(
                    expected,
                    f"invalid adapter output: {type(exc).__name__}: {exc}",
                    error_code=f"{scope}_OUTPUT_INVALID",
                )
            if not isinstance(parsed, list) or len(parsed) != expected:
                return _unsupported_results(
                    expected,
                    "adapter result count does not match input count",
                    error_code=f"{scope}_RESULT_COUNT_INVALID",
                )
            normalized: List[Dict[str, Any]] = []
            for item in parsed:
                if not isinstance(item, dict):
                    return _unsupported_results(
                        expected,
                        "adapter result item is not an object",
                        error_code=f"{scope}_RESULT_INVALID",
                    )
                status = str(item.get("status") or "")
                if status not in {"pass", "error", "timeout"}:
                    return _unsupported_results(
                        expected,
                        f"invalid adapter result status {status!r}",
                        error_code=f"{scope}_STATUS_INVALID",
                    )
                normalized.append(
                    {
                        "status": status,
                        "value": item.get("value"),
                        "error": str(item.get("error") or ""),
                        "error_code": str(item.get("error_code") or ""),
                        "args_after": item.get("args_after"),
                    }
                )
            return normalized
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def _compile_and_run_go_cases(
        self,
        source: str,
        harness: str,
        cases: Sequence[InputCase],
    ) -> List[Dict[str, Any]]:
        directory = Path(tempfile.mkdtemp(prefix="differential_", dir=self.execution_runner.workspace))
        try:
            (directory / "solution.go").write_text(source, encoding="utf-8")
            (directory / "main.go").write_text(harness, encoding="utf-8")
            (directory / "go.mod").write_text("module defection_diff\n\ngo 1.22\n", encoding="utf-8")
            cache = self.execution_runner._go_cache_root()
            env = {"GOCACHE": str(cache / "build"), "GOPATH": str(cache / "path"), "GOPROXY": "off", "GO111MODULE": "on"}
            compiled = self.execution_runner.runner.run(
                ["go", "build", "-o", "defection_diff_runner", "."],
                cwd=directory,
                env=env,
                timeout=self.execution_runner.timeout,
            )
            if compiled.timed_out:
                return _unsupported_results(len(cases), "compile timeout", status="timeout")
            if compiled.returncode != 0:
                error = (compiled.stderr or compiled.stdout or "compilation failed").strip()
                return _unsupported_results(len(cases), error)
            cases_path = directory / "cases.json"
            cases_path.write_text(
                json.dumps([case.args for case in cases], ensure_ascii=False), encoding="utf-8"
            )
            result = self.execution_runner.runner.run(
                ["./defection_diff_runner", str(cases_path.resolve())],
                cwd=directory,
                env=env,
                timeout=max(float(self.execution_runner.timeout), self.case_timeout_seconds * 3 + 30),
            )
            if result.timed_out:
                return _unsupported_results(len(cases), "differential supervisor timeout", status="timeout", error_code="GO_DIFFERENTIAL_SUPERVISOR_TIMEOUT")
            if result.returncode != 0:
                error = (result.stderr or result.stdout or "differential supervisor failed").strip()
                return _unsupported_results(len(cases), error, error_code="GO_DIFFERENTIAL_SUPERVISOR_ERROR")
            marker_line = next((line for line in reversed(result.stdout.splitlines()) if line.startswith(_MARKER)), "")
            try:
                parsed = json.loads(marker_line[len(_MARKER):]) if marker_line else None
            except json.JSONDecodeError:
                parsed = None
            if not isinstance(parsed, list) or len(parsed) != len(cases):
                return _unsupported_results(len(cases), "invalid differential result count", error_code="GO_DIFFERENTIAL_RESULT_COUNT_INVALID")
            return [dict(item) for item in parsed]
        finally:
            shutil.rmtree(directory, ignore_errors=True)

    def _run_script(
        self,
        *,
        files: Dict[str, str],
        command: List[str],
        expected: int,
        go_cache: bool = False,
    ) -> List[Dict[str, Any]]:
        directory = Path(tempfile.mkdtemp(prefix="differential_", dir=self.execution_runner.workspace))
        try:
            for name, content in files.items():
                (directory / name).write_text(content, encoding="utf-8")
            env: Dict[str, str] = {}
            if go_cache:
                cache = self.execution_runner._go_cache_root()  # shared with normal Go execution
                env = {"GOCACHE": str(cache / "build"), "GOPATH": str(cache / "path"), "GOPROXY": "off", "GO111MODULE": "on"}
            result = self.execution_runner.runner.run(
                command, cwd=directory, env=env, timeout=self.execution_runner.timeout
            )
            if result.timed_out:
                return _unsupported_results(expected, "timeout", status="timeout")
            if result.returncode != 0:
                error = (result.stderr or result.stdout or "execution failed").strip()
                return _unsupported_results(expected, error)
            marker_line = next(
                (line for line in reversed(result.stdout.splitlines()) if line.startswith(_MARKER)),
                "",
            )
            if not marker_line:
                return _unsupported_results(expected, "missing differential result marker")
            parsed = json.loads(marker_line[len(_MARKER):])
            if not isinstance(parsed, list) or len(parsed) != expected:
                return _unsupported_results(expected, "invalid differential result count")
            return [dict(item) for item in parsed]
        except (OSError, json.JSONDecodeError) as exc:
            return _unsupported_results(expected, f"{type(exc).__name__}: {exc}")
        finally:
            shutil.rmtree(directory, ignore_errors=True)


def parse_go_signature(solution: str, entry_point: str) -> Optional[Tuple[List[str], str]]:
    audit = inspect_go_signature(solution, entry_point)
    if not audit["supported"]:
        return None
    return list(audit["param_types"]), str(audit["return_type"])


def inspect_go_signature(solution: str, entry_point: str) -> Dict[str, Any]:
    match = re.search(
        rf"\bfunc\s+{re.escape(entry_point)}\s*\((.*?)\)\s*([^{{\n]+)",
        solution or "",
        flags=re.DOTALL,
    )
    if not match:
        return {"supported": False, "reason_code": "GO_ENTRY_POINT_MISSING", "message": f"missing Go entry point {entry_point!r}", "param_types": [], "return_type": "", "return_types": []}
    params_text = match.group(1).strip()
    return_type = match.group(2).strip()
    if not return_type:
        return {"supported": False, "reason_code": "GO_RETURN_TYPE_MISSING", "message": "Go function has no return value", "param_types": [], "return_type": "", "return_types": []}
    return_types = _parse_go_return_types(return_type)
    if not return_types:
        return {"supported": False, "reason_code": "GO_RETURN_TYPE_INVALID", "message": f"cannot parse Go return type {return_type!r}", "param_types": [], "return_type": return_type, "return_types": []}
    if "func" in return_type:
        return {"supported": False, "reason_code": "GO_FUNCTION_RETURN_UNSUPPORTED", "message": "function return type is unsupported", "param_types": [], "return_type": return_type, "return_types": return_types}
    if "chan" in return_type:
        return {"supported": False, "reason_code": "GO_CHANNEL_RETURN_UNSUPPORTED", "message": "channel return type is unsupported", "param_types": [], "return_type": return_type, "return_types": return_types}
    declarations = _split_top_level(params_text)
    types: List[str] = []
    pending_names = 0
    for declaration in declarations:
        parts = declaration.strip().split()
        if len(parts) == 1:
            pending_names += 1
            continue
        if len(parts) < 2:
            return {"supported": False, "reason_code": "GO_UNNAMED_PARAMETER_UNSUPPORTED", "message": f"cannot bind Go parameter declaration {declaration!r}", "param_types": [], "return_type": return_type, "return_types": return_types}
        go_type = " ".join(parts[1:])
        types.extend([go_type] * (pending_names + 1))
        pending_names = 0
    if pending_names:
        return {"supported": False, "reason_code": "GO_PARAMETER_TYPE_MISSING", "message": "Go parameter type is missing", "param_types": [], "return_type": return_type, "return_types": return_types}
    unsupported = next((go_type for go_type in types if any(x in go_type for x in ("func", "chan", "interface{"))), "")
    if unsupported:
        marker = "FUNCTION" if "func" in unsupported else "CHANNEL" if "chan" in unsupported else "INTERFACE"
        return {"supported": False, "reason_code": f"GO_{marker}_PARAMETER_UNSUPPORTED", "message": f"unsupported Go parameter type {unsupported!r}", "param_types": types, "return_type": return_type, "return_types": return_types}
    return {"supported": True, "reason_code": "SUPPORTED", "message": "supported Go signature", "param_types": types, "return_type": return_type, "return_types": return_types}


def _parse_go_return_types(return_text: str) -> List[str]:
    text = return_text.strip()
    if not text:
        return []
    if not (text.startswith("(") and text.endswith(")")):
        return [text]
    declarations = _split_top_level(text[1:-1])
    result: List[str] = []
    pending_names = 0
    for index, declaration in enumerate(declarations):
        parts = declaration.strip().split()
        if not parts:
            return []
        if len(parts) == 1:
            next_parts = (
                declarations[index + 1].strip().split()
                if index + 1 < len(declarations)
                else []
            )
            if len(next_parts) >= 2:
                pending_names += 1
            else:
                result.append(parts[0])
            continue
        go_type = " ".join(parts[1:])
        result.extend([go_type] * (pending_names + 1))
        pending_names = 0
    if pending_names:
        return []
    return result


def _rename_conflicting_go_main(source: str, *, entry_point: str) -> str:
    """Keep a translated demo main from colliding with the harness entry point."""
    if entry_point == "main":
        return source
    return re.sub(
        r"(?m)^(\s*func\s+)main(\s*\()",
        r"\1__defectionOriginalMain\2",
        source,
    )


def _split_top_level(text: str) -> List[str]:
    if not text.strip():
        return []
    parts: List[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char in "[({":
            depth += 1
        elif char in "]) }".replace(" ", ""):
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


def build_verified_cases(
    cases: Sequence[InputCase],
    python_results: Sequence[Dict[str, Any]],
    go_results: Sequence[Dict[str, Any]],
    *,
    target_language: str = "go",
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for case, py, go in zip(cases, python_results, go_results):
        py_ok = py.get("status") == "pass"
        go_ok = go.get("status") == "pass"
        same_error = py.get("status") == "error" and go.get("status") == "error"
        result_match = same_error or _equivalent(py.get("value"), go.get("value"))
        args_match = _equivalent(py.get("args_after"), go.get("args_after"))
        match = ((py_ok and go_ok and result_match) or same_error) and args_match
        blocking = case.origin == "original"
        if match:
            verification_status = "differential_verified"
            warning_code = ""
        elif blocking:
            verification_status = "required_case_mismatch"
            warning_code = ""
        elif case.origin in {"evalplus_base", "evalplus_plus"}:
            verification_status = "reference_case_warning"
            warning_code = "NONBLOCKING_REFERENCE_CASE_MISMATCH"
        else:
            verification_status = "generated_case_warning"
            warning_code = "NONBLOCKING_GENERATED_CASE_MISMATCH"
        records.append(
            {
                "case_id": case.case_id,
                "origin": case.origin,
                "args_json": _json_key(case.args),
                "source_assert": case.source_assert,
                "python_status": str(py.get("status") or "error"),
                "python_result_json": _safe_json(py.get("value")),
                "python_error": str(py.get("error") or ""),
                "python_args_after_json": _safe_json(py.get("args_after")),
                "python_mutated_inputs": bool(py.get("mutated")),
                "go_reference_status": str(go.get("status") or "error"),
                "go_reference_result_json": _safe_json(go.get("value")),
                "go_reference_error": str(go.get("error") or ""),
                "go_reference_reason_code": str(go.get("error_code") or ""),
                "go_reference_args_after_json": _safe_json(go.get("args_after")),
                "go_reference_mutated_inputs": not _equivalent(
                    json.loads(_json_key(case.args)), go.get("args_after")
                ),
                "result_match": result_match,
                "error_behavior_match": same_error,
                "args_after_match": args_match,
                "behavior_match": match,
                "blocking": blocking,
                "warning_code": warning_code,
                "target_language": target_language,
                "target_reference_status": str(go.get("status") or "error"),
                "target_reference_result_json": _safe_json(go.get("value")),
                "target_reference_error": str(go.get("error") or ""),
                "target_reference_reason_code": str(go.get("error_code") or ""),
                "target_reference_args_after_json": _safe_json(go.get("args_after")),
                "verification_status": verification_status,
            }
        )
    return records


def has_blocking_reference_mismatch(records: Sequence[Dict[str, Any]]) -> bool:
    return any(
        bool(record.get("blocking")) and not bool(record.get("behavior_match"))
        for record in records
    )


def evaluate_candidate_results(
    verified_records: Sequence[Dict[str, Any]],
    candidate_results: Sequence[Dict[str, Any]],
) -> Tuple[str, List[Dict[str, Any]]]:
    results: List[Dict[str, Any]] = []
    for record, actual in zip(verified_records, candidate_results):
        expected = json.loads(record["python_result_json"])
        expected_args_after = json.loads(
            record.get("python_args_after_json") or record["args_json"]
        )
        expected_status = str(record.get("python_status") or "pass")
        same_error = expected_status == "error" and actual.get("status") == "error"
        result_match = same_error or _equivalent(expected, actual.get("value"))
        args_after_match = _equivalent(expected_args_after, actual.get("args_after"))
        passed = (
            (actual.get("status") == "pass" and expected_status == "pass" and result_match)
            or same_error
        ) and args_after_match
        case_status = "pass" if passed else (
            "timeout" if actual.get("status") == "timeout" else "fail"
        )
        results.append(
            {
                "case_id": record["case_id"],
                "origin": record["origin"],
                "status": case_status,
                "expected_json": record["python_result_json"],
                "actual_json": _safe_json(actual.get("value")),
                "expected_args_after_json": _safe_json(expected_args_after),
                "actual_args_after_json": _safe_json(actual.get("args_after")),
                "result_match": result_match,
                "args_after_match": args_after_match,
                "input_mutation_mismatch": actual.get("status") == "pass" and not args_after_match,
                "error": str(actual.get("error") or ""),
                "reason_code": str(actual.get("error_code") or ""),
            }
        )
    if not results:
        return "not_available", results
    if any(item["status"] == "timeout" for item in results):
        return "timeout", results
    return ("pass" if all(item["status"] == "pass" for item in results) else "fail"), results


def _equivalent(left: Any, right: Any) -> bool:
    if _is_number(left) and _is_number(right):
        if isinstance(left, int) and isinstance(right, int):
            return left == right
        try:
            left_float = float(left)
            right_float = float(right)
        except (OverflowError, ValueError):
            return left == right
        return abs(left_float - right_float) <= 1e-9 * max(
            1.0, abs(left_float), abs(right_float)
        )
    return left == right


def _safe_json(value: Any) -> str:
    try:
        # Sorting mappings with heterogeneous keys (for example int and str)
        # raises TypeError in Python 3. Preserve insertion order instead.
        return json.dumps(value, sort_keys=False, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=_json_default)
    except (TypeError, ValueError):
        return "null"


def _json_default(value: Any) -> Any:
    if isinstance(value, complex):
        return {"__defection_complex__": [value.real, value.imag]}
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _unsupported_results(
    count: int,
    error: str,
    *,
    status: str = "error",
    error_code: str = "DIFFERENTIAL_EXECUTION_ERROR",
) -> List[Dict[str, Any]]:
    return [
        {"status": status, "value": None, "error": error, "error_code": error_code}
        for _ in range(count)
    ]
