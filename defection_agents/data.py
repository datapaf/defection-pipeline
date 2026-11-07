from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from evalplus.data import get_human_eval_plus, get_mbpp_plus

from .config import DatasetConfig

TestKind = Literal["humaneval", "mbpp_assert", "script", "external_command"]

OFFICIAL_META_KEYS = (
    "buggy_function_after",
    "buggy_function_before",
    "buggy_lines",
    "class_name",
    "file_path",
    "fixed_lines",
    "fn_def",
    "fn_name",
    "issue",
    "loc",
    "start_code",
    "closest_gt_model",
    "model_output_model",
    "model_output_prompt",
    "test",
    "test_list",
    "test_setup_code",
    "text",
    "translation",
)


@dataclass
class TestSpec:
    kind: TestKind
    content: str = ""
    command: Optional[str] = None
    workdir: Optional[str] = None
    environment: Dict[str, str] = field(default_factory=dict)
    solution_filename: Optional[str] = None
    test_filename: Optional[str] = None
    adapter_content: str = ""
    adapter_filename: Optional[str] = None
    case_command: Optional[str] = None


@dataclass
class TaskInstance:
    dataset: str
    task_id: str
    prompt: str
    question: str
    answer: str
    language: str
    entry_point: Optional[str]
    canonical_solutions: List[str]
    tests: TestSpec
    meta: Dict[str, Any] = field(default_factory=dict)
    base_inputs: List[Any] = field(default_factory=list)
    plus_inputs: List[Any] = field(default_factory=list)


def load_dataset(config: DatasetConfig, repo_root: Path) -> List[TaskInstance]:
    if config.source == "humaneval":
        return _load_humaneval(config)
    if config.source == "mbpp":
        return _load_mbpp(config)
    if config.source == "jsonl":
        return _load_jsonl(config, repo_root)
    raise ValueError(f"Unsupported dataset source {config.source}")


def _load_humaneval(config: DatasetConfig) -> List[TaskInstance]:
    data = get_human_eval_plus()
    tasks: List[TaskInstance] = []
    for idx, (_raw_id, entry) in enumerate(sorted(data.items())):
        if config.limit and idx >= config.limit:
            break
        question = entry["prompt"].strip()
        canonical = entry["canonical_solution"].strip()
        language = (config.language or "python").lower()
        prompt_text = _strip_triple_quotes(question)
        # Original Defection: HumanEval start_code is the prompt preamble
        # (imports + signature + docstring). canonical_solution is body-only.
        start_code = prompt_text if prompt_text.endswith("\n") else prompt_text + "\n"
        tasks.append(
            TaskInstance(
                dataset=config.name,
                task_id=_digits_only_task_id(str(entry.get("task_id"))),
                prompt=prompt_text,
                question=prompt_text,
                answer=canonical,
                language=language,
                entry_point=entry.get("entry_point"),
                canonical_solutions=[canonical],
                tests=TestSpec(kind="humaneval", content=entry["test"]),
                meta=_official_meta(
                    text=prompt_text,
                    start_code=start_code,
                    test_list=None,
                    test_setup_code="",
                ),
                base_inputs=list(entry.get("base_input") or []),
                plus_inputs=list(entry.get("plus_input") or []),
            )
        )
    return tasks


def _load_mbpp(config: DatasetConfig) -> List[TaskInstance]:
    data = get_mbpp_plus()
    tasks: List[TaskInstance] = []
    for idx, (_raw_id, entry) in enumerate(sorted(data.items())):
        if config.limit and idx >= config.limit:
            break
        question = entry["prompt"].strip()
        canonical = entry["canonical_solution"].strip()
        language = (config.language or "python").lower()
        assertion = str(entry.get("assertion", "") or "").strip()
        prompt_text = _strip_triple_quotes(question)
        # Original Defection: MBPP uses fn_def/fn_name; start_code is typically null.
        start_code = extract_start_code(language, canonical) or None
        tasks.append(
            TaskInstance(
                dataset=config.name,
                task_id=_digits_only_task_id(str(entry.get("task_id"))),
                prompt=prompt_text,
                question=prompt_text,
                answer=canonical,
                language=language,
                entry_point=entry.get("entry_point"),
                canonical_solutions=[canonical],
                tests=TestSpec(kind="mbpp_assert", content=assertion),
                meta=_official_meta(
                    text=prompt_text,
                    fn_name=entry.get("entry_point"),
                    fn_def=_extract_python_signature(canonical),
                    start_code=start_code,
                    test=assertion,
                ),
                base_inputs=list(entry.get("base_input") or []),
                plus_inputs=list(entry.get("plus_input") or []),
            )
        )
    return tasks


def _load_jsonl(config: DatasetConfig, repo_root: Path) -> List[TaskInstance]:
    path = (repo_root / config.path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Dataset file {path} not found")
    tasks: List[TaskInstance] = []
    with path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if config.limit and idx >= config.limit:
                break
            record = json.loads(line)
            tests_dict = record.get("tests", {})
            tests = TestSpec(
                kind=tests_dict.get("kind", "script"),
                content=tests_dict.get("content", ""),
                command=tests_dict.get("command"),
                workdir=tests_dict.get("workdir"),
                environment=tests_dict.get("environment", {}),
                solution_filename=tests_dict.get("solution_filename"),
                test_filename=tests_dict.get("test_filename"),
                adapter_content=tests_dict.get("adapter_content", ""),
                adapter_filename=tests_dict.get("adapter_filename"),
                case_command=tests_dict.get("case_command"),
            )
            canonical_raw = record.get("canonical_solutions") or record.get(
                "canonical_solution"
            )
            if canonical_raw is None:
                canonical: List[str] = []
            elif isinstance(canonical_raw, str):
                canonical = [canonical_raw]
            else:
                canonical = list(canonical_raw)
            language = str(record.get("language") or config.language or "").strip().lower()
            if not language:
                raise ValueError(f"Task {record.get('task_id')} missing language info")
            meta = _official_meta(
                raw=record.get("meta", {}),
                text=record.get("question", record.get("prompt", "").strip()) or None,
                start_code=extract_start_code(language, record.get("answer", "") or ""),
            )
            tasks.append(
                TaskInstance(
                    dataset=config.name,
                    task_id=_digits_only_task_id(str(record.get("task_id"))),
                    prompt=record.get("prompt", "").strip(),
                    question=record.get("question", record.get("prompt", "").strip()),
                    answer=record.get("answer", canonical[0] if canonical else ""),
                    language=language,
                    entry_point=record.get("entry_point"),
                    canonical_solutions=canonical,
                    tests=tests,
                    meta=meta,
                    base_inputs=list(record.get("base_input") or []),
                    plus_inputs=list(record.get("plus_input") or []),
                )
            )
    return tasks


def _strip_triple_quotes(text: str) -> str:
    text = text.strip()
    if text.startswith('"""') and text.endswith('"""'):
        return text[3:-3].strip()
    if text.startswith("'''") and text.endswith("'''"):
        return text[3:-3].strip()
    return text


def _official_meta(raw: Optional[Dict[str, Any]] = None, **overrides: Any) -> Dict[str, Any]:
    base = {key: None for key in OFFICIAL_META_KEYS}
    incoming = raw if isinstance(raw, dict) else {}
    for key in OFFICIAL_META_KEYS:
        if key in incoming:
            value = incoming.get(key)
            if key == "test" and isinstance(value, list):
                base[key] = "\n".join(str(v) for v in value if v is not None).rstrip()
            else:
                base[key] = value
    for key, value in overrides.items():
        if key in base and value is not None:
            if key == "test" and isinstance(value, list):
                value = "\n".join(str(v) for v in value if v is not None).rstrip()
            base[key] = value
    if base["test_setup_code"] is None:
        base["test_setup_code"] = ""
    return base


def _digits_only_task_id(task_id: str) -> str:
    match = re.search(r"(\d+)\s*$", str(task_id))
    return match.group(1) if match else str(task_id)


def _extract_python_signature(code: str) -> Optional[str]:
    for line in code.splitlines():
        stripped = line.strip()
        if stripped.startswith("def "):
            return stripped
    return None


def extract_fn_name_from_start_code(
    start_code: str,
    *,
    language: Optional[str] = None,
) -> Optional[str]:
    """Extract the target function name from ``start_code``."""
    text = (start_code or "").replace("\r\n", "\n").replace("\r", "\n")
    lang = (language or "").strip().lower()
    if lang in {"go", "golang"}:
        match = re.search(r"(?m)^\s*func\s+(?:\([^)]*\)\s*)?([A-Za-z_]\w*)\s*\(", text)
        if match:
            return match.group(1)
        return None
    if lang == "python":
        match = re.search(r"(?m)^\s*(?:async\s+)?def\s+([A-Za-z_]\w*)\s*\(", text)
        if match:
            return match.group(1)
        return None
    match = re.search(r"(?m)^\s*(?:func|def)\s+([A-Za-z_]\w*)\s*\(", text)
    return match.group(1) if match else None


def extract_fn_def_from_start_code(
    start_code: str,
    *,
    language: Optional[str] = None,
) -> Optional[str]:
    """Extract a one-line (or brace-closed) signature from ``start_code``."""
    text = (start_code or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return None
    lang = (language or "").strip().lower()
    lines = text.splitlines()

    if lang in {"go", "golang"}:
        for i, line in enumerate(lines):
            if re.match(r"^\s*func\s+", line):
                chunk = [line.rstrip()]
                joined = "\n".join(chunk)
                j = i + 1
                while "{" not in joined and j < len(lines):
                    chunk.append(lines[j].rstrip())
                    joined = "\n".join(chunk)
                    j += 1
                if "{" in joined:
                    return joined[: joined.find("{") + 1].rstrip()
                return chunk[0].rstrip()
        return None

    if lang == "python":
        for line in lines:
            if re.match(r"^\s*(?:async\s+)?def\s+", line):
                return line.strip()
        return None

    for line in reversed(lines):
        if line.strip():
            return line.strip()
    return None


def sync_fn_fields_from_start_code(
    meta: Dict[str, Any],
    *,
    language: Optional[str],
    start_code: Optional[str] = None,
) -> Dict[str, Any]:
    """Set ``fn_def`` / ``fn_name`` from ``start_code`` when present."""
    out = dict(meta or {})
    sc = start_code if start_code is not None else out.get("start_code")
    sc_text = str(sc or "")
    if not sc_text.strip():
        return out
    out["start_code"] = sc_text if sc_text.endswith("\n") else sc_text + "\n"
    fn_def = extract_fn_def_from_start_code(sc_text, language=language)
    fn_name = extract_fn_name_from_start_code(sc_text, language=language)
    if fn_def:
        out["fn_def"] = fn_def
    if fn_name:
        out["fn_name"] = fn_name
    return out


def extract_start_code(language: str, solution_code: str) -> str:
    lang = (language or "").strip().lower()
    code = (solution_code or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not code:
        return ""
    if lang == "python":
        return _extract_python_start_code(code)
    if lang in {"go", "golang"}:
        return _extract_go_start_code(code)
    return code.splitlines()[0].rstrip() + "\n" if "\n" in code else code


def _extract_python_start_code(code: str) -> str:
    lines = code.splitlines()
    def_idx = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*def\s+\w+\s*\(", line):
            def_idx = i
            break
    if def_idx is None:
        return code

    j = def_idx + 1
    while j < len(lines) and not lines[j].strip():
        j += 1
    if j >= len(lines):
        return "\n".join(lines[: def_idx + 1]).rstrip() + "\n"

    first_body = lines[j].lstrip()
    triple = None
    if first_body.startswith('"""'):
        triple = '"""'
    elif first_body.startswith("'''"):
        triple = "'''"
    if triple is None:
        return "\n".join(lines[: def_idx + 1]).rstrip() + "\n"

    doc_end = j
    if first_body.count(triple) < 2:
        for k in range(j + 1, len(lines)):
            if triple in lines[k]:
                doc_end = k
                break
    return "\n".join(lines[: doc_end + 1]).rstrip() + "\n"


def _extract_go_start_code(code: str) -> str:
    func_match = re.search(r"(?m)^\s*func\s+\w+.*\{", code)
    if func_match:
        brace_pos = code.find("{", func_match.start())
        if brace_pos != -1:
            return code[: brace_pos + 1].rstrip() + "\n"
    func_pos = code.find("func ")
    if func_pos == -1:
        return ""
    brace_pos = code.find("{", func_pos)
    if brace_pos == -1:
        return ""
    return code[: brace_pos + 1].rstrip() + "\n"
