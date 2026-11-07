from __future__ import annotations

import concurrent.futures
import json
import logging
import re
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from defection_agents.agents import (
    agent_system_prompt,
    build_gpt_oss_llm,
    make_sampler,
    make_sampling_reviewer,
    make_translation_reviewer,
    make_translator,
)
from defection_agents.config import DatasetConfig, LLMConfig, PipelineConfig, load_config
from defection_agents.data import (
    TaskInstance,
    TestSpec,
    _official_meta,
    extract_start_code,
    load_dataset,
    sync_fn_fields_from_start_code,
)
from defection_agents.execution import ExecutionResult, ExecutionRunner
from defection_agents.differential import (
    DifferentialRunner,
    InputCase,
    build_verified_cases,
    cases_from_input_vectors,
    deduplicate_input_cases,
    evaluate_candidate_results,
    extract_python_assert_cases,
    generate_deterministic_cases,
    has_blocking_reference_mismatch,
)
from defection_agents.llm_clients import OllamaClient, OpenAICompatClient
from defection_agents.prompt import PromptBuilder
from defection_agents.provenance import JsonlLedger, prepare_run_manifest, sidecar_path
from defection_agents.secrets import resolve_workdir_path
from defection_agents.storage import (
    DefectionRecord,
    StorageWriter,
    artifact_group,
    count_task_samples,
    load_rows_from_disk,
    next_row_idx,
    save_rows_to_disk,
    task_sample_key,
    validate_dataset_rows,
)
from defection_agents.test_quality import audit_test_translation
from defection_agents.solution_identity import annotate_solution_duplicates, solution_identity
from defection_agents.run_report import write_run_report
from defection_agents.go_ast import GoAstAnalyzer
from defection_agents.sampler_audit import audit_agent_transformation, agent_only_candidate_policy
from defection_agents.utils import (
    extract_code_snippet,
    merge_with_start_code,
    parse_json_blob,
)
from defection_agents.translation_cache import TranslationCache


LOGGER = logging.getLogger(__name__)

_STEP_WRITER: Optional[Callable[[str], None]] = None
_PROGRESS_CALLBACK: Optional[Callable[[int, int], None]] = None


def set_pipeline_reporters(
    *,
    step_writer: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> None:
    """Configure optional CLI writers for pipeline logs and progress."""
    global _STEP_WRITER, _PROGRESS_CALLBACK
    _STEP_WRITER = step_writer
    _PROGRESS_CALLBACK = progress_callback


def _sample_k_tag(sample_k: int, k_samples: int) -> str:
    return f"k={sample_k}/{k_samples}"


def _step(message: str) -> None:
    """Print a single pipeline status line."""
    now = datetime.now()
    line = f"[{now:%Y-%m-%d %H:%M:%S},{now.microsecond // 1000:03d}] {message}"
    if _STEP_WRITER is not None:
        _STEP_WRITER(line)
    else:
        print(line, flush=True)


def _progress(completed: int, total: int) -> None:
    if _PROGRESS_CALLBACK is not None:
        _PROGRESS_CALLBACK(completed, total)


def _coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _adapter_probe_passes_gate(probe: Optional[Dict[str, Any]]) -> bool:
    """A configured probe is acceptable only when the deterministic check approved it."""
    if not probe:
        return True
    return _coerce_bool(probe.get("approved"))


def _adapter_probe_has_value_mismatch(probe: Optional[Dict[str, Any]]) -> bool:
    failures = probe.get("failures") if isinstance(probe, dict) else []
    if not isinstance(failures, list):
        return False
    return any(
        isinstance(item, dict)
        and str(item.get("target_status") or "") == "pass"
        and item.get("result_match") is False
        for item in failures
    )


def _contains_complex_value(value: Any) -> bool:
    if isinstance(value, complex):
        return True
    if isinstance(value, dict):
        return any(_contains_complex_value(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_complex_value(item) for item in value)
    return False


def _cases_require_complex_protocol(cases: List[InputCase]) -> bool:
    return any(_contains_complex_value(case.args) for case in cases)


def _translation_repair_feedback(
    review: Dict[str, Any],
    execution: ExecutionResult,
    adapter_probe: Optional[Dict[str, Any]],
) -> str:
    """Give the next agent one ordered, machine-readable repair target."""
    if execution.status != "pass":
        focus = "reference_solution_or_translated_tests_execution"
    elif not _adapter_probe_passes_gate(adapter_probe):
        focus = (
            "translated_reference_solution_semantics"
            if _adapter_probe_has_value_mismatch(adapter_probe)
            else "json_adapter_only"
        )
    elif str(review.get("reason_code") or "").startswith("TEST_") or str(
        review.get("reason_code") or ""
    ) in {"ADDED_TEST_CASES", "ADDED_CASES_FIELD_MISSING"}:
        focus = "translated_tests_semantics"
    else:
        focus = "semantic_review"
    return json.dumps(
        {
            "repair_focus": focus,
            "reason_code": str(review.get("reason_code") or "TRANSLATION_REJECTED"),
            "reviewer_feedback": str(review.get("feedback") or ""),
            "execution": {
                "status": execution.status,
                "feedback": execution.feedback(),
            },
            "adapter_probe": adapter_probe or {},
            "instruction": (
                "Fix the repair_focus first. Do not infer an adapter failure when "
                "the adapter probe was not run because reference execution failed. "
                "When the adapter successfully calls the target but returned values "
                "differ from the Python oracle, repair the translated reference "
                "solution semantics rather than the JSON protocol. Preserve "
                "oracle-visible ordering and value shapes exactly."
            ),
        },
        ensure_ascii=False,
        indent=2,
    )


def _reference_solution_error_guidance(execution: ExecutionResult) -> Dict[str, Any]:
    """Classify reference execution failures into language-neutral repair actions."""
    feedback = execution.feedback()
    lower = feedback.lower()
    tags: List[str] = []
    actions: List[str] = []
    category = "runtime_or_test_failure"

    def add_tag(tag: str) -> None:
        if tag not in tags:
            tags.append(tag)

    def add_action(action: str) -> None:
        if action not in actions:
            actions.append(action)

    if re.search(
        r"unbound identifier|undefined|not defined|nameerror|cannot find symbol|"
        r"undeclared|unknown identifier|unresolved",
        lower,
    ):
        category = "missing_or_unknown_symbol"
        add_tag("symbol_resolution")
        add_action(
            "Find the unknown name in the current solution and replace it with a "
            "defined helper, a correctly scoped local binding, or a standard-library "
            "function available in the configured runtime."
        )
    if re.search(
        r"syntax|parse|unexpected|unterminated|missing .*delimiter|"
        r"compile|compilation|reader",
        lower,
    ):
        category = "syntax_or_compile_error"
        add_tag("syntax")
        add_action(
            "Repair syntax first: balance delimiters, keep definitions at valid "
            "locations, and return a complete source file that the target runtime can load."
        )
    if re.search(
        r"no such file|cannot open module|module .*not found|importerror|"
        r"modulenotfound|package .*not found|cannot find module|library .*not found",
        lower,
    ):
        category = "missing_dependency"
        add_tag("dependencies")
        add_action(
            "Remove nonstandard imports or dependencies unless they are part of the "
            "configured runtime; inline the small helper logic when needed."
        )
    if re.search(
        r"contract violation|typeerror|expected|given|arity|wrong number of "
        r"arguments|argument|parameter",
        lower,
    ):
        category = "type_or_call_shape_mismatch"
        add_tag("call_shape")
        add_action(
            "Check the public function signature and every helper call; preserve the "
            "entry point and adapt internal value shapes instead of changing the tests."
        )
    if re.search(
        r"assert|expected|actual|returned|returns|wrong|incorrect|mismatch|"
        r"check-equal|equal\?",
        lower,
    ):
        if category == "runtime_or_test_failure":
            category = "semantic_or_expected_value_mismatch"
        add_tag("semantics")
        add_action(
            "Compare the failing expected and actual values, then fix the algorithm or "
            "data representation while preserving the original Python task semantics."
        )
    if re.search(r"float|inexact|exact|integer|rational|number|nan|infinity", lower):
        add_tag("numeric_representation")
        add_action(
            "Normalize numeric behavior deliberately: preserve integer results when the "
            "source semantics require integers, and avoid non-finite values in observable output."
        )
    if re.search(
        r"list|array|vector|tuple|hash|map|dict|object|string|character|char|"
        r"boolean|bool|regexp|regex",
        lower,
    ):
        add_tag("data_representation")
        add_action(
            "Check conversions between source-language containers and target-language "
            "containers; preserve ordering, nesting, string/character boundaries, and boolean values."
        )
    if not actions:
        add_action(
            "Use the execution feedback as the primary signal, make the smallest source "
            "change that can make the translated tests pass, and avoid rewriting accepted artifacts."
        )

    return {
        "category": category,
        "tags": tags,
        "feedback_excerpt": feedback[:2000],
        "actions": actions,
        "general_rules": [
            "Repair only the reference solution source.",
            "Do not edit the translated prompt, tests, adapter, entry point, filenames, or public signature.",
            "Prefer small local fixes over a broad rewrite unless the source is structurally invalid.",
            "Do not add printing, examples, filesystem access, network access, or a main demo.",
        ],
    }


def _short_text(value: Any, limit: int = 500) -> str:
    text = str(value or "")
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def _count_values(items: List[Dict[str, Any]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for item in items:
        value = str(item.get(key) or "")
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _differential_failure_summary(
    *,
    cases: List[InputCase],
    records: List[Dict[str, Any]],
    python_results: List[Dict[str, Any]],
    target_results: List[Dict[str, Any]],
    target_language: str,
) -> Dict[str, Any]:
    """Summarize zero-verified differential failures without target-language rules."""
    if not cases:
        primary = "NO_EXTRACTABLE_DIFFERENTIAL_CASES"
    elif not target_results:
        primary = "TARGET_DIFFERENTIAL_EXECUTION_NOT_CONFIGURED"
    else:
        verified = [record for record in records if record.get("behavior_match")]
        blocking = [
            record
            for record in records
            if record.get("blocking") and not record.get("behavior_match")
        ]
        python_passes = sum(1 for item in python_results if item.get("status") == "pass")
        target_passes = sum(1 for item in target_results if item.get("status") == "pass")
        if blocking:
            primary = "REQUIRED_CASE_MISMATCH"
        elif verified:
            primary = "HAS_VERIFIED_CASES"
        elif python_passes == 0:
            primary = "PYTHON_ORACLE_NO_SUCCESSFUL_CASES"
        elif target_passes == 0:
            primary = "TARGET_REFERENCE_NO_SUCCESSFUL_CASES"
        else:
            primary = "TARGET_REFERENCE_RESULT_OR_MUTATION_MISMATCH"

    examples = [
        {
            "case_id": record.get("case_id"),
            "origin": record.get("origin"),
            "args_json": record.get("args_json"),
            "python_status": record.get("python_status"),
            "python_result_json": record.get("python_result_json"),
            "target_status": record.get("target_reference_status"),
            "target_result_json": record.get("target_reference_result_json"),
            "target_reason_code": record.get("target_reference_reason_code"),
            "python_error": _short_text(record.get("python_error"), 240),
            "target_error": _short_text(record.get("target_reference_error"), 240),
            "result_match": record.get("result_match"),
            "args_after_match": record.get("args_after_match"),
            "python_args_after_json": record.get("python_args_after_json"),
            "target_args_after_json": record.get("target_reference_args_after_json"),
            "blocking": record.get("blocking"),
            "verification_status": record.get("verification_status"),
        }
        for record in records
        if not record.get("behavior_match")
    ][:5]
    return {
        "primary_reason_code": primary,
        "target_language": target_language,
        "case_count": len(cases),
        "record_count": len(records),
        "verified_count": sum(1 for record in records if record.get("behavior_match")),
        "blocking_mismatch_count": sum(
            1
            for record in records
            if record.get("blocking") and not record.get("behavior_match")
        ),
        "case_origins": _count_values(
            [{"origin": case.origin} for case in cases], "origin"
        ),
        "python_status_counts": _count_values(python_results, "status"),
        "target_status_counts": _count_values(target_results, "status"),
        "target_reason_code_counts": _count_values(target_results, "error_code"),
        "examples": examples,
        "repair_guidance": [
            "Preserve the public entry point and input/output semantics exactly.",
            "Use the Python oracle result as the behavioral source of truth.",
            "If target execution fails, repair only the translated reference solution or protocol adapter.",
            "If results differ, revise the algorithm, ordering, or value-shape handling without hard-coding cases.",
            "Preserve oracle-visible list/string ordering exactly; do not sort or use set/hash conversions unless the source semantics do.",
            "Keep tests deterministic and do not add new requirements.",
        ],
    }


def _gpt_oss_agent_chat(
    openai_client: OpenAICompatClient,
    *,
    model: str,
    agent: Any,
    user_content: str,
    expected_output: str,
    max_tokens: int = 2048,
) -> str:
    """Call gpt-oss directly instead of CrewAI for structured JSON reviews."""
    system = agent_system_prompt(agent, json_hint=expected_output)
    try:
        return openai_client.chat(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user_content},
            ],
            temperature=0.0,
            max_tokens=max_tokens,
        )
    except Exception as exc:  # pylint: disable=broad-except
        LOGGER.debug("gpt-oss agent chat failed: %s", exc)
        return ""


def _extract_required_signature(
    start_code: str,
    *,
    language: Optional[str] = None,
    entry_point: Optional[str] = None,
) -> str:
    """Pull the target function signature line(s) from start_code."""
    text = (start_code or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ""
    lang = (language or "").strip().lower()
    lines = text.splitlines()

    if lang in {"go", "golang"}:
        for i, line in enumerate(lines):
            if re.match(r"^\s*func\s+", line):
                # Include through the opening brace on this or following lines.
                chunk = [line.rstrip()]
                joined = "\n".join(chunk)
                j = i + 1
                while "{" not in joined and j < len(lines):
                    chunk.append(lines[j].rstrip())
                    joined = "\n".join(chunk)
                    j += 1
                if "{" in joined:
                    return joined[: joined.find("{") + 1].rstrip() + "\n"
                return chunk[0] + "\n"
        if entry_point:
            return f"func {entry_point}("
        return ""

    if lang == "python":
        for line in lines:
            if re.match(r"^\s*(?:async\s+)?def\s+", line):
                return line.rstrip() + "\n"
        if entry_point:
            return f"def {entry_point}("
        return ""

    # Generic fallback: last non-empty line of start_code.
    for line in reversed(lines):
        if line.strip():
            return line.rstrip() + "\n"
    return ""


SOURCE_LANGUAGE_BY_DATASET = {
    "humaneval": "python",
    "mbpp": "python",
    "livecodebench": "python",
    "humaneval_java": "java",
}


def _should_skip_translation(
    *,
    enabled: bool,
    source_language: str,
    target_language: str,
) -> bool:
    if not enabled:
        return True
    source = source_language.strip().lower()
    target = target_language.strip().lower()
    if source == target:
        # Humaneval/MBPP are Python-native; still run translation to normalize
        # prompts into TASK FORMULATION / EXAMPLES / FUNCTION SIGNATURE sections.
        return False
    return False


def _translated_test_kind(target_language: str, original_kind: str) -> str:
    lang = (target_language or "").strip().lower()
    if lang in {"go", "golang", "python"}:
        return "script"
    return original_kind


def _complete_reference_solution(task: TaskInstance) -> str:
    """Full reference solution: Defection ``meta.start_code`` + answer body."""
    raw = task.answer or (
        task.canonical_solutions[0] if task.canonical_solutions else ""
    )
    start_code = (task.meta or {}).get("start_code") or ""
    return merge_with_start_code(
        raw, start_code=start_code, language=task.language
    ).strip()


@dataclass
class TranslatedArtifacts:
    prompt: str
    solution: str
    tests: str
    language: str
    source_language: str
    test_kind: str
    entry_point: Optional[str]
    test_command: Optional[str] = None
    test_workdir: Optional[str] = None
    test_environment: Dict[str, str] = field(default_factory=dict)
    solution_filename: Optional[str] = None
    test_filename: Optional[str] = None
    adapter: str = ""
    adapter_filename: Optional[str] = None
    case_command: Optional[str] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    # Exact prompts submitted to the translation LLM (filled, not templates).
    submitted_prompts: Dict[str, Any] = field(default_factory=dict)
    review_feedback: str = ""
    test_translation_audit: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SampledCandidate:
    model_output: str
    raw_model_output: str
    execution: ExecutionResult
    all_tries_correct: bool = False
    attempts: int = 1
    review_feedback: str = ""
    go_ast_analysis: Dict[str, Any] = field(default_factory=dict)
    sampler_transformation_analysis: Dict[str, Any] = field(default_factory=dict)
    candidate_policy_analysis: Dict[str, Any] = field(default_factory=dict)
    differential_execution_status: str = "not_available"
    differential_test_results: List[Dict[str, Any]] = field(default_factory=list)
    final_correctness_status: str = "unverified"


class AgenticDefectionPipeline:
    """CrewAI multi-agent Defection reproduction."""

    def __init__(
        self,
        config: PipelineConfig,
        *,
        repo_root: Path,
        task_filter: Optional[List[str]] = None,
    ):
        self.config = config
        self.repo_root = Path(repo_root).resolve()
        self.package_root = Path(__file__).resolve().parents[2]
        # Prefer mounting the repo root so the shared Docker image / workspace work.
        self.project_root = self.repo_root if (self.repo_root / "Dockerfile").exists() else self.package_root

        workspace = resolve_workdir_path(config.workspace, repo_root=self.package_root)
        self.execution_runner = ExecutionRunner(
            timeout_seconds=config.execution_timeout,
            workspace=workspace,
            backend=config.execution.backend,
            docker_image=config.execution.image,
            docker_memory=config.execution.memory,
            docker_cpus=config.execution.cpus,
            docker_network=config.execution.network,
            project_root=self.project_root,
        )
        self.differential_runner = DifferentialRunner(
            self.execution_runner,
            case_timeout_seconds=config.differential_testing.case_timeout_seconds,
        )
        self.go_ast_analyzer = GoAstAnalyzer(self.execution_runner)

        self.openai_client = OpenAICompatClient(
            base_url=config.openai.base_url,
            api_key=config.openai.api_key,
            api_key_path=config.openai.api_key_path,
            repo_root=self.project_root,
            timeout_seconds=config.openai.timeout_seconds,
            reasoning_effort=config.openai.reasoning_effort,
            include_reasoning=config.openai.include_reasoning,
        )
        reviewer_cfg = config.reviewer_openai or config.openai
        self.reviewer_client = OpenAICompatClient(
            base_url=reviewer_cfg.base_url,
            api_key=reviewer_cfg.api_key,
            api_key_path=reviewer_cfg.api_key_path,
            repo_root=self.project_root,
            timeout_seconds=reviewer_cfg.timeout_seconds,
            reasoning_effort=reviewer_cfg.reasoning_effort,
            include_reasoning=reviewer_cfg.include_reasoning,
        )
        self.ollama_client = OllamaClient(
            host=config.ollama.host,
            timeout_seconds=config.ollama.timeout_seconds,
            pull_timeout_seconds=config.ollama.pull_timeout_seconds,
            auto_pull=config.ollama.auto_pull,
        )

        self.gpt_oss_llm = build_gpt_oss_llm(
            config.openai,
            model=config.prompt_translation.model,
            temperature=0.0,
            max_tokens=8192,
            repo_root=self.project_root,
        )

        # Do not attach CrewAI tools to gpt-oss agents: native tool-calling on this
        # endpoint often returns empty content and aborts the run. Execution /
        # schema checks are performed by the orchestrator and injected into prompts.
        self.translator = make_translator(self.gpt_oss_llm)
        self.translation_reviewer = make_translation_reviewer(self.gpt_oss_llm)
        self.sampler = make_sampler(self.gpt_oss_llm)
        self.sampling_reviewer = make_sampling_reviewer(self.gpt_oss_llm)

        cache_cfg = config.prompt_translation.cache_path
        cache_path = (
            resolve_workdir_path(cache_cfg, repo_root=self.package_root)
            if cache_cfg
            else None
        )
        self.translation_cache = TranslationCache(cache_path)
        self.adapter_template: Optional[str] = None
        runtime_cfg = config.target_runtime
        if runtime_cfg is not None and runtime_cfg.adapter_template_path:
            template_path = resolve_workdir_path(
                runtime_cfg.adapter_template_path, repo_root=self.package_root
            )
            self.adapter_template = Path(template_path).read_text(encoding="utf-8")
        self.run_manifest: Dict[str, Any] = {}
        self.task_ledger: Optional[JsonlLedger] = None
        self.attempt_ledger: Optional[JsonlLedger] = None
        self.translation_ledger: Optional[JsonlLedger] = None
        self.test_case_ledger: Optional[JsonlLedger] = None
        self._differential_suite_cache: Dict[tuple[str, str], List[Dict[str, Any]]] = {}
        self._progress_completed = 0
        self._progress_total = 0
        self.task_filter = {
            str(item).strip().lower() for item in (task_filter or []) if str(item).strip()
        }

    def _progress_units_per_task(self) -> int:
        if self.config.hallucinations_only:
            return max(self.config.k_samples, self.config.agent_retries.sampling_max_retries)
        return 1

    def _advance_progress(self, amount: int = 1) -> None:
        self._progress_completed += max(0, int(amount))
        _progress(self._progress_completed, self._progress_total)

    def _record_task_event(self, **event: Any) -> None:
        if self.task_ledger is not None:
            self.task_ledger.append({"run_id": self.run_manifest["run_id"], **event})

    def _record_attempt(self, **event: Any) -> None:
        if self.attempt_ledger is not None:
            self.attempt_ledger.append({"run_id": self.run_manifest["run_id"], **event})

    def _record_translation_attempt(self, **event: Any) -> None:
        if self.translation_ledger is not None:
            self.translation_ledger.append(
                {"run_id": self.run_manifest["run_id"], **event}
            )

    def _record_test_case(self, **event: Any) -> None:
        if self.test_case_ledger is not None:
            self.test_case_ledger.append(
                {"run_id": self.run_manifest["run_id"], **event}
            )

    def run(self) -> Path:
        k_samples = int(self.config.k_samples)
        output_path = resolve_workdir_path(
            self.config.output_dataset, repo_root=self.package_root
        )
        self.run_manifest, resumed = prepare_run_manifest(
            output_path=output_path,
            config=self.config,
            project_root=self.project_root,
        )
        self.task_ledger = JsonlLedger(
            sidecar_path(output_path, "task_outcomes.jsonl"), resume=resumed
        )
        self.attempt_ledger = JsonlLedger(
            sidecar_path(output_path, "sample_attempts.jsonl"), resume=resumed
        )
        self.translation_ledger = JsonlLedger(
            sidecar_path(output_path, "translation_attempts.jsonl"), resume=resumed
        )
        self.test_case_ledger = JsonlLedger(
            sidecar_path(output_path, "test_cases.jsonl"), resume=resumed
        )
        _step(
            f"run_id={self.run_manifest['run_id']} "
            f"fingerprint={self.run_manifest['experiment_fingerprint']}"
        )
        checkpoint_rows: List[Dict[str, Any]] = load_rows_from_disk(output_path)
        sample_counts = count_task_samples(checkpoint_rows)
        next_idx = next_row_idx(checkpoint_rows)
        if checkpoint_rows:
            complete_tasks = sum(1 for count in sample_counts.values() if count >= k_samples)
            _step(
                f"checkpoint loaded rows={len(checkpoint_rows)} "
                f"complete_tasks={complete_tasks} path={output_path}"
            )

        dataset_runs = [
            (
                dataset_cfg,
                [
                    task for task in load_dataset(dataset_cfg, self.project_root)
                    if not self.task_filter
                    or f"{task.dataset}/{task.task_id}".lower() in self.task_filter
                ],
                PromptBuilder(dataset_cfg, self.project_root),
            )
            for dataset_cfg in self.config.datasets
        ]
        if self.task_filter:
            preview = ", ".join(sorted(self.task_filter)[:10])
            _step(
                f"task_filter count={len(self.task_filter)} preview={preview}"
            )
        task_progress_units = self._progress_units_per_task()
        total_runs = sum(
            len(tasks) * len(self.config.eval_models) * task_progress_units
            for _, tasks, _ in dataset_runs
        )
        if self.task_filter and total_runs == 0:
            raise ValueError(
                "Task filter did not match any configured tasks: "
                + ", ".join(sorted(self.task_filter))
            )
        self._progress_completed = 0
        self._progress_total = total_runs
        _progress(self._progress_completed, self._progress_total)

        for dataset_cfg, tasks, prompt_builder in dataset_runs:
            _step(f"dataset={dataset_cfg.name} tasks={len(tasks)}")
            for task in tasks:
                for eval_model in self.config.eval_models:
                    started_progress = self._progress_completed
                    key = task_sample_key(
                        {
                            "dataset": task.dataset,
                            "task_id": task.task_id,
                            "model": eval_model.name,
                        }
                    )
                    existing = int(sample_counts.get(key, 0))
                    if existing >= k_samples:
                        _step(
                            f"task {task.dataset}/{task.task_id} model={eval_model.name} "
                            f"checkpoint skip ({existing}/{k_samples} samples)"
                        )
                        missing = task_progress_units - (
                            self._progress_completed - started_progress
                        )
                        if missing > 0:
                            self._advance_progress(missing)
                        self._record_task_event(
                            dataset=task.dataset,
                            task_id=task.task_id,
                            model=eval_model.name,
                            status="checkpoint_complete",
                            expected_samples=k_samples,
                            stored_samples=existing,
                        )
                        continue

                    samples_needed = k_samples - existing
                    _step(
                        f"task {task.dataset}/{task.task_id} model={eval_model.name} starting "
                        f"({existing}/{k_samples} samples on disk)"
                    )
                    try:
                        records = self._process_task(
                            task=task,
                            dataset_cfg=dataset_cfg,
                            prompt_builder=prompt_builder,
                            eval_model=eval_model,
                            idx=next_idx,
                            samples_needed=samples_needed,
                            samples_already=existing,
                        )
                    except Exception as exc:  # pylint: disable=broad-except
                        _step(
                            f"task {task.dataset}/{task.task_id} model={eval_model.name} "
                            f"FAILED: {exc}"
                        )
                        LOGGER.exception(
                            "Failed task dataset=%s task_id=%s model=%s",
                            task.dataset,
                            task.task_id,
                            eval_model.name,
                        )
                        missing = task_progress_units - (
                            self._progress_completed - started_progress
                        )
                        if missing > 0:
                            self._advance_progress(missing)
                        self._record_task_event(
                            dataset=task.dataset,
                            task_id=task.task_id,
                            model=eval_model.name,
                            status="pipeline_error",
                            reason_code="UNHANDLED_TASK_ERROR",
                            reason=str(exc),
                            expected_samples=k_samples,
                            stored_samples=existing,
                        )
                        continue
                    if not records:
                        _step(
                            f"task {task.dataset}/{task.task_id} model={eval_model.name} skipped"
                        )
                        missing = task_progress_units - (
                            self._progress_completed - started_progress
                        )
                        if missing > 0:
                            self._advance_progress(missing)
                        continue

                    new_rows = [record.to_row() for record in records]
                    new_row_issues = validate_dataset_rows(new_rows)
                    if new_row_issues:
                        preview = "; ".join(new_row_issues[:10])
                        _step(
                            f"task {task.dataset}/{task.task_id} model={eval_model.name} "
                            f"rows rejected before checkpoint: {preview}"
                        )
                        self._record_task_event(
                            dataset=task.dataset,
                            task_id=task.task_id,
                            model=eval_model.name,
                            status="rejected_before_checkpoint",
                            reason_code="INVALID_DATASET_ROWS",
                            reason=preview,
                            expected_samples=k_samples,
                            stored_samples=existing,
                            rejected_samples=len(new_rows),
                        )
                        missing = task_progress_units - (
                            self._progress_completed - started_progress
                        )
                        if missing > 0:
                            self._advance_progress(missing)
                        continue
                    checkpoint_rows.extend(new_rows)
                    annotate_solution_duplicates(checkpoint_rows)
                    sample_counts[key] = existing + len(new_rows)
                    next_idx += len(new_rows)
                    save_rows_to_disk(output_path, checkpoint_rows)
                    _step(
                        f"checkpoint saved rows={len(checkpoint_rows)} "
                        f"(+{len(new_rows)} for {task.dataset}/{task.task_id} "
                        f"model={eval_model.name}) path={output_path}"
                    )

                    flag = (
                        "hallucinations_only"
                        if self.config.hallucinations_only
                        else f"k_samples={len(records)}"
                    )
                    _step(
                        f"task {task.dataset}/{task.task_id} model={eval_model.name} "
                        f"done ({flag})"
                    )
                    self._record_task_event(
                        dataset=task.dataset,
                        task_id=task.task_id,
                        model=eval_model.name,
                        status=(
                            "complete"
                            if sample_counts[key] >= k_samples
                            else "partial_samples"
                        ),
                        expected_samples=k_samples,
                        stored_samples=sample_counts[key],
                        new_samples=len(new_rows),
                    )
                    missing = task_progress_units - (
                        self._progress_completed - started_progress
                    )
                    if missing > 0:
                        self._advance_progress(missing)

        partial_keys = {
            key: count
            for key, count in sample_counts.items()
            if 0 < count < k_samples
        }
        if partial_keys and not self.config.allow_partial_samples:
            details = ", ".join(
                f"{dataset}/{task_id}/{model}={count}/{k_samples}"
                for (dataset, task_id, model), count in sorted(partial_keys.items())
            )
            raise ValueError(f"Partial sample publication is disabled: {details}")
        if partial_keys:
            _step(
                f"dataset partial_samples_allowed={len(partial_keys)} "
                f"policy=allow_partial_samples"
            )
        annotate_solution_duplicates(checkpoint_rows)
        composed_rows = self._compose_and_review_dataset(checkpoint_rows)
        written = save_rows_to_disk(output_path, composed_rows)
        report_json, report_md = write_run_report(output_path, composed_rows)
        _step(f"write ok rows={len(composed_rows)} path={written}")
        _step(f"report written json={report_json} markdown={report_md}")
        _progress(total_runs, total_runs)
        return written

    def _process_task(
        self,
        *,
        task: TaskInstance,
        dataset_cfg: DatasetConfig,
        prompt_builder: PromptBuilder,
        eval_model: LLMConfig,
        idx: int,
        samples_needed: Optional[int] = None,
        samples_already: int = 0,
    ) -> List[DefectionRecord]:
        translated = self._translate_with_review(task)
        if translated is None:
            LOGGER.warning(
                "Skipping task %s/%s: translation not approved",
                task.dataset,
                task.task_id,
            )
            self._record_task_event(
                dataset=task.dataset,
                task_id=task.task_id,
                model=eval_model.name,
                status="skipped",
                reason_code="TRANSLATION_NOT_APPROVED",
                reason="Translation did not pass review within the configured retry limit.",
                expected_samples=self.config.k_samples,
                stored_samples=samples_already,
            )
            return []

        translated_task = self._to_task_instance(task, translated)
        verified_cases = self._build_differential_suite(task, translated)
        if self.config.differential_testing.enabled and not verified_cases:
            failure_summary = translated.meta.get("_differential_failure_summary") or {}
            repair_reason = str(failure_summary.get("primary_reason_code") or "")
            if repair_reason in {
                "REQUIRED_CASE_MISMATCH",
                "TARGET_REFERENCE_NO_SUCCESSFUL_CASES",
                "TARGET_REFERENCE_RESULT_OR_MUTATION_MISMATCH",
            }:
                _step(
                    f"differential {task.dataset}/{task.task_id} "
                    f"{repair_reason}; requesting reference solution repair"
                )
                self._differential_suite_cache.pop((task.dataset, task.task_id), None)
                translated, verified_cases = (
                    self._repair_reference_solution_from_differential(
                        original_task=task,
                        artifacts=translated,
                        initial_summary=failure_summary,
                    )
                )
                translated_task = self._to_task_instance(task, translated)
                failure_summary = (
                    translated.meta.get("_differential_failure_summary") or {}
                )
            # Aggregate Go tests can pass even when the translated reference has
            # diverged from Python. Give the agents one complete translation loop
            # with that semantic feedback instead of permanently trusting a bad
            # cache entry or adding language-specific repair rules.
            feedback = (
                "The previous translation passed its aggregate tests, but produced zero "
                "Python↔target behavior-matching differential cases. Re-translate the "
                "prompt, reference solution, and tests from the Python source of "
                "truth. Also repair the JSON adapter if it does not call the translated "
                "entry point or violates the configured protocol. Preserve exact "
                "input/output semantics, types, edge cases, and the entry-point signature.\n\n"
                "Differential failure summary:\n"
                f"{json.dumps(failure_summary, ensure_ascii=False, indent=2)}"
            )
            if not verified_cases:
                _step(
                    f"differential {task.dataset}/{task.task_id} zero verified cases; "
                    "requesting agent re-translation"
                )
                self._differential_suite_cache.pop((task.dataset, task.task_id), None)
                replacement = self._translate_with_review(
                    task,
                    bypass_cache=True,
                    initial_feedback=feedback,
                )
                if replacement is not None:
                    translated = replacement
                    translated_task = self._to_task_instance(task, translated)
                    verified_cases = self._build_differential_suite(task, translated)
                if not verified_cases:
                    self._invalidate_translation_cache(task, translated)
        translated_task.meta["_differential_verified_cases"] = verified_cases
        if self.config.differential_testing.enabled and not verified_cases:
            blocking_mismatches = int(
                translated.meta.get("_differential_blocking_mismatches") or 0
            )
            if (
                self.config.differential_testing.allow_translated_test_fallback
                and blocking_mismatches == 0
            ):
                translated_task.meta["_differential_validation_tier"] = (
                    "translated_tests_only"
                )
                _step(
                    f"differential {task.dataset}/{task.task_id} "
                    "no verified cases; continuing with translated-tests-only tier"
                )
            else:
                LOGGER.warning(
                    "Skipping task %s/%s: no Python/target-verified differential cases",
                    task.dataset,
                    task.task_id,
                )
                self._record_task_event(
                    dataset=task.dataset,
                    task_id=task.task_id,
                    model=eval_model.name,
                    status="skipped",
                    reason_code=str(
                        (
                            translated.meta.get("_differential_failure_summary") or {}
                        ).get("primary_reason_code")
                        or "NO_VERIFIED_DIFFERENTIAL_CASES"
                    ),
                    reason=(
                        "No deterministic input case produced matching successful "
                        "results from the Python oracle and translated reference solution. "
                        + json.dumps(
                            translated.meta.get("_differential_failure_summary") or {},
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                    ),
                    expected_samples=self.config.k_samples,
                    stored_samples=samples_already,
                )
                return []
        sample_prompt = prompt_builder.build(translated_task)
        candidates = self._collect_samples(
            translated_task=translated_task,
            prompt=sample_prompt,
            eval_model=eval_model,
            samples_needed=samples_needed,
            samples_already=samples_already,
        )
        if not candidates:
            LOGGER.warning(
                "Skipping task %s/%s: no collected samples",
                task.dataset,
                task.task_id,
            )
            self._record_task_event(
                dataset=task.dataset,
                task_id=task.task_id,
                model=eval_model.name,
                status="skipped",
                reason_code="NO_ACCEPTED_SAMPLES",
                reason="No generated sample passed the sampling acceptance policy.",
                expected_samples=self.config.k_samples,
                stored_samples=samples_already,
            )
            return []

        # model_output is whatever the Sampler LLM post-processed; do not apply
        # hard-coded snippet rewrites at storage time.
        storage_start_code = (
            extract_start_code(translated_task.language, translated.solution)
            if translated.solution.strip()
            else (translated.meta.get("start_code") or "")
        )
        gt_execution = self.execution_runner.run(translated_task, translated.solution)
        pt = self.config.prompt_translation
        translation_prompts = self._normalize_submitted_translation_prompts(
            translated.submitted_prompts
            or self._build_submitted_translation_prompts(
                task=task,
                source_language=translated.source_language,
                target_language=translated.language,
                feedback="",
            )
        )
        meta = _official_meta(
            raw=sync_fn_fields_from_start_code(
                translated.meta,
                language=translated.language,
                start_code=storage_start_code or None,
            ),
            start_code=storage_start_code or None,
            model_output_model=eval_model.name,
            model_output_prompt={
                "mode": sample_prompt.mode,
                "content": sample_prompt.content,
            },
            closest_gt_model=pt.model,
            translation=translation_prompts,
        )
        # Keep fn_* aligned with the stored start_code signature/name.
        meta = sync_fn_fields_from_start_code(
            meta,
            language=translated.language,
            start_code=storage_start_code or None,
        )
        validation_tier = (translated_task.meta or {}).get(
            "_differential_validation_tier"
        )
        if validation_tier:
            meta["differential_validation_tier"] = str(validation_tier)
        records: List[DefectionRecord] = []
        for sample_offset, candidate in enumerate(candidates):
            records.append(
                DefectionRecord(
                    idx=idx + sample_offset,
                    run_id=str(self.run_manifest["run_id"]),
                    model=eval_model.name,
                    dataset=task.dataset,
                    task_id=task.task_id,
                    meta=dict(meta),
                    model_output=candidate.model_output,
                    raw_model_output=candidate.raw_model_output,
                    closest_gt=translated.solution,
                    model_output_execution=candidate.execution,
                    closest_gt_execution=gt_execution,
                    all_tries_correct=candidate.final_correctness_status == "pass",
                    hallucinated=candidate.final_correctness_status != "pass",
                    target_language=translated.language,
                    source_language=translated.source_language,
                    original=artifact_group(
                        prompt=task.prompt,
                        solution=_complete_reference_solution(task),
                        tests=task.tests.content or "",
                    ),
                    translated=artifact_group(
                        prompt=translated.prompt,
                        solution=translated.solution,
                        tests=translated.tests or "",
                    ),
                    test_translation_audit=translated.test_translation_audit,
                    solution_identity=solution_identity(
                        translated.language, candidate.model_output
                    ),
                    go_ast_analysis=candidate.go_ast_analysis,
                    sampler_transformation_analysis=candidate.sampler_transformation_analysis,
                    candidate_policy_analysis=candidate.candidate_policy_analysis,
                    differential_execution_status=candidate.differential_execution_status,
                    differential_test_results=candidate.differential_test_results,
                    final_correctness_status=candidate.final_correctness_status,
                    translation_review_feedback=translated.review_feedback or "",
                    sampling_review_feedback=candidate.review_feedback or "",
                    save_audit_logs=self.config.save_audit_logs,
                )
            )
        return records

    def _translate_with_review(
        self,
        task: TaskInstance,
        *,
        bypass_cache: bool = False,
        initial_feedback: str = "",
    ) -> Optional[TranslatedArtifacts]:
        source_language = SOURCE_LANGUAGE_BY_DATASET.get(
            task.dataset.lower(), task.language or "python"
        )
        target_language = (self.config.target_language or task.language or source_language).strip()

        if _should_skip_translation(
            enabled=self.config.prompt_translation.enabled,
            source_language=source_language,
            target_language=target_language,
        ):
            solution = _complete_reference_solution(task)
            start_code = extract_start_code(source_language, solution) or (
                task.meta or {}
            ).get("start_code")
            meta = sync_fn_fields_from_start_code(
                dict(task.meta or {}),
                language=source_language,
                start_code=start_code,
            )
            identity_audit = audit_test_translation(
                task.tests.content or "", task.tests.content or ""
            )
            identity_audit.update(
                mode="not_translated",
                errors=[],
                warnings=[],
                approved_by_static_gates=True,
            )
            return TranslatedArtifacts(
                prompt=task.prompt,
                solution=solution,
                tests=task.tests.content,
                language=source_language,
                source_language=source_language,
                test_kind=task.tests.kind,
                entry_point=meta.get("fn_name") or task.entry_point,
                meta=meta,
                submitted_prompts={},
                test_translation_audit=identity_audit,
            )

        cache_key = TranslationCache.make_key(
            task=task,
            source_language=source_language,
            target_language=target_language,
            model=self.config.prompt_translation.model,
            translate_solutions=self.config.prompt_translation.translate_solutions,
            prompt_fingerprint=self.config.prompt_translation.prompt_fingerprint(),
        )
        if not self.config.prompt_translation.enforce_translation and not bypass_cache:
            cached = self.translation_cache.get(cache_key)
            if cached:
                artifacts = self._artifacts_from_cache(cached, task=task)
                if self.adapter_template is not None:
                    artifacts.adapter = self._render_adapter_template(
                        artifacts.entry_point or task.entry_point or ""
                    )
                _step(
                    f"translate {task.dataset}/{task.task_id} "
                    f"{source_language}->{target_language} cache-hit"
                )
                return artifacts
        else:
            _step(
                f"translate {task.dataset}/{task.task_id} "
                f"{source_language}->{target_language} enforce_translation "
                "(cache bypass)"
            )

        feedback = initial_feedback
        max_retries = self.config.agent_retries.translation_max_retries
        artifacts: Optional[TranslatedArtifacts] = None
        for attempt in range(1, max_retries + 1):
            artifacts = self._run_translator(
                task=task,
                source_language=source_language,
                target_language=target_language,
                feedback=feedback,
                attempt=attempt,
            )
            exec_result = self.execution_runner.run(
                self._to_task_instance(task, artifacts),
                artifacts.solution,
            )
            if exec_result.status != "pass":
                artifacts, exec_result = self._repair_reference_solution(
                    original_task=task,
                    artifacts=artifacts,
                    initial_execution=exec_result,
                    translation_attempt=attempt,
                )
            adapter_probe = (
                self._probe_translation_adapter(task, artifacts)
                if exec_result.status == "pass"
                else {
                    "status": "not_run",
                    "approved": False,
                    "reason_code": "REFERENCE_EXECUTION_FAILED",
                    "case_count": 0,
                    "matched_count": 0,
                }
            )
            if (
                exec_result.status == "pass"
                and not adapter_probe.get("approved")
                and not _adapter_probe_has_value_mismatch(adapter_probe)
            ):
                artifacts, adapter_probe = self._repair_translation_adapter(
                    original_task=task,
                    artifacts=artifacts,
                    initial_probe=adapter_probe,
                    translation_attempt=attempt,
                )
            review = self._run_translation_review(
                artifacts=artifacts,
                original_task=task,
                execution=exec_result,
                attempt=attempt,
                adapter_probe=adapter_probe,
            )
            self._record_translation_attempt(
                dataset=task.dataset,
                task_id=task.task_id,
                source_language=source_language,
                target_language=target_language,
                attempt=attempt,
                approved=_coerce_bool(review.get("approved")),
                reason_code=str(review.get("reason_code") or (
                    "APPROVED" if review.get("approved") else "TRANSLATION_REJECTED"
                )),
                feedback=str(review.get("feedback") or ""),
                execution_status=exec_result.status,
                execution_feedback=exec_result.feedback(),
                translated_prompt=artifacts.prompt,
                translated_solution=artifacts.solution,
                translated_tests=artifacts.tests,
                translated_adapter=artifacts.adapter,
                adapter_probe=adapter_probe,
                test_translation_audit=artifacts.test_translation_audit,
            )
            if review.get("approved"):
                artifacts.review_feedback = str(review.get("feedback") or "").strip()
                _step(
                    f"translate-review {task.dataset}/{task.task_id} "
                    f"attempt={attempt}/{max_retries} approved"
                )
                self.translation_cache.put(
                    cache_key,
                    {
                        "prompt": artifacts.prompt,
                        "solution": artifacts.solution,
                        "tests": artifacts.tests,
                        "language": artifacts.language,
                        "source_language": artifacts.source_language,
                        "test_kind": artifacts.test_kind,
                        "test_command": artifacts.test_command,
                        "test_workdir": artifacts.test_workdir,
                        "test_environment": artifacts.test_environment,
                        "solution_filename": artifacts.solution_filename,
                        "test_filename": artifacts.test_filename,
                        "adapter": artifacts.adapter,
                        "adapter_filename": artifacts.adapter_filename,
                        "case_command": artifacts.case_command,
                        "entry_point": artifacts.entry_point,
                        "meta": artifacts.meta,
                        "submitted_prompts": artifacts.submitted_prompts,
                        "review_feedback": artifacts.review_feedback,
                        "test_translation_audit": artifacts.test_translation_audit,
                    },
                )
                cache_loc = self.translation_cache.path or "memory"
                _step(f"translate {task.dataset}/{task.task_id} cached ({cache_loc})")
                return artifacts
            feedback = _translation_repair_feedback(review, exec_result, adapter_probe)
            _step(
                f"translate-review {task.dataset}/{task.task_id} "
                f"attempt={attempt}/{max_retries} rejected: {feedback}"
            )
        _step(f"translate {task.dataset}/{task.task_id} failed after {max_retries} attempts")
        return None

    def _refresh_translated_solution_metadata(
        self,
        original_task: TaskInstance,
        artifacts: TranslatedArtifacts,
    ) -> None:
        """Keep metadata aligned after repairing the translated reference solution."""
        meta = dict(artifacts.meta or {})
        meta.pop("fn_def", None)
        meta.pop("fn_name", None)
        runtime = self.config.target_runtime
        start_code = ""
        if runtime is not None and runtime.signature_pattern:
            signature_match = re.search(runtime.signature_pattern, artifacts.solution)
            if signature_match:
                start_code = signature_match.group(0).rstrip() + "\n"
        if not start_code:
            start_code = extract_start_code(artifacts.language, artifacts.solution) or ""
        if not start_code.strip():
            start_code = _extract_required_signature(
                artifacts.prompt,
                language=artifacts.language,
                entry_point=original_task.entry_point,
            )
        meta = sync_fn_fields_from_start_code(
            meta,
            language=artifacts.language,
            start_code=start_code or None,
        )
        if runtime is not None:
            if start_code.strip():
                meta["fn_def"] = start_code.strip()
        if original_task.entry_point:
            meta["fn_name"] = original_task.entry_point
        artifacts.meta = meta
        artifacts.entry_point = meta.get("fn_name") or original_task.entry_point

    def _repair_reference_solution(
        self,
        *,
        original_task: TaskInstance,
        artifacts: TranslatedArtifacts,
        initial_execution: ExecutionResult,
        translation_attempt: int,
    ) -> tuple[TranslatedArtifacts, ExecutionResult]:
        """Repair only the translated reference solution after compile/runtime failure."""
        base_prompt = artifacts.submitted_prompts.get("solution_instructions")
        if not isinstance(base_prompt, str) or not base_prompt.strip():
            return artifacts, initial_execution

        execution = initial_execution
        max_retries = self.config.agent_retries.reference_solution_max_retries
        failed_versions: List[Dict[str, Any]] = []
        for repair_attempt in range(1, max_retries + 1):
            error_guidance = _reference_solution_error_guidance(execution)
            failure_history = [
                {
                    "attempt": item["attempt"],
                    "execution": item["execution"],
                    "solution": item["solution"],
                }
                for item in failed_versions
            ]
            repair_prompt = f"""{base_prompt}

Repair ONLY the translated reference solution. Keep the translated prompt,
translated tests, JSON adapter, entry point, filenames, and public function
signature unchanged. Return only the complete solution source, without markdown
fences or commentary.

Current broken translated reference solution:
{artifacts.solution}

Translated tests that the reference solution must pass:
{artifacts.tests}

Execution result:
status={execution.status}
feedback:
{execution.feedback()}

Failure analysis and repair actions:
{json.dumps(error_guidance, ensure_ascii=False, indent=2)}

Earlier failed repair versions (do not repeat them):
{json.dumps(failure_history, ensure_ascii=False, indent=2)}

Requirements:
- Preserve the original algorithm and input/output semantics.
- Use only the configured target runtime and standard libraries available there.
- Fix compile/runtime/test failures before changing behavior.
- Do not add tests, examples, printing, filesystem access, network access, or a main demo.
"""
            raw = self.openai_client.chat(
                model=self.config.prompt_translation.model,
                messages=[
                    {
                        "role": "system",
                        "content": self.config.prompt_translation.resolved_system(),
                    },
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=self.config.prompt_translation.temperature,
                max_tokens=self.config.prompt_translation.max_tokens,
            )
            repaired_solution = extract_code_snippet(
                raw, language=artifacts.language
            ).strip()
            unchanged = repaired_solution == artifacts.solution or any(
                repaired_solution == item["solution"] for item in failed_versions
            )
            if unchanged:
                execution = ExecutionResult(
                    status="fail",
                    stdout="",
                    stderr="reference solution repair repeated a previously failed version",
                )
            else:
                repaired = deepcopy(artifacts)
                repaired.solution = repaired_solution
                self._refresh_translated_solution_metadata(original_task, repaired)
                execution = self.execution_runner.run(
                    self._to_task_instance(original_task, repaired),
                    repaired.solution,
                )
                artifacts = repaired
            artifacts.submitted_prompts.setdefault(
                "reference_solution_repair_attempts", []
            ).append(repair_prompt)
            self._record_translation_attempt(
                event_type="reference_solution_repair",
                dataset=original_task.dataset,
                task_id=original_task.task_id,
                source_language=artifacts.source_language,
                target_language=artifacts.language,
                translation_attempt=translation_attempt,
                reference_solution_repair_attempt=repair_attempt,
                approved=execution.status == "pass",
                reason_code=(
                    "REFERENCE_SOLUTION_REPAIR_PASSED"
                    if execution.status == "pass"
                    else "REFERENCE_SOLUTION_REPAIR_FAILED"
                ),
                raw_model_output=raw,
                translated_solution=repaired_solution,
                execution_status=execution.status,
                execution_feedback=execution.feedback(),
            )
            _step(
                f"solution-repair {original_task.dataset}/{original_task.task_id} "
                f"attempt={repair_attempt}/{max_retries} "
                f"{'approved' if execution.status == 'pass' else 'rejected'}"
            )
            if execution.status == "pass":
                break
            failed_versions.append(
                {
                    "attempt": repair_attempt,
                    "solution": repaired_solution,
                    "execution": {
                        "status": execution.status,
                        "feedback": execution.feedback(),
                    },
                }
            )
        return artifacts, execution

    def _repair_reference_solution_from_differential(
        self,
        *,
        original_task: TaskInstance,
        artifacts: TranslatedArtifacts,
        initial_summary: Dict[str, Any],
    ) -> tuple[TranslatedArtifacts, List[Dict[str, Any]]]:
        """Repair the reference solution using oracle-vs-target mismatch evidence."""
        base_prompt = artifacts.submitted_prompts.get("solution_instructions")
        if not isinstance(base_prompt, str) or not base_prompt.strip():
            source_language = artifacts.source_language or original_task.language
            built = self._build_submitted_translation_prompts(
                task=original_task,
                source_language=source_language,
                target_language=artifacts.language,
            )
            base_prompt = built.get("solution_instructions")
        if not isinstance(base_prompt, str) or not base_prompt.strip():
            return artifacts, []

        max_retries = self.config.agent_retries.reference_solution_max_retries
        failed_versions: List[Dict[str, Any]] = []
        summary = dict(initial_summary or {})
        for repair_attempt in range(1, max_retries + 1):
            failure_history = [
                {
                    "attempt": item["attempt"],
                    "differential_summary": item["differential_summary"],
                    "execution": item["execution"],
                    "solution": item["solution"],
                }
                for item in failed_versions
            ]
            repair_prompt = f"""{base_prompt}

Repair ONLY the translated reference solution using the differential evidence
below. Keep the translated prompt, translated tests, JSON adapter, entry point,
filenames, and public function signature unchanged. Return only the complete
solution source, without markdown fences or commentary.

Current translated reference solution:
{artifacts.solution}

Translated tests that the reference solution must still pass:
{artifacts.tests}

Python-oracle vs target-reference differential failure summary:
{json.dumps(summary, ensure_ascii=False, indent=2)}

Earlier failed repair versions (do not repeat them):
{json.dumps(failure_history, ensure_ascii=False, indent=2)}

Requirements:
- Preserve the original task semantics exactly.
- Treat the Python oracle values in the differential examples as ground truth.
- When the oracle behavior looks mathematically surprising, preserve that
  behavior instead of simplifying or "correcting" the original algorithm.
- Prefer a direct, faithful translation/copy of the original reference logic
  when repeated repairs drift away from the oracle.
- Fix call-shape/arity problems by preserving the public entry point and moving
  extra state into helpers or wrappers.
- Fix result or mutation mismatches by correcting the algorithm or value-shape
  handling; do not hard-code listed cases.
- Preserve oracle-visible ordering exactly. Do not sort, deduplicate, or use
  set/hash conversions for list/string results unless the original source logic
  did so.
- Do not add tests, examples, printing, filesystem access, subprocesses,
  network access, or a main demo.
"""
            raw = self.openai_client.chat(
                model=self.config.prompt_translation.model,
                messages=[
                    {
                        "role": "system",
                        "content": self.config.prompt_translation.resolved_system(),
                    },
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=self.config.prompt_translation.temperature,
                max_tokens=self.config.prompt_translation.max_tokens,
            )
            repaired_solution = extract_code_snippet(
                raw, language=artifacts.language
            ).strip()
            unchanged = repaired_solution == artifacts.solution or any(
                repaired_solution == item["solution"] for item in failed_versions
            )
            if unchanged:
                execution = ExecutionResult(
                    status="fail",
                    stdout="",
                    stderr="differential repair repeated a previously failed version",
                )
                verified_cases: List[Dict[str, Any]] = []
            else:
                repaired = deepcopy(artifacts)
                repaired.solution = repaired_solution
                self._refresh_translated_solution_metadata(original_task, repaired)
                execution = self.execution_runner.run(
                    self._to_task_instance(original_task, repaired),
                    repaired.solution,
                )
                artifacts = repaired
                self._differential_suite_cache.pop(
                    (original_task.dataset, original_task.task_id), None
                )
                verified_cases = (
                    self._build_differential_suite(original_task, artifacts)
                    if execution.status == "pass"
                    else []
                )
                summary = dict(
                    artifacts.meta.get("_differential_failure_summary") or summary
                )
            artifacts.submitted_prompts.setdefault(
                "differential_reference_solution_repair_attempts", []
            ).append(repair_prompt)
            self._record_translation_attempt(
                event_type="differential_reference_solution_repair",
                dataset=original_task.dataset,
                task_id=original_task.task_id,
                source_language=artifacts.source_language,
                target_language=artifacts.language,
                differential_reference_solution_repair_attempt=repair_attempt,
                approved=bool(verified_cases),
                reason_code=(
                    "DIFFERENTIAL_REFERENCE_REPAIR_PASSED"
                    if verified_cases
                    else str(
                        summary.get("primary_reason_code")
                        or "DIFFERENTIAL_REFERENCE_REPAIR_FAILED"
                    )
                ),
                raw_model_output=raw,
                translated_solution=repaired_solution,
                execution_status=execution.status,
                execution_feedback=execution.feedback(),
                differential_failure_summary=summary,
            )
            _step(
                f"differential-solution-repair "
                f"{original_task.dataset}/{original_task.task_id} "
                f"attempt={repair_attempt}/{max_retries} "
                f"{'approved' if verified_cases else 'rejected'}"
            )
            if verified_cases:
                return artifacts, verified_cases
            failed_versions.append(
                {
                    "attempt": repair_attempt,
                    "solution": repaired_solution,
                    "execution": {
                        "status": execution.status,
                        "feedback": execution.feedback(),
                    },
                    "differential_summary": summary,
                }
            )
        return artifacts, []

    def _repair_translation_adapter(
        self,
        *,
        original_task: TaskInstance,
        artifacts: TranslatedArtifacts,
        initial_probe: Dict[str, Any],
        translation_attempt: int,
    ) -> tuple[TranslatedArtifacts, Dict[str, Any]]:
        """Repair only the protocol adapter, preserving accepted translation artifacts."""
        runtime = self.config.target_runtime
        base_prompt = artifacts.submitted_prompts.get("adapter_instructions")
        if runtime is None or not isinstance(base_prompt, str) or not base_prompt.strip():
            return artifacts, initial_probe

        probe = initial_probe
        max_retries = self.config.agent_retries.adapter_max_retries
        failed_versions: List[Dict[str, Any]] = []
        for repair_attempt in range(1, max_retries + 1):
            failure_history = [
                {
                    "attempt": item["attempt"],
                    "probe": item["probe"],
                    "adapter": item["adapter"],
                }
                for item in failed_versions
            ]
            repair_prompt = f"""{base_prompt}

Repair ONLY the adapter. Keep the translated task, reference solution, and tests
unchanged. Return only the complete adapter source, without markdown fences or
commentary.

Translated reference solution (read-only context):
{artifacts.solution}

Current broken adapter:
{artifacts.adapter}

Deterministic probe result:
{json.dumps(probe, ensure_ascii=False, indent=2)}

Earlier failed repair versions (do not repeat them):
{json.dumps(failure_history, ensure_ascii=False, indent=2)}

Protocol correctness requirements:
- Treat the input file as JSON data, never as target-language source code.
- Each input case is an array of positional arguments; call the entry point with
  exactly those arguments and preserve argument order.
- Accept the target JSON reader's native representation for arrays, whether it
  is a list, vector, tuple, or similar sequence, and normalize each case into a
  positional argument list before calling the entry point.
- Use the target runtime's native JSON-library representation for JSON values.
- Recursively convert every successful return value and captured post-call
  argument value into JSON-compatible primitives before writing the output.
- If the target runtime has numeric values that its JSON writer rejects
  (for example exact rationals, fractions, decimals, or integer subtypes),
  convert them to finite JSON numbers when that preserves the oracle-visible
  value; otherwise emit a caught-error record instead of crashing.
- Preserve absent/optional results as JSON null when the oracle/probe expects
  null. Do not convert an absence sentinel into an empty array/object/string;
  only encode a real boolean result as JSON false.
- The emitted document must contain only JSON null, booleans, finite numbers,
  strings, arrays, and objects; object keys and status/error fields must encode
  as JSON strings.
- Do not serialize target-language symbols, exceptions, procedures, opaque
  objects, NaN, or infinities directly. Convert errors to strings.
- If a result cannot be represented as JSON, emit a caught-error record with a
  string error and a JSON null value rather than crashing or writing partial JSON.
- Write exactly one JSON array to the output path. Do not print commentary,
  debugging text, prompts, or test traces to stdout/stderr.
- Follow the target JSON writer API exactly: if it requires an output
  port/handle, open the provided output path and pass that port/handle to the
  writer. Do not accidentally pass the result array where the output
  port/handle belongs, and do not write to stdout instead of the output path.
- Mentally trace one successful case and one caught-error case before answering.
- Do not return a source version already listed as failed above.
"""
            raw = self.openai_client.chat(
                model=self.config.prompt_translation.model,
                messages=[
                    {
                        "role": "system",
                        "content": self.config.prompt_translation.resolved_system(),
                    },
                    {"role": "user", "content": repair_prompt},
                ],
                temperature=self.config.prompt_translation.temperature,
                max_tokens=self.config.prompt_translation.max_tokens,
            )
            repaired = extract_code_snippet(raw, language=artifacts.language).strip()
            unchanged = repaired == artifacts.adapter or any(
                repaired == item["adapter"] for item in failed_versions
            )
            if unchanged:
                probe = {
                    "status": "not_run",
                    "approved": False,
                    "reason_code": "ADAPTER_REPAIR_NO_CHANGE",
                    "case_count": initial_probe.get("case_count", 0),
                    "matched_count": 0,
                    "failures": [
                        {"target_error": "agent repeated a previously failed adapter"}
                    ],
                }
            else:
                artifacts.adapter = repaired
                probe = self._probe_translation_adapter(original_task, artifacts)
            artifacts.submitted_prompts.setdefault("adapter_repair_attempts", []).append(
                repair_prompt
            )
            self._record_translation_attempt(
                event_type="adapter_repair",
                dataset=original_task.dataset,
                task_id=original_task.task_id,
                source_language=artifacts.source_language,
                target_language=artifacts.language,
                translation_attempt=translation_attempt,
                adapter_repair_attempt=repair_attempt,
                approved=bool(probe.get("approved")),
                reason_code=str(probe.get("reason_code") or "ADAPTER_REPAIR_FAILED"),
                raw_model_output=raw,
                translated_adapter=repaired,
                adapter_probe=probe,
            )
            _step(
                f"adapter-repair {original_task.dataset}/{original_task.task_id} "
                f"attempt={repair_attempt}/{max_retries} "
                f"{'approved' if probe.get('approved') else 'rejected'}"
            )
            if probe.get("approved"):
                break
            failed_versions.append(
                {
                    "attempt": repair_attempt,
                    "adapter": repaired,
                    "probe": probe,
                }
            )
        return artifacts, probe

    def _invalidate_translation_cache(
        self,
        task: TaskInstance,
        translated: TranslatedArtifacts,
    ) -> None:
        """Remove only this task's unusable translation from the shared cache."""
        key = TranslationCache.make_key(
            task=task,
            source_language=translated.source_language,
            target_language=translated.language,
            model=self.config.prompt_translation.model,
            translate_solutions=self.config.prompt_translation.translate_solutions,
            prompt_fingerprint=self.config.prompt_translation.prompt_fingerprint(),
        )
        self.translation_cache.delete(key)
        _step(f"translate {task.dataset}/{task.task_id} invalidated unusable cache entry")

    @staticmethod
    def _artifacts_from_cache(
        cached: Dict[str, Any],
        *,
        task: TaskInstance,
    ) -> TranslatedArtifacts:
        meta = cached.get("meta")
        if not isinstance(meta, dict):
            meta = dict(task.meta or {})
        language = str(cached.get("language") or task.language or "python")
        meta = sync_fn_fields_from_start_code(meta, language=language)
        submitted = cached.get("submitted_prompts")
        if not isinstance(submitted, dict):
            submitted = {}
        return TranslatedArtifacts(
            prompt=str(cached.get("prompt") or ""),
            solution=str(cached.get("solution") or ""),
            tests=str(cached.get("tests") or ""),
            language=language,
            source_language=str(
                cached.get("source_language") or task.language or "python"
            ),
            test_kind=_translated_test_kind(
                language,
                str(cached.get("test_kind") or task.tests.kind),
            ),
            entry_point=meta.get("fn_name")
            or cached.get("entry_point", task.entry_point),
            test_command=cached.get("test_command"),
            test_workdir=cached.get("test_workdir"),
            test_environment=dict(cached.get("test_environment") or {}),
            solution_filename=cached.get("solution_filename"),
            test_filename=cached.get("test_filename"),
            adapter=str(cached.get("adapter") or ""),
            adapter_filename=cached.get("adapter_filename"),
            case_command=cached.get("case_command"),
            meta=dict(meta),
            submitted_prompts=dict(submitted),
            review_feedback=str(cached.get("review_feedback") or ""),
            test_translation_audit=dict(cached.get("test_translation_audit") or {}),
        )

    def _render_adapter_template(self, entry_point: str) -> str:
        runtime = self.config.target_runtime
        solution_filename = runtime.solution_filename if runtime is not None else ""
        return (
            str(self.adapter_template or "")
            .replace("__DEFECTION_ENTRY_POINT__", entry_point)
            .replace("__DEFECTION_SOLUTION_FILENAME__", solution_filename)
        )

    def _build_submitted_translation_prompts(
        self,
        *,
        task: TaskInstance,
        source_language: str,
        target_language: str,
        feedback: str = "",
    ) -> Dict[str, Any]:
        """Build filled translation prompts as submitted to the LLM.

        ``system`` is stored once. Each ``*_instructions`` value is the filled
        user-message string (not a chat message list).
        """
        pt = self.config.prompt_translation
        system = pt.resolved_system()
        refine = ""
        if feedback:
            refine = (
                f"\n\nPrevious translation was rejected. Address this feedback:\n{feedback}\n"
            )

        prompt_user = (
            pt.resolved_prompt_instructions().format(
                source_language=source_language,
                target_language=target_language,
                entry_point=task.entry_point or "",
            )
            + refine
            + f"\n\nOriginal prompt:\n{task.prompt}\n"
        )
        submitted: Dict[str, Any] = {
            "system": system,
            "prompt_instructions": prompt_user,
            "solution_instructions": None,
            "test_instructions": None,
            "adapter_instructions": None,
        }

        if pt.translate_solutions and (task.answer or task.canonical_solutions):
            original_solution = _complete_reference_solution(task)
            submitted["solution_instructions"] = (
                pt.resolved_solution_instructions().format(
                    source_language=source_language,
                    target_language=target_language,
                    prompt=task.prompt,
                    solution=original_solution,
                    entry_point=task.entry_point or "",
                )
                + refine
            )

        if task.tests.content:
            submitted["test_instructions"] = (
                pt.resolved_test_instructions().format(
                    source_language=source_language,
                    target_language=target_language,
                    entry_point=task.entry_point or "",
                    prompt=task.prompt,
                    tests=task.tests.content,
                )
                + refine
            )
        runtime = self.config.target_runtime
        adapter_template = pt.resolved_adapter_instructions()
        if runtime is not None and adapter_template and self.adapter_template is None:
            submitted["adapter_instructions"] = (
                adapter_template.format(
                    source_language=source_language,
                    target_language=target_language,
                    entry_point=task.entry_point or "",
                    prompt=task.prompt,
                    solution_filename=runtime.solution_filename,
                    adapter_filename=runtime.adapter_filename or "adapter.txt",
                )
                + refine
            )
        return submitted

    @staticmethod
    def _normalize_submitted_translation_prompts(
        submitted: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Ensure instruction fields are plain strings (legacy chat lists → user text)."""

        def _as_user_text(value: Any) -> Optional[str]:
            if value is None:
                return None
            if isinstance(value, str):
                return value
            if isinstance(value, dict):
                content = value.get("content")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    for message in reversed(content):
                        if (
                            isinstance(message, dict)
                            and message.get("role") == "user"
                            and isinstance(message.get("content"), str)
                        ):
                            return message["content"]
            return str(value)

        return {
            "system": str(submitted.get("system") or ""),
            "prompt_instructions": _as_user_text(submitted.get("prompt_instructions")),
            "solution_instructions": _as_user_text(
                submitted.get("solution_instructions")
            ),
            "test_instructions": _as_user_text(submitted.get("test_instructions")),
            "adapter_instructions": _as_user_text(submitted.get("adapter_instructions")),
        }

    def _run_translator(
        self,
        *,
        task: TaskInstance,
        source_language: str,
        target_language: str,
        feedback: str,
        attempt: int,
    ) -> TranslatedArtifacts:
        # Prefer direct OpenAI-compatible calls for structured multi-artifact
        # translation; CrewAI agent still owns the role / review loop narrative.
        pt = self.config.prompt_translation
        submitted = self._normalize_submitted_translation_prompts(
            self._build_submitted_translation_prompts(
                task=task,
                source_language=source_language,
                target_language=target_language,
                feedback=feedback,
            )
        )
        system = str(submitted["system"])

        def _chat(user_text: str) -> str:
            return self.openai_client.chat(
                model=pt.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_text},
                ],
                temperature=pt.temperature,
                max_tokens=pt.max_tokens,
            )

        translated_prompt = _chat(str(submitted["prompt_instructions"] or ""))

        solution = ""
        solution_user = submitted.get("solution_instructions")
        if isinstance(solution_user, str) and solution_user.strip():
            solution_raw = _chat(solution_user)
            solution = extract_code_snippet(solution_raw, language=target_language)

        tests = ""
        tests_user = submitted.get("test_instructions")
        if isinstance(tests_user, str) and tests_user.strip():
            tests_raw = _chat(tests_user)
            tests = extract_code_snippet(tests_raw, language=target_language)

        adapter = ""
        adapter_user = submitted.get("adapter_instructions")
        if self.adapter_template is not None:
            adapter = self._render_adapter_template(task.entry_point or "")
        elif isinstance(adapter_user, str) and adapter_user.strip():
            adapter_raw = _chat(adapter_user)
            adapter = extract_code_snippet(adapter_raw, language=target_language)

        _step(
            f"translate {task.dataset}/{task.task_id} "
            f"{source_language}->{target_language} attempt={attempt}"
        )

        meta = dict(task.meta or {})
        # Drop source-language signature fields; refill from translated start_code.
        meta.pop("fn_def", None)
        meta.pop("fn_name", None)
        runtime = self.config.target_runtime
        start_code = ""
        if runtime is not None and runtime.signature_pattern:
            signature_match = re.search(runtime.signature_pattern, solution)
            if signature_match:
                start_code = signature_match.group(0).rstrip() + "\n"
        if not start_code:
            start_code = extract_start_code(target_language, solution) or ""
        if not start_code.strip():
            # Fall back to FUNCTION SIGNATURE section of the translated prompt.
            start_code = _extract_required_signature(
                translated_prompt.strip(),
                language=target_language,
                entry_point=task.entry_point,
            )
        meta = sync_fn_fields_from_start_code(
            meta,
            language=target_language,
            start_code=start_code or None,
        )
        if runtime is not None:
            if start_code.strip():
                meta["fn_def"] = start_code.strip()
            if task.entry_point:
                meta["fn_name"] = task.entry_point
        if target_language in {"go", "golang"}:
            meta["test"] = tests
        entry_point = meta.get("fn_name") or task.entry_point
        if pt.static_test_audit_enabled:
            test_audit = audit_test_translation(task.tests.content or "", tests)
        else:
            test_audit = {
                "audit_version": 1,
                "mode": "independent_reviewer_and_execution",
                "errors": [],
                "warnings": ["STATIC_LANGUAGE_AUDIT_DISABLED_BY_CONFIG"],
                "approved_by_static_gates": True,
            }
        return TranslatedArtifacts(
            prompt=translated_prompt.strip(),
            solution=solution.strip(),
            tests=tests.strip(),
            language=target_language,
            source_language=source_language,
            test_kind=(
                "external_command"
                if runtime is not None
                else _translated_test_kind(target_language, task.tests.kind)
            ),
            entry_point=entry_point,
            test_command=runtime.command if runtime is not None else None,
            test_workdir=runtime.workdir if runtime is not None else None,
            test_environment=dict(runtime.environment) if runtime is not None else {},
            solution_filename=runtime.solution_filename if runtime is not None else None,
            test_filename=runtime.test_filename if runtime is not None else None,
            adapter=adapter.strip(),
            adapter_filename=runtime.adapter_filename if runtime is not None else None,
            case_command=runtime.case_command if runtime is not None else None,
            meta=meta,
            submitted_prompts=submitted,
            test_translation_audit=test_audit,
        )

    def _run_translation_review(
        self,
        *,
        artifacts: TranslatedArtifacts,
        original_task: TaskInstance,
        execution: ExecutionResult,
        attempt: int,
        adapter_probe: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        description = f"""
Attempt {attempt}. Review this translation.

Original language: {artifacts.source_language}
Target language: {artifacts.language}
Original prompt:
{original_task.prompt}

Original tests (the source of truth; compare each case):
{original_task.tests.content}

Translated prompt:
{artifacts.prompt}

Translated correct solution (closest_gt):
{artifacts.solution}

Translated tests:
{artifacts.tests}

JSON differential adapter:
{artifacts.adapter or "<not configured>"}

Deterministic adapter probe against the Python oracle:
{json.dumps(adapter_probe or {}, ensure_ascii=False, indent=2)}

Docker execution of translated solution vs translated tests:
status={execution.status}
feedback:
{execution.feedback()}

Deterministic static test audit:
{json.dumps(artifacts.test_translation_audit, ensure_ascii=False, indent=2)}

Approve ONLY if ALL of the following hold:
1. Prompt for sampling asks to generate a solution, keeps original task formulation wording,
   has examples when present originally, and includes a function signature.
2. Every original test case and expected result has a corresponding translated case.
   No case was silently removed, changed, or added. Tests are in {artifacts.language}.
3. Translated correct solution has no gross errors, is in {artifacts.language}, and PASSED tests
   (execution status must be pass).
4. When a JSON adapter is present, it calls the requested function from the separate
   solution file and follows the specified JSON protocol exactly. It must not contain
   a second implementation of the solution.

Return ONLY JSON. case_mapping must account for every original assertion/case;
added_cases must list any target case with no original counterpart:
{{"approved": true/false, "feedback": "...", "case_mapping": [{{"original": "short description", "translated": "short description", "status": "equivalent/changed/missing"}}], "added_cases": []}}
"""
        expected_output = 'JSON {"approved": bool, "feedback": str, "case_mapping": list, "added_cases": list}'
        result = _gpt_oss_agent_chat(
            self.reviewer_client,
            model=self.config.prompt_translation.resolved_reviewer_model(),
            agent=self.translation_reviewer,
            user_content=description,
            expected_output=expected_output,
            max_tokens=2048,
        )
        parsed = parse_json_blob(str(result))
        if not parsed:
            return {
                "approved": False,
                "feedback": "translation reviewer returned empty or unparsable JSON",
                "reason_code": "UNPARSABLE_TRANSLATION_REVIEW",
            }
        parsed["approved"] = _coerce_bool(parsed.get("approved"))
        parsed["reason_code"] = (
            "APPROVED" if parsed["approved"] else "SEMANTIC_REVIEW_REJECTED"
        )
        static_errors = artifacts.test_translation_audit.get("errors", [])
        if static_errors:
            parsed["approved"] = False
            parsed["reason_code"] = "TEST_STATIC_GATE_FAILED"
            parsed["feedback"] = (
                str(parsed.get("feedback") or "")
                + " | hard gate: " + ", ".join(map(str, static_errors))
            ).strip(" |")
        case_mapping = parsed.get("case_mapping")
        if not isinstance(case_mapping, list):
            parsed["approved"] = False
            parsed["reason_code"] = "TEST_CASE_MAPPING_MISSING"
            parsed["feedback"] = (
                str(parsed.get("feedback") or "")
                + " | hard gate: reviewer did not provide case_mapping"
            ).strip(" |")
        else:
            bad_mapping = [
                item for item in case_mapping
                if not isinstance(item, dict)
                or str(item.get("status") or "").lower() != "equivalent"
            ]
            if bad_mapping:
                parsed["approved"] = False
                parsed["reason_code"] = "TEST_CASE_MAPPING_FAILED"
                parsed["feedback"] = (
                    str(parsed.get("feedback") or "")
                    + " | hard gate: case_mapping contains changed, missing, or invalid cases"
                ).strip(" |")
        added_cases = parsed.get("added_cases")
        if not isinstance(added_cases, list):
            parsed["approved"] = False
            parsed["reason_code"] = "ADDED_CASES_FIELD_MISSING"
            parsed["feedback"] = (
                str(parsed.get("feedback") or "")
                + " | hard gate: reviewer did not provide added_cases"
            ).strip(" |")
        elif added_cases:
            parsed["approved"] = False
            parsed["reason_code"] = "ADDED_TEST_CASES"
            parsed["feedback"] = (
                str(parsed.get("feedback") or "")
                + " | hard gate: translated tests contain added cases"
            ).strip(" |")
        if execution.status != "pass":
            parsed["approved"] = False
            parsed["reason_code"] = "REFERENCE_SOLUTION_EXECUTION_FAILED"
            parsed["feedback"] = (
                str(parsed.get("feedback") or "")
                + f" | hard gate: translated solution must pass tests (got {execution.status})"
            ).strip(" |")
        probe = adapter_probe or {}
        if execution.status == "pass" and not _adapter_probe_passes_gate(probe):
            first_failure = next(iter(probe.get("failures") or []), {})
            failure_detail = str(
                first_failure.get("target_error")
                or first_failure.get("target_reason_code")
                or "behavior mismatch"
            )
            parsed["approved"] = False
            parsed["reason_code"] = "TARGET_ADAPTER_PROBE_FAILED"
            parsed["feedback"] = (
                str(parsed.get("feedback") or "")
                + " | hard gate: JSON adapter did not reproduce Python behavior "
                + f"({probe.get('matched_count', 0)}/{probe.get('case_count', 0)} probe cases)"
                + f"; first failure: {failure_detail}"
            ).strip(" |")
        artifacts.test_translation_audit["adapter_probe"] = probe
        artifacts.test_translation_audit["semantic_review"] = {
            "approved": parsed["approved"],
            "case_mapping": case_mapping if isinstance(case_mapping, list) else [],
            "added_cases": added_cases if isinstance(added_cases, list) else [],
            "feedback": str(parsed.get("feedback") or ""),
        }
        return parsed

    def _probe_translation_adapter(
        self,
        original_task: TaskInstance,
        translated: TranslatedArtifacts,
    ) -> Dict[str, Any]:
        """Exercise a configured adapter before an LLM is allowed to approve it."""
        runtime = self.config.target_runtime
        if runtime is None or not self.config.differential_testing.enabled:
            return {
                "status": "not_configured",
                "approved": True,
                "case_count": 0,
                "matched_count": 0,
            }
        entry_point = original_task.entry_point or ""
        cases = deduplicate_input_cases(
            [
                *extract_python_assert_cases(
                    original_task.tests.content,
                    dataset=original_task.dataset,
                    task_id=original_task.task_id,
                    entry_point=entry_point,
                ),
                *cases_from_input_vectors(
                    original_task.base_inputs,
                    dataset=original_task.dataset,
                    task_id=original_task.task_id,
                    origin="evalplus_base",
                ),
            ]
        )[:8]
        if not cases:
            return {
                "status": "no_cases",
                "approved": True,
                "case_count": 0,
                "matched_count": 0,
            }
        python_results = self.differential_runner.evaluate_python(
            _complete_reference_solution(original_task), entry_point, cases
        )
        target_results = self.differential_runner.evaluate_protocol(
            solution=translated.solution,
            adapter=translated.adapter,
            solution_filename=runtime.solution_filename,
            adapter_filename=runtime.adapter_filename or "adapter.txt",
            case_command=runtime.case_command or "",
            cases=cases,
            environment=runtime.environment,
        )
        records = build_verified_cases(
            cases,
            python_results,
            target_results,
            target_language=translated.language,
        )
        matched = sum(bool(record.get("behavior_match")) for record in records)
        return {
            "status": "completed",
            "approved": bool(records) and matched == len(records),
            "reason_code": (
                "ADAPTER_PROBE_PASSED"
                if records and matched == len(records)
                else "ADAPTER_PROBE_MISMATCH"
            ),
            "case_count": len(records),
            "matched_count": matched,
            "failures": [
                {
                    "case_id": record.get("case_id"),
                    "origin": record.get("origin"),
                    "args_json": record.get("args_json"),
                    "python_status": record.get("python_status"),
                    "python_result_json": record.get("python_result_json"),
                    "python_args_after_json": record.get("python_args_after_json"),
                    "target_status": record.get("target_reference_status"),
                    "target_result_json": record.get("target_reference_result_json"),
                    "target_args_after_json": record.get(
                        "target_reference_args_after_json"
                    ),
                    "target_error": record.get("target_reference_error"),
                    "target_reason_code": record.get("target_reference_reason_code"),
                    "result_match": record.get("result_match"),
                    "args_after_match": record.get("args_after_match"),
                }
                for record in records
                if not record.get("behavior_match")
            ][:3],
        }

    def _build_differential_suite(
        self,
        original_task: TaskInstance,
        translated: TranslatedArtifacts,
    ) -> List[Dict[str, Any]]:
        cfg = self.config.differential_testing
        if not cfg.enabled:
            return []
        key = (original_task.dataset, original_task.task_id)
        cached = self._differential_suite_cache.get(key)
        if cached is not None:
            return list(cached)
        entry_point = original_task.entry_point or ""
        translated_entry = translated.entry_point or entry_point
        originals = extract_python_assert_cases(
            original_task.tests.content,
            dataset=original_task.dataset,
            task_id=original_task.task_id,
            entry_point=entry_point,
        )
        generated = generate_deterministic_cases(
            originals,
            dataset=original_task.dataset,
            task_id=original_task.task_id,
            seed=cfg.seed,
            max_generated=cfg.max_generated_cases,
        )
        evalplus_base = cases_from_input_vectors(
            original_task.base_inputs,
            dataset=original_task.dataset,
            task_id=original_task.task_id,
            origin="evalplus_base",
        )
        evalplus_plus = cases_from_input_vectors(
            original_task.plus_inputs,
            dataset=original_task.dataset,
            task_id=original_task.task_id,
            origin="evalplus_plus",
        )
        cases = deduplicate_input_cases(
            [*originals, *evalplus_base, *evalplus_plus, *generated]
        )
        if not cases:
            translated.meta["_differential_blocking_mismatches"] = 0
            translated.meta["_differential_failure_summary"] = (
                _differential_failure_summary(
                    cases=[],
                    records=[],
                    python_results=[],
                    target_results=[],
                    target_language=translated.language,
                )
            )
            self._record_test_case(
                dataset=original_task.dataset,
                task_id=original_task.task_id,
                verification_status="no_extractable_cases",
                reason_code="NO_EXTRACTABLE_DIFFERENTIAL_CASES",
            )
            self._differential_suite_cache[key] = []
            return []
        python_solution = _complete_reference_solution(original_task)
        python_first = self.differential_runner.evaluate_python(
            python_solution, entry_point, cases
        )
        python_repeat = self.differential_runner.evaluate_python(
            python_solution, entry_point, cases
        )
        for index, (first, repeat) in enumerate(zip(python_first, python_repeat)):
            if first != repeat:
                python_first[index] = {
                    "status": "error",
                    "value": None,
                    "error": "NONDETERMINISTIC_PYTHON_ORACLE",
                }
        runtime = self.config.target_runtime
        if runtime is not None:
            target_results = self.differential_runner.evaluate_protocol(
                solution=translated.solution,
                adapter=translated.adapter,
                solution_filename=runtime.solution_filename,
                adapter_filename=runtime.adapter_filename or "adapter.txt",
                case_command=runtime.case_command or "",
                cases=cases,
                environment=runtime.environment,
            )
        elif translated.language.lower() in {"go", "golang"}:
            target_results = self.differential_runner.evaluate_go(
                translated.solution, translated_entry, cases
            )
        elif translated.language.lower() == "python":
            target_results = self.differential_runner.evaluate_python(
                translated.solution, translated_entry, cases
            )
        else:
            target_results = []
        records = build_verified_cases(
            cases,
            python_first,
            target_results,
            target_language=translated.language,
        )
        summary = _differential_failure_summary(
            cases=cases,
            records=records,
            python_results=python_first,
            target_results=target_results,
            target_language=translated.language,
        )
        translated.meta["_differential_failure_summary"] = summary
        for record in records:
            self._record_test_case(
                dataset=original_task.dataset,
                task_id=original_task.task_id,
                source_language=translated.source_language,
                seed=cfg.seed,
                **record,
            )
        blocking_mismatches = [
            record
            for record in records
            if record.get("blocking") and not record.get("behavior_match")
        ]
        generated_warnings = [
            record
            for record in records
            if str(record.get("warning_code") or "").startswith("NONBLOCKING_")
        ]
        if generated_warnings:
            _step(
                f"differential {original_task.dataset}/{original_task.task_id} "
                f"case_warnings={len(generated_warnings)} nonblocking"
            )
        if has_blocking_reference_mismatch(records):
            translated.meta["_differential_blocking_mismatches"] = len(
                blocking_mismatches
            )
            self._differential_suite_cache[key] = []
            _step(
                f"differential {original_task.dataset}/{original_task.task_id} "
                f"required_case_mismatches={len(blocking_mismatches)} blocking"
            )
            return []
        verified = [record for record in records if record["behavior_match"]]
        translated.meta["_differential_blocking_mismatches"] = 0
        if verified:
            translated.meta.pop("_differential_failure_summary", None)
        self._differential_suite_cache[key] = verified
        _step(
            f"differential {original_task.dataset}/{original_task.task_id} "
            f"verified={len(verified)}/{len(records)} "
            f"original={len(originals)} evalplus_base={len(evalplus_base)} "
            f"evalplus_plus={len(evalplus_plus)} generated={len(generated)}"
        )
        return list(verified)

    def _collect_samples(
        self,
        *,
        translated_task: TaskInstance,
        prompt,
        eval_model: LLMConfig,
        samples_needed: Optional[int] = None,
        samples_already: int = 0,
    ) -> List[SampledCandidate]:
        k_samples = int(self.config.k_samples)
        target_samples = int(samples_needed) if samples_needed is not None else k_samples
        target_samples = max(0, min(target_samples, k_samples))
        if target_samples == 0:
            return []

        max_tries = max(target_samples, self.config.agent_retries.sampling_max_retries)
        collected: List[SampledCandidate] = []
        filled_ks = set(range(1, int(samples_already) + 1))
        tries_used = 0

        start_code = (translated_task.meta or {}).get("start_code") or ""
        while len(collected) < target_samples and tries_used < max_tries:
            pending = [k for k in range(1, k_samples + 1) if k not in filled_ks]
            if not pending:
                break
            remaining = target_samples - len(collected)
            batch_count = min(
                self.config.n_workers,
                max_tries - tries_used,
                remaining if not self.config.hallucinations_only else max_tries - tries_used,
                len(pending),
            )
            sample_ks = pending[:batch_count]
            tries_used += batch_count
            candidate_batch = self._build_sample_candidate_batch(
                translated_task=translated_task,
                prompt=prompt,
                eval_model=eval_model,
                start_code=start_code,
                sample_ks=sample_ks,
                k_samples=k_samples,
            )
            for sample_k, candidate in candidate_batch:
                if self.config.hallucinations_only:
                    self._advance_progress(1)
                if candidate is None:
                    continue
                collected.append(candidate)
                filled_ks.add(sample_k)
                if len(collected) >= target_samples:
                    break

        if len(collected) < target_samples:
            _step(
                f"sample {translated_task.dataset}/{translated_task.task_id} "
                f"collected {len(collected)}/{target_samples} after {tries_used} tries"
            )
        return collected

    def _build_sample_candidate_batch(
        self,
        *,
        translated_task: TaskInstance,
        prompt,
        eval_model: LLMConfig,
        start_code: str,
        sample_ks: List[int],
        k_samples: int,
    ) -> List[tuple[int, Optional[SampledCandidate]]]:
        if len(sample_ks) <= 1:
            sample_k = sample_ks[0]
            return [
                (
                    sample_k,
                    self._build_and_review_candidate(
                        translated_task=translated_task,
                        prompt=prompt,
                        eval_model=eval_model,
                        start_code=start_code,
                        sample_k=sample_k,
                        k_samples=k_samples,
                    ),
                )
            ]

        max_workers = min(int(self.config.n_workers), len(sample_ks))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                (
                    sample_k,
                    executor.submit(
                        self._build_and_review_candidate,
                        translated_task=translated_task,
                        prompt=prompt,
                        eval_model=eval_model,
                        start_code=start_code,
                        sample_k=sample_k,
                        k_samples=k_samples,
                    ),
                )
                for sample_k in sample_ks
            ]
            return [(sample_k, future.result()) for sample_k, future in futures]

    def _build_and_review_candidate(
        self,
        *,
        translated_task: TaskInstance,
        prompt,
        eval_model: LLMConfig,
        start_code: str,
        sample_k: int,
        k_samples: int,
    ) -> Optional[SampledCandidate]:
        """Generate one candidate and keep reviewing until accepted or discarded.

        Every storeable candidate (passing or failing) is reviewed. Invalid Sampler
        transforms are retried on the same raw output until the reviewer accepts
        or rejects for a non-Sampler reason.
        """
        sample_tag = _sample_k_tag(sample_k, k_samples)
        raw = self._generate_candidate(prompt=prompt, eval_model=eval_model)
        candidate_policy = agent_only_candidate_policy(translated_task.language)
        if not str(raw or "").strip():
            self._record_attempt(
                dataset=translated_task.dataset,
                task_id=translated_task.task_id,
                model=eval_model.name,
                sample_k=sample_k,
                raw_model_output="",
                model_output="",
                execution_status="not_run",
                execution_feedback="evaluated model returned an empty completion",
                decision="discarded",
                reason_code="EMPTY_MODEL_OUTPUT",
                candidate_policy_analysis=candidate_policy,
            )
            _step(
                f"sample {translated_task.dataset}/{translated_task.task_id} "
                f"{sample_tag} discarded empty model output"
            )
            return None
        sampler_feedback = ""
        max_sampler_rounds = max(3, int(self.config.agent_retries.sampling_max_retries))

        for sampler_round in range(1, max_sampler_rounds + 1):
            try:
                code = self._sampler_postprocess_candidate(
                    raw_output=raw,
                    translated_task=translated_task,
                    start_code=start_code,
                    sample_k=sample_k,
                    k_samples=k_samples,
                    sampler_feedback=sampler_feedback,
                )
            except Exception as exc:  # pylint: disable=broad-except
                sampler_analysis = audit_agent_transformation(
                    raw, "", translated_task.language
                )
                self._record_attempt(
                    dataset=translated_task.dataset,
                    task_id=translated_task.task_id,
                    model=eval_model.name,
                    sample_k=sample_k,
                    sampler_round=sampler_round,
                    raw_model_output=raw,
                    model_output="",
                    execution_status="not_run",
                    execution_feedback=str(exc),
                    decision="discarded",
                    reason_code="SAMPLER_AGENT_ERROR",
                    sampler_transformation_analysis=sampler_analysis,
                    candidate_policy_analysis=candidate_policy,
                )
                return None
            sampler_feedback = ""
            sampler_analysis = audit_agent_transformation(
                raw, code, translated_task.language
            )
            execution = self.execution_runner.run(translated_task, code)
            if translated_task.language.lower() in {"go", "golang"}:
                go_ast_analysis = self.go_ast_analyzer.analyze(
                    translated_task.answer, code
                )
            else:
                go_ast_analysis = {
                    "analysis_version": 1,
                    "language": translated_task.language,
                    "analyzer": "not_supported",
                    "difference_categories": [],
                    "candidate_parse_ok": False,
                }
            verified_records = list(
                (translated_task.meta or {}).get("_differential_verified_cases") or []
            )
            if verified_records:
                differential_cases = [
                    InputCase(
                        case_id=str(record["case_id"]),
                        origin=str(record["origin"]),
                        args=list(json.loads(record["args_json"])),
                    )
                    for record in verified_records
                ]
                runtime = self.config.target_runtime
                if runtime is not None:
                    differential_raw = self.differential_runner.evaluate_protocol(
                        solution=code,
                        adapter=str(
                            (translated_task.tests.adapter_content or "")
                        ),
                        solution_filename=runtime.solution_filename,
                        adapter_filename=runtime.adapter_filename or "adapter.txt",
                        case_command=runtime.case_command or "",
                        cases=differential_cases,
                        environment=runtime.environment,
                        error_code_scope="TARGET_CANDIDATE",
                    )
                elif translated_task.language.lower() in {"go", "golang"}:
                    differential_raw = self.differential_runner.evaluate_go(
                        code,
                        translated_task.entry_point or "",
                        differential_cases,
                    )
                elif translated_task.language.lower() == "python":
                    differential_raw = self.differential_runner.evaluate_python(
                        code,
                        translated_task.entry_point or "",
                        differential_cases,
                    )
                else:
                    differential_raw = [
                        {
                            "status": "error",
                            "value": None,
                            "error": (
                                "differential candidate execution is not configured "
                                f"for language {translated_task.language!r}"
                            ),
                            "args_after": list(case.args),
                            "error_code": "TARGET_CANDIDATE_UNSUPPORTED_LANGUAGE",
                        }
                        for case in differential_cases
                    ]
                differential_status, differential_results = evaluate_candidate_results(
                    verified_records, differential_raw
                )
            else:
                differential_status = "not_available"
                differential_results = []
            if execution.status != "pass":
                final_status = execution.status
            elif differential_status in {"pass", "fail", "timeout"}:
                final_status = differential_status
            else:
                final_status = "unverified"
            candidate = SampledCandidate(
                model_output=code,
                raw_model_output=raw,
                execution=execution,
                attempts=sample_k,
                go_ast_analysis=go_ast_analysis,
                sampler_transformation_analysis=sampler_analysis,
                candidate_policy_analysis=candidate_policy,
                differential_execution_status=differential_status,
                differential_test_results=differential_results,
                final_correctness_status=final_status,
            )
            _step(
                f"sample {translated_task.dataset}/{translated_task.task_id} "
                f"model={eval_model.name} {sample_tag} exec={execution.status} "
                f"differential={differential_status} final={final_status}"
                f"{f' sampler_round={sampler_round}' if sampler_round > 1 else ''}"
            )

            if execution.status not in {"pass", "fail", "timeout"}:
                self._record_attempt(
                    dataset=translated_task.dataset,
                    task_id=translated_task.task_id,
                    model=eval_model.name,
                    sample_k=sample_k,
                    sampler_round=sampler_round,
                    raw_model_output=raw,
                    model_output=code,
                    execution_status=execution.status,
                    execution_feedback=execution.feedback(),
                    decision="discarded",
                    reason_code="UNSUPPORTED_EXECUTION_STATUS",
                    sampler_transformation_analysis=sampler_analysis,
                    candidate_policy_analysis=candidate_policy,
                    differential_execution_status=differential_status,
                    differential_test_results=differential_results,
                    final_correctness_status=final_status,
                )
                _step(
                    f"sample-review skipped {translated_task.dataset}/{translated_task.task_id} "
                    f"{sample_tag} (unexpected exec={execution.status})"
                )
                return None

            if final_status == "pass" and self.config.hallucinations_only:
                self._record_attempt(
                    dataset=translated_task.dataset,
                    task_id=translated_task.task_id,
                    model=eval_model.name,
                    sample_k=sample_k,
                    sampler_round=sampler_round,
                    raw_model_output=raw,
                    model_output=code,
                    execution_status=execution.status,
                    execution_feedback=execution.feedback(),
                    decision="discarded",
                    reason_code="PASS_EXCLUDED_BY_HALLUCINATIONS_ONLY",
                    sampler_transformation_analysis=sampler_analysis,
                    candidate_policy_analysis=candidate_policy,
                    differential_execution_status=differential_status,
                    differential_test_results=differential_results,
                    final_correctness_status=final_status,
                )
                return None

            review = self._run_sampling_review(
                candidate=candidate,
                translated_task=translated_task,
                sample_k=sample_k,
                k_samples=k_samples,
            )
            feedback = str(review.get("feedback") or "").strip()
            if review.get("approved"):
                if not feedback:
                    # Never store an "approved" sample without an explicit review note.
                    feedback = (
                        f"Approved: structurally complete {translated_task.language} "
                        f"candidate with execution status={execution.status}."
                    )
                candidate.review_feedback = feedback
                self._record_attempt(
                    dataset=translated_task.dataset,
                    task_id=translated_task.task_id,
                    model=eval_model.name,
                    sample_k=sample_k,
                    sampler_round=sampler_round,
                    raw_model_output=raw,
                    model_output=code,
                    execution_status=execution.status,
                    execution_feedback=execution.feedback(),
                    reviewer_approved=True,
                    reviewer_feedback=feedback,
                    invalid_sampler_action=False,
                    decision="stored",
                    reason_code="REVIEW_APPROVED",
                    sampler_transformation_analysis=sampler_analysis,
                    candidate_policy_analysis=candidate_policy,
                    differential_execution_status=differential_status,
                    differential_test_results=differential_results,
                    final_correctness_status=final_status,
                )
                _step(
                    f"sample-review {translated_task.dataset}/{translated_task.task_id} "
                    f"{sample_tag} approved"
                )
                return candidate

            invalid_sampler = _coerce_bool(review.get("invalid_sampler_action"))
            self._record_attempt(
                dataset=translated_task.dataset,
                task_id=translated_task.task_id,
                model=eval_model.name,
                sample_k=sample_k,
                sampler_round=sampler_round,
                raw_model_output=raw,
                model_output=code,
                execution_status=execution.status,
                execution_feedback=execution.feedback(),
                reviewer_approved=False,
                reviewer_feedback=feedback,
                invalid_sampler_action=invalid_sampler,
                decision=(
                    "retry_transform"
                    if invalid_sampler and sampler_round < max_sampler_rounds
                    else "discarded"
                ),
                reason_code=(
                    "INVALID_SAMPLER_TRANSFORMATION"
                    if invalid_sampler
                    else "SAMPLE_REVIEW_REJECTED"
                ),
                sampler_transformation_analysis=sampler_analysis,
                candidate_policy_analysis=candidate_policy,
                differential_execution_status=differential_status,
                differential_test_results=differential_results,
                final_correctness_status=final_status,
            )
            _step(
                f"sample-review {translated_task.dataset}/{translated_task.task_id} "
                f"{sample_tag} rejected"
                f" (invalid_sampler_action={invalid_sampler}): "
                f"{feedback or '(no feedback)'}"
            )
            if not invalid_sampler:
                # Need a fresh evaluated-model sample; discard this slot try.
                return None
            if sampler_round >= max_sampler_rounds:
                break

            _step(
                f"sample-transform retry {translated_task.dataset}/{translated_task.task_id} "
                f"{sample_tag} (sampler_round={sampler_round + 1}/{max_sampler_rounds}) "
                f"after invalid Sampler action"
            )
            sampler_feedback = feedback

        return None

    def _sampler_postprocess_candidate(
        self,
        *,
        raw_output: str,
        translated_task: TaskInstance,
        start_code: str,
        sample_k: int,
        k_samples: int,
        sampler_feedback: str = "",
    ) -> str:
        """Ask the Sampler agent to assemble model_output without local rewriting."""
        sample_tag = _sample_k_tag(sample_k, k_samples)
        _step(
            f"sample-transform {translated_task.dataset}/{translated_task.task_id} "
            f"{sample_tag}"
        )
        entry = translated_task.entry_point or ""
        required_signature = _extract_required_signature(
            start_code, language=translated_task.language, entry_point=entry
        )
        feedback_block = ""
        if sampler_feedback.strip():
            feedback_block = f"""
Previous Sampling-reviewer rejection (invalid Sampler action). Fix ONLY by
obeying the allowed edits more carefully (including aligning the required
signature and renaming only signature parameters in the body). Do not
rewrite logic or translate languages to satisfy tests.

Reviewer feedback:
{sampler_feedback.strip()}
"""
        language = (translated_task.language or "").strip().lower()
        system_preamble = ""
        if language == "racket":
            system_preamble = (
                "For Racket, always ensure the assembled source starts with "
                "`#lang racket` (or the existing `#lang ...` from the raw output). "
            )
        elif language in {"go", "golang"}:
            system_preamble = (
                "For Go, always ensure `package main` and needed imports are "
                "present. "
            )
        user = f"""You are the Sampler agent. The evaluated model produced the raw
completion below. Assemble the final model_output for a Defection task.

You are ONLY allowed to do these things:
1. Add necessary imports / package preamble (e.g. Go `package main`).
2. For Racket code, add language preamble `#lang racket`
   (unless raw_model_output already starts with another `#lang ...` line —
   keep that exact directive). `#lang` counts as allowed preamble, not as
   forbidden new code.
3. Remove natural-language text and Markdown fences.
4. Remove ALL comments from the code (line and block comments for the
   language). This is REQUIRED — do not leave comments from raw_model_output.
5. Collect all necessary code snippets from the raw output into a single
   model_output string (preserve helper functions and all generated code).
6. Modify the target function signature so it matches the required signature
   EXACTLY (name, parameters, types / opening form). When doing so, you MAY
   rename variables in the function body ONLY if they are parameters declared
   in that signature (map old parameter names → required parameter names).
   Do not rename other locals, helpers, or unrelated identifiers.
Everything else is PROHIBITED, especially:
- Translating between languages
- Introducing any new code except imports / package preamble
  (including `#lang` for Racket and `package`/imports for Go)
- Changing operators, literals, control flow, or non-parameter identifiers
- Inlining helpers, deleting helpers, rewriting bodies, or "fixing" bugs
- Renaming symbols that are not parameters of the target signature

Output ONLY the assembled source code. No commentary. Do not wrap the code in
markdown fences.
{feedback_block}
Language: {translated_task.language}
Entry point (if known): {entry}
Required signature (MUST match exactly in model_output; adjust signature and
rename only signature parameters in the body if needed):
{required_signature}

Raw evaluated-model output:
{raw_output}
"""
        try:
            cleaned = self.openai_client.chat(
                model=self.config.prompt_translation.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are the Sampler agent for Defection. "
                            f"{system_preamble}"
                            "You may add imports/package preamble, strip "
                            "natural language, markdown fences, and comments, "
                            "concatenate code snippets, and adjust the target "
                            "function signature to the required one — renaming "
                            "only signature parameters inside that function body. "
                            "Never translate languages, never invent non-preamble "
                            "code, and never rewrite logic or rename unrelated "
                            "symbols. Always strip comments from the raw output. "
                            "Return bare source only — no markdown fences."
                        ),
                    },
                    {"role": "user", "content": user},
                ],
                temperature=0.0,
                max_tokens=2048,
            )
            code = extract_code_snippet(cleaned, language=translated_task.language)
            if not code.strip():
                code = cleaned.strip()
            if (
                language == "racket"
                and code.strip()
                and not re.search(r"(?m)^#lang\b", code)
            ):
                code = f"#lang racket\n{code.lstrip()}"
        except Exception as exc:  # pylint: disable=broad-except
            _step(f"sample-transform agent failed ({exc})")
            raise
        return code
    def _generate_candidate(self, *, prompt, eval_model: LLMConfig) -> str:
        text = prompt.content if isinstance(prompt.content, str) else str(prompt.content)
        if eval_model.backend == "openai":
            messages = (
                prompt.content
                if prompt.mode == "chat" and isinstance(prompt.content, list)
                else [{"role": "user", "content": text}]
            )
            base_url = (eval_model.host or self.config.openai.base_url).rstrip("/")
            client = (
                self.openai_client
                if base_url == self.config.openai.base_url.rstrip("/")
                else OpenAICompatClient(
                    base_url=base_url,
                    api_key=self.config.openai.api_key,
                    api_key_path=self.config.openai.api_key_path,
                    repo_root=self.project_root,
                    timeout_seconds=self.config.openai.timeout_seconds,
                    reasoning_effort=None,
                    include_reasoning=False,
                )
            )
            request_extra = None
            if "think" in eval_model.extra:
                request_extra = {
                    "chat_template_kwargs": {
                        "enable_thinking": bool(eval_model.extra.get("think")),
                    }
                }
            return client.chat(
                model=eval_model.model,
                messages=messages,
                temperature=eval_model.temperature,
                max_tokens=eval_model.max_tokens,
                top_p=eval_model.top_p,
                extra_body=request_extra,
            )

        options = {
            "temperature": eval_model.temperature,
            "num_predict": eval_model.max_tokens,
            "top_p": eval_model.top_p,
        }
        think = eval_model.extra.get("think") if "think" in eval_model.extra else None
        if prompt.mode == "chat" and isinstance(prompt.content, list):
            return self.ollama_client.chat(
                model=eval_model.model,
                messages=prompt.content,
                options=options,
                think=think,
            )
        return self.ollama_client.generate(
            model=eval_model.model,
            prompt=text,
            options=options,
            think=think,
        )

    def _run_sampling_review(
        self,
        *,
        candidate: SampledCandidate,
        translated_task: TaskInstance,
        sample_k: int,
        k_samples: int,
    ) -> Dict[str, Any]:
        sample_tag = _sample_k_tag(sample_k, k_samples)
        start_code = (translated_task.meta or {}).get("start_code") or ""
        required_signature = _extract_required_signature(
            start_code,
            language=translated_task.language,
            entry_point=translated_task.entry_point,
        )
        translated_tests = (translated_task.tests.content or "").strip()
        exec_status = candidate.execution.status
        final_status = candidate.final_correctness_status
        assembly_mode = str(
            candidate.sampler_transformation_analysis.get("mode")
            or "agent_only_no_manual_transformation"
        )
        signature_rule = """
4. Visually confirm the target function SIGNATURE matches the required
   signature EXACTLY (name, parameters, return type / opening form). If it does
   not, reject with invalid_sampler_action=true and tell the Sampler to align
   the signature (and rename only signature parameters in the body). Imports
   may differ from closest_gt / start_code and that is OK.
"""
        outcome_rules = ""
        if final_status == "pass":
            outcome_rules = """
8. The candidate PASSED both original and differential tests. This is a valid correct sample.
9. Do NOT reject solely because the solution is correct / passes tests.
"""
        else:
            outcome_rules = """
8. Contains at least one error / is not a correct solution.
9. Does NOT pass either original or differential tests. Compile failures and
   behavioral mismatches count as fail and are acceptable.
"""
        description = f"""
Sample {_sample_k_tag(sample_k, k_samples)}. Review this candidate after Sampler assembly.
Assembly mode: {assembly_mode}

SAMPLER ALLOWED ACTIONS (the Sampler may ONLY do these; nothing else):
1. Add necessary imports / package preamble (e.g. Go `package main`).
2. For Racket code, add language preamble `#lang racket`
3. Remove natural-language text and Markdown fences.
4. Remove ALL comments.
5. Collect/concatenate code snippets from raw_model_output into one string
   (preserve helper functions and generated code as-is, aside from #6).
6. Modify the target function signature so it matches the required signature
   EXACTLY. When adjusting the signature, rename variables in that function
   body ONLY if they are parameters declared in the signature (old param →
   required param). Do not rename other locals or helpers.

SAMPLER MUST NOT (never ask for these in feedback):
- Translate between languages (e.g. Python → Go)
- Rewrite, reimplement, or "fix" logic / bugs / types (beyond signature match)
- Rename locals/helpers that are not signature parameters
- Change operators, literals, or control flow
- Invent new non-import code
- Make a failing sample pass tests (or break a passing sample)

If raw_model_output is already the wrong language, that is an evaluated-model
failure: reject with invalid_sampler_action=false. Do NOT tell the Sampler to
translate.

Language: {translated_task.language}
Entry point: {translated_task.entry_point or ""}
Required function signature (must match EXACTLY in the candidate):
{required_signature}

Reference start_code (for signature only; imports need NOT match):
{start_code}

Raw evaluated-model output (raw_model_output):
{candidate.raw_model_output}

Candidate solution (model_output):
{candidate.model_output}

Translated tests (identify which function(s) are exercised):
{translated_tests or "(none)"}

Execution against translated tests:
status={exec_status}
feedback:
{candidate.execution.feedback()}

Execution against Python↔target differential-verified cases:
status={candidate.differential_execution_status}
final_correctness_status={candidate.final_correctness_status}
failed_case_ids={[item['case_id'] for item in candidate.differential_test_results if item.get('status') != 'pass']}

Approve ONLY if ALL hold:
1. The candidate is structurally complete for the tests: needed package/imports,
   the target function signature + body, and any helper functions it depends on.
   Missing referenced helpers is a reject. "Complete" does NOT mean it must
   compile or run successfully.
2. Helper functions ARE ALLOWED when they are part of the complete solution.
3. Visually confirm the Sampler stayed within allowed edits. Signature matching
   and renaming only signature parameters in the body ARE allowed. Reject if
   unrelated logic, non-parameter names, operators, or structure appear altered
   versus raw_model_output beyond those allowed edits.
{signature_rule}
5. No leftover prose, markdown fences, or comments in model_output.
6. The function exercised by the translated tests (see Tests above) is defined
   in model_output — typically the entry point / required signature function.
   Reject with invalid_sampler_action=true if the Sampler dropped it, renamed it
   away from what the tests call, or only collected helpers without the tested
   function.
7. Visually sane formatting (readable as source code for the language). Do NOT
   reject for compile/runtime bugs such as unused variables, unused imports,
   type errors, wrong returns, or other errors that make execution fail —
   those are desirable hallucination samples when status is fail/timeout.
{outcome_rules}
10. Written in {translated_task.language}.

IMPORTANT — when status is fail/timeout, APPROVE (do not reject) when the only
problems are bugs that cause fail/timeout, including:
- unused variable / declared and not used (common in Go)
- unused imports
- type mismatches, nil/null errors, wrong logic
- any other compile or runtime error in an otherwise structurally complete unit

When rejecting, set invalid_sampler_action as follows:
- true ONLY if the Sampler failed an ALLOWED duty, e.g.:
  * missing package declaration / imports / language preamble
  * leftover comments, prose, or markdown fences
  * failed to collect snippets (dropped helpers) without otherwise rewriting
  * signature does not match the required signature (Sampler must align it)
  * tested entry-point function missing from model_output (Sampler must collect it)
  * Sampler renamed non-parameter identifiers or rewrote logic beyond
    signature/parameter alignment
- false for problems the Sampler must NOT fix, including:
  * wrong language already present in raw_model_output
  * logic bugs / unused vars / type errors / compile errors in the raw code
    (other than missing package/imports the Sampler should add)
  * missing helpers that were never generated in raw_model_output

If invalid_sampler_action=true, write feedback ADDRESSED TO THE SAMPLER that
requests ONLY allowed edits. Valid examples:
- "Sampler: add `package main` and any required imports; do not change bodies."
- "Sampler: add the required language preamble (e.g., `#lang racket`) to the top of the file."
- "Sampler: remove all comments and markdown fences; keep code unchanged."
- "Sampler: change the target signature to match the required signature exactly;
   rename only signature parameters in the body."
- "Sampler: include the entry-point function the tests exercise; do not drop it
   when collecting snippets."
Invalid examples (never write these):
- "Sampler: translate this Python into Go..."
- "Sampler: rewrite the function body / fix the bug..."

Return ONLY JSON:
{{"approved": true/false, "feedback": "...", "invalid_sampler_action": true/false}}
"""
        max_review_rounds = 3
        last_unusable: Optional[Dict[str, Any]] = None
        expected_output = (
            'JSON {"approved": bool, "feedback": str, "invalid_sampler_action": bool}'
        )
        for review_round in range(1, max_review_rounds + 1):
            retry_hint = ""
            if review_round > 1:
                retry_hint = (
                    "\n\nIMPORTANT: Your previous reply was not valid JSON or had "
                    "empty feedback. "
                    f"Return ONLY a single JSON object matching {expected_output}. "
                    "No markdown, no prose, no code fences."
                )
            result = _gpt_oss_agent_chat(
                self.reviewer_client,
                model=self.config.prompt_translation.resolved_reviewer_model(),
                agent=self.sampling_reviewer,
                user_content=description + retry_hint,
                expected_output=expected_output,
                max_tokens=2048,
            )
            parsed = parse_json_blob(str(result))
            if not parsed:
                _step(
                    f"sample-review {translated_task.dataset}/{translated_task.task_id} "
                    f"{sample_tag} unparsable ({review_round}/{max_review_rounds})"
                )
                last_unusable = {
                    "approved": False,
                    "feedback": "unparsable review",
                    "invalid_sampler_action": False,
                }
                continue

            approved = _coerce_bool(parsed.get("approved"))
            feedback = str(parsed.get("feedback") or "").strip()
            invalid_sampler = _coerce_bool(parsed.get("invalid_sampler_action"))
            # Approvals may omit feedback. Rejections still need a reason so the
            # Sampler (or operator) knows what failed.
            if not feedback and not approved:
                _step(
                    f"sample-review {translated_task.dataset}/{translated_task.task_id} "
                    f"{sample_tag} empty feedback ({review_round}/{max_review_rounds})"
                )
                last_unusable = {
                    "approved": False,
                    "feedback": "Rejected without feedback.",
                    "invalid_sampler_action": invalid_sampler,
                }
                continue

            return {
                "approved": approved,
                "feedback": feedback,
                "invalid_sampler_action": invalid_sampler,
            }

        assert last_unusable is not None
        _step(
            f"sample-review {translated_task.dataset}/{translated_task.task_id} "
            f"{sample_tag} giving up after {max_review_rounds} empty/unparsable reviews"
        )
        return last_unusable

    def _compose_and_review_dataset(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        issues = validate_dataset_rows(rows)
        if issues:
            _step(f"dataset schema_issues={len(issues)}")
            preview = "\n- ".join(issues[:20])
            remainder = len(issues) - min(len(issues), 20)
            suffix = f"\n... and {remainder} more" if remainder else ""
            raise ValueError(
                f"Dataset validation failed with {len(issues)} issue(s):\n- "
                f"{preview}{suffix}"
            )
        return rows

    @staticmethod
    def _to_task_instance(original: TaskInstance, artifacts: TranslatedArtifacts) -> TaskInstance:
        return TaskInstance(
            dataset=original.dataset,
            task_id=original.task_id,
            prompt=artifacts.prompt,
            question=artifacts.prompt,
            answer=artifacts.solution,
            language=artifacts.language,
            entry_point=artifacts.entry_point,
            canonical_solutions=[artifacts.solution] if artifacts.solution else [],
            tests=TestSpec(
                kind=artifacts.test_kind,
                content=artifacts.tests,
                command=artifacts.test_command,
                workdir=artifacts.test_workdir,
                environment=dict(artifacts.test_environment),
                solution_filename=artifacts.solution_filename,
                test_filename=artifacts.test_filename,
                adapter_content=artifacts.adapter,
                adapter_filename=artifacts.adapter_filename,
                case_command=artifacts.case_command,
            ),
            meta=deepcopy(artifacts.meta),
            base_inputs=list(original.base_inputs),
            plus_inputs=list(original.plus_inputs),
        )


def run_from_config(
    config_path: str | Path,
    *,
    enforce_translation: bool = False,
    k_samples: Optional[int] = None,
    n_workers: Optional[int] = None,
    hallucinations_only: bool = False,
    save_audit_logs: bool = False,
    task_filter: Optional[List[str]] = None,
) -> Path:
    config_path = Path(config_path).expanduser().resolve()
    config = load_config(config_path)
    if enforce_translation:
        config.prompt_translation.enforce_translation = True
    if k_samples is not None:
        config.k_samples = int(k_samples)
    if n_workers is not None:
        config.n_workers = int(n_workers)
    else:
        config.n_workers = min(int(config.k_samples), 10)
    if hallucinations_only:
        config.hallucinations_only = True
    if save_audit_logs:
        config.save_audit_logs = True
    # Re-run validators after CLI overrides; Pydantic assignment validation is
    # not enabled on this model, so direct assignment alone is insufficient.
    config = PipelineConfig.model_validate(config.model_dump())
    repo_root = Path(__file__).resolve().parents[2]
    pipeline = AgenticDefectionPipeline(
        config,
        repo_root=repo_root,
        task_filter=task_filter,
    )
    return pipeline.run()
