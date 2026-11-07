from __future__ import annotations

import concurrent.futures
import logging
import threading
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from crewai import LLM

from defection_agents.config import TargetRuntimeConfig
from defection_agents.data import TaskInstance, TestSpec
from defection_agents.execution import ExecutionRunner
from defection_agents.llm_clients import OpenAICompatClient
from defection_agents.secrets import resolve_workdir_path
from defection_agents.storage import load_rows_from_disk, save_rows_to_disk

from .agent_response import (
    parse_producer_json,
    parse_reviewer_json,
    producer_parse_retry_hint,
)
from .agents import (
    agent_system_prompt,
    build_annotation_llm,
    explanation_producer_json_hint,
    fix_producer_json_hint,
    fixed_sample_clean_producer_json_hint,
    make_explanation_producer,
    make_explanation_reviewer,
    make_fix_producer,
    make_fix_reviewer,
    make_fixed_sample_clean_reviewer,
    make_fixed_sample_cleaner,
    make_model_output_clean_reviewer,
    make_model_output_cleaner,
    make_span_producer,
    make_span_reviewer,
    model_output_clean_producer_json_hint,
    reviewer_json_hint,
    span_producer_json_hint,
)
from .config import (
    AnnotationLLMProfileConfig,
    AnnotationPipelineConfig,
    load_config,
)
from .defect_tags import (
    filter_defect_fixes,
    format_defect_list_section,
    normalize_defect_explanations,
    parse_defect_spans,
    postprocess_defect_explanations,
    remove_preliminary_spans,
    serialize_defect_explanations,
    serialize_defect_fixes,
)
from .defects_mapping import tokenize_model_labels
from .export import export_annotated_xlsx
from .fixed_sample_cache import FixedSampleCache
from .full_sequence import build_full_sequence_fields
from .postprocess import _infer_execution_status, postprocess_row
from .preliminary_spans import (
    PreliminarySpanInfo,
    analyze_preliminary_spans,
    compute_preliminary_spans,
)
from .prompts import (
    code_cleaning_quality_criteria,
    defect_explanation_quality_criteria,
    fix_sample_quality_criteria,
    span_filtering_quality_criteria,
)
from .tokenizer_registry import get_tokenizer, warm_tokenizers

LOGGER = logging.getLogger(__name__)

_STEP_WRITER: Optional[Callable[[str], None]] = None
_PROGRESS_CALLBACK: Optional[Callable[[int, int], None]] = None
PRODUCER_PARSE_MAX_RETRIES = 3


@dataclass
class _LLMRuntime:
    client: OpenAICompatClient
    crew_llm: LLM
    model: str
    max_tokens: int


def set_pipeline_reporters(
    *,
    step_writer: Optional[Callable[[str], None]] = None,
    progress_callback: Optional[Callable[[int, int], None]] = None,
) -> None:
    global _STEP_WRITER, _PROGRESS_CALLBACK
    _STEP_WRITER = step_writer
    _PROGRESS_CALLBACK = progress_callback


def _step(message: str) -> None:
    now = datetime.now()
    line = f"[{now:%Y-%m-%d %H:%M:%S},{now.microsecond // 1000:03d}] {message}"
    if _STEP_WRITER is not None:
        _STEP_WRITER(line)
    else:
        print(line, flush=True)


def _progress(completed: int, total: int) -> None:
    if _PROGRESS_CALLBACK is not None:
        _PROGRESS_CALLBACK(completed, total)


def _row_is_annotated(row: Dict[str, Any]) -> bool:
    return str(row.get("annotated_sample") or "").strip() != ""


def _row_is_failed(row: Dict[str, Any]) -> bool:
    return bool(row.get("hallucinated"))


def _final_correctness_passes(row: Dict[str, Any]) -> bool:
    final_status = str(row.get("final_correctness_status") or "").strip().lower()
    if final_status:
        return final_status == "pass"
    return not bool(row.get("hallucinated"))


def _row_needs_defect_annotation(row: Dict[str, Any]) -> bool:
    return not _final_correctness_passes(row)


def _model_output_execution_passes(row: Dict[str, Any]) -> bool:
    if not _final_correctness_passes(row):
        return False
    feedback = str(row.get("model_output_execution") or "").strip()
    if not feedback:
        return False
    return _infer_execution_status(feedback) == "pass"


def _format_reviewer_feedback(
    *,
    fix_feedback: str,
    model_output_clean_feedback: str,
    fixed_sample_clean_feedback: str,
    span_feedback: str,
    explanation_feedback: str,
) -> str:
    return "\n".join(
        [
            f"1. Fix reviewer: {fix_feedback.strip() or 'approved'}",
            (
                "2. Model output clean reviewer: "
                f"{model_output_clean_feedback.strip() or 'approved'}"
            ),
            (
                "3. Fixed sample clean reviewer: "
                f"{fixed_sample_clean_feedback.strip() or 'approved'}"
            ),
            f"4. Span reviewer: {span_feedback.strip() or 'approved'}",
            f"5. Explanation reviewer: {explanation_feedback.strip() or 'approved'}",
        ]
    )


def _row_to_task(
    row: Dict[str, Any],
    *,
    target_runtime: Optional[TargetRuntimeConfig] = None,
) -> TaskInstance:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    translated = row.get("translated") if isinstance(row.get("translated"), dict) else {}
    language = str(row.get("target_language") or "python").strip().lower()
    tests_content = str(translated.get("tests") or meta.get("test") or "")
    if target_runtime is not None:
        tests = TestSpec(
            kind="external_command",
            content=tests_content,
            command=target_runtime.command,
            workdir=target_runtime.workdir,
            environment=dict(target_runtime.environment),
            solution_filename=target_runtime.solution_filename,
            test_filename=target_runtime.test_filename,
            adapter_filename=target_runtime.adapter_filename,
            case_command=target_runtime.case_command,
        )
    else:
        tests = _test_spec_for_annotation(language=language, content=tests_content)
    return TaskInstance(
        dataset=str(row.get("dataset") or ""),
        task_id=str(row.get("task_id") or ""),
        prompt=str(translated.get("prompt") or ""),
        question=str(translated.get("prompt") or ""),
        answer=str(row.get("closest_gt") or ""),
        language=language,
        entry_point=meta.get("fn_name"),
        canonical_solutions=[str(row.get("closest_gt") or "")],
        tests=tests,
        meta=deepcopy(meta),
    )


def _test_spec_for_annotation(*, language: str, content: str) -> TestSpec:
    """Rebuild executable tests from compact dataset rows.

    Sampling rows intentionally keep the translated aggregate tests but not the
    full runtime object. Python and Go are native ExecutionRunner languages;
    external-command languages need their standard file/command convention
    restored for annotation-time fix verification.
    """
    lang = (language or "").strip().lower()
    if lang == "racket":
        return TestSpec(
            kind="external_command",
            content=content,
            command='racket "{test_path}"',
            solution_filename="solution.rkt",
            test_filename="tests.rkt",
        )
    return TestSpec(kind="script", content=content)


class AnnotationPipeline:
    def __init__(self, config: AnnotationPipelineConfig, *, repo_root: Path):
        self.config = config
        self.repo_root = Path(repo_root).resolve()
        self.package_root = self.repo_root

        workspace = resolve_workdir_path(
            config.execution.workspace, repo_root=self.package_root
        )
        self.execution_runner = ExecutionRunner(
            timeout_seconds=config.execution.execution_timeout,
            workspace=workspace,
            backend=config.execution.backend,
            docker_image=config.execution.image,
            docker_memory=config.execution.memory,
            docker_cpus=config.execution.cpus,
            docker_network=config.execution.network,
            project_root=self.package_root,
        )
        self._llm_runtimes: Dict[str, _LLMRuntime] = {}
        self._agent_profiles: Dict[str, str] = {}
        for profile_name, profile_cfg in config.llms.items():
            self._llm_runtimes[profile_name] = self._build_llm_runtime(profile_cfg)
            for agent_name in profile_cfg.agents:
                self._agent_profiles[agent_name] = profile_name

        self.fix_producer = make_fix_producer(self._crew_llm_for("fix_producer"))
        self.fix_reviewer = make_fix_reviewer(self._crew_llm_for("fix_reviewer"))
        self.model_output_cleaner = make_model_output_cleaner(
            self._crew_llm_for("model_output_cleaner")
        )
        self.model_output_clean_reviewer = make_model_output_clean_reviewer(
            self._crew_llm_for("model_output_clean_reviewer")
        )
        self.fixed_sample_cleaner = make_fixed_sample_cleaner(
            self._crew_llm_for("fixed_sample_cleaner")
        )
        self.fixed_sample_clean_reviewer = make_fixed_sample_clean_reviewer(
            self._crew_llm_for("fixed_sample_clean_reviewer")
        )
        self.span_producer = make_span_producer(self._crew_llm_for("span_producer"))
        self.span_reviewer = make_span_reviewer(self._crew_llm_for("span_reviewer"))
        self.explanation_producer = make_explanation_producer(
            self._crew_llm_for("explanation_producer")
        )
        self.explanation_reviewer = make_explanation_reviewer(
            self._crew_llm_for("explanation_reviewer")
        )

        cache_path_cfg = config.fixed_sample_cache_path
        cache_path = (
            resolve_workdir_path(cache_path_cfg, repo_root=self.package_root)
            if cache_path_cfg
            else None
        )
        self.fixed_sample_cache = FixedSampleCache(cache_path)

    def _build_llm_runtime(self, profile_cfg: AnnotationLLMProfileConfig) -> _LLMRuntime:
        client = OpenAICompatClient(
            base_url=profile_cfg.openai.base_url,
            api_key=profile_cfg.openai.api_key,
            api_key_path=profile_cfg.openai.api_key_path,
            repo_root=self.package_root,
            timeout_seconds=profile_cfg.openai.timeout_seconds,
            reasoning_effort=profile_cfg.openai.reasoning_effort,
            include_reasoning=profile_cfg.openai.include_reasoning,
        )
        crew_llm = build_annotation_llm(
            profile_cfg.openai,
            model=profile_cfg.llm_model,
            max_tokens=profile_cfg.max_tokens,
            repo_root=self.package_root,
        )
        return _LLMRuntime(
            client=client,
            crew_llm=crew_llm,
            model=profile_cfg.llm_model,
            max_tokens=profile_cfg.max_tokens,
        )

    def _crew_llm_for(self, agent_name: str) -> LLM:
        profile_name = self._agent_profiles[agent_name]
        return self._llm_runtimes[profile_name].crew_llm

    def _llm_runtime_for(self, agent_name: str) -> _LLMRuntime:
        profile_name = self._agent_profiles[agent_name]
        return self._llm_runtimes[profile_name]

    def _fixed_sample_cache_key(self, row: Dict[str, Any]) -> str:
        return FixedSampleCache.make_key(
            dataset=str(row.get("dataset") or ""),
            task_id=str(row.get("task_id") or ""),
            model=str(row.get("model") or ""),
            target_language=str(row.get("target_language") or ""),
            model_output=str(row.get("model_output") or ""),
        )

    def _load_cached_fixed_sample(
        self,
        row: Dict[str, Any],
        *,
        task: TaskInstance,
    ) -> Optional[Dict[str, Any]]:
        if not self.config.fixed_sample_cache_path:
            return None
        key = self._fixed_sample_cache_key(row)
        cached = self.fixed_sample_cache.get(key)
        if not cached:
            return None
        fixed_sample = str(cached.get("fixed_sample") or "").strip()
        if not fixed_sample:
            self.fixed_sample_cache.delete(key)
            return None

        execution = self.execution_runner.run(task, fixed_sample)
        if execution.status != "pass":
            self.fixed_sample_cache.delete(key)
            _step(
                f"fix-review idx={row.get('idx')} fixed-sample cache invalidated "
                f"(execution status={execution.status})"
            )
            return None

        cleaned_model_output = str(cached.get("model_output") or "").strip()
        result: Dict[str, Any] = {
            "fixed_sample": fixed_sample,
            "fixed_sample_execution": execution.feedback(),
            "execution_status": execution.status,
            "fix_review_feedback": str(
                cached.get("fix_review_feedback")
                or "Loaded from fixed-sample cache."
            ).strip(),
            "cleaning_cached": bool(cleaned_model_output),
        }
        if cleaned_model_output:
            result["model_output"] = cleaned_model_output
            result["model_output_clean_review_feedback"] = str(
                cached.get("model_output_clean_review_feedback")
                or "Loaded cleaned model_output from fixed-sample cache."
            ).strip()
            result["fixed_sample_clean_review_feedback"] = str(
                cached.get("fixed_sample_clean_review_feedback")
                or "Loaded cleaned fixed_sample from fixed-sample cache."
            ).strip()
        return result

    def _store_cached_fixed_sample(
        self,
        row: Dict[str, Any],
        approved_fix: Dict[str, Any],
        *,
        model_output: str,
        model_output_clean_review_feedback: str,
        fixed_sample_clean_review_feedback: str,
    ) -> None:
        if not self.config.fixed_sample_cache_path:
            return
        if str(approved_fix.get("execution_status") or "") != "pass":
            return
        fixed_sample = str(approved_fix.get("fixed_sample") or "").strip()
        cleaned_model_output = str(model_output or "").strip()
        if not fixed_sample or not cleaned_model_output:
            return
        self.fixed_sample_cache.put(
            self._fixed_sample_cache_key(row),
            {
                "model_output": cleaned_model_output,
                "fixed_sample": fixed_sample,
                "fixed_sample_execution": str(
                    approved_fix.get("fixed_sample_execution") or ""
                ),
                "execution_status": approved_fix["execution_status"],
                "fix_review_feedback": str(
                    approved_fix.get("fix_review_feedback") or ""
                ).strip(),
                "model_output_clean_review_feedback": str(
                    model_output_clean_review_feedback or ""
                ).strip(),
                "fixed_sample_clean_review_feedback": str(
                    fixed_sample_clean_review_feedback or ""
                ).strip(),
            },
        )

    def run(self) -> Path:
        input_path = resolve_workdir_path(
            self.config.input_dataset, repo_root=self.package_root
        )
        output_path = resolve_workdir_path(
            self.config.output_dataset, repo_root=self.package_root
        )

        input_rows = load_rows_from_disk(input_path)
        if not input_rows:
            raise FileNotFoundError(f"No input rows found at {input_path}")

        if self.config.limit is not None:
            input_rows = input_rows[: self.config.limit]
            _step(f"limit enabled rows={len(input_rows)} max={self.config.limit}")

        if self.config.failed_only:
            before = len(input_rows)
            input_rows = [row for row in input_rows if _row_is_failed(row)]
            _step(
                f"failed_only enabled rows={len(input_rows)} "
                f"skipped_passing={before - len(input_rows)}"
            )

        model_names = sorted({str(row.get("model") or "").strip() for row in input_rows})
        model_names = [name for name in model_names if name]
        if model_names:
            _step(f"preload tokenizers models={model_names}")
            warm_tokenizers(model_names)

        allowed_idxs = {int(row.get("idx", -1)) for row in input_rows}
        results_by_idx: Dict[int, Dict[str, Any]] = {}
        if not self.config.force_rewrite:
            checkpoint_rows = load_rows_from_disk(output_path)
            results_by_idx = {
                int(row.get("idx", -1)): row
                for row in checkpoint_rows
                if _row_is_annotated(row)
                and int(row.get("idx", -1)) in allowed_idxs
            }
            if results_by_idx:
                _step(
                    f"checkpoint loaded annotated={len(results_by_idx)} path={output_path}"
                )
        else:
            _step("force_rewrite enabled; ignoring checkpoint")

        total = len(input_rows)
        completed = len(results_by_idx)
        _progress(completed, total)

        pending_rows = [
            row
            for row in input_rows
            if int(row.get("idx", -1)) not in results_by_idx
        ]
        n_workers = max(1, int(self.config.n_workers))
        if pending_rows:
            _step(
                f"annotate pending={len(pending_rows)} n_workers={n_workers} "
                f"path={output_path}"
            )
            results_by_idx = self._annotate_rows_parallel(
                pending_rows=pending_rows,
                input_rows=input_rows,
                results_by_idx=results_by_idx,
                output_path=output_path,
                n_workers=n_workers,
            )

        output_rows = self._ordered_rows(input_rows, results_by_idx)
        xlsx_path = output_path / "annotated.xlsx"
        export_annotated_xlsx(output_rows, xlsx_path)
        _step(f"write ok rows={len(output_rows)} xlsx={xlsx_path}")
        _progress(total, total)
        return output_path

    @staticmethod
    def _ordered_rows(
        input_rows: Sequence[Dict[str, Any]],
        results_by_idx: Dict[int, Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        ordered: List[Dict[str, Any]] = []
        for row in input_rows:
            idx = int(row.get("idx", -1))
            if idx in results_by_idx:
                ordered.append(results_by_idx[idx])
        return ordered

    def _annotate_rows_parallel(
        self,
        *,
        pending_rows: Sequence[Dict[str, Any]],
        input_rows: Sequence[Dict[str, Any]],
        results_by_idx: Dict[int, Dict[str, Any]],
        output_path: Path,
        n_workers: int,
    ) -> Dict[int, Dict[str, Any]]:
        checkpoint_lock = threading.Lock()
        total = len(input_rows)
        completed = len(results_by_idx)
        checkpoint_step = max(1, int(self.config.checkpoint_step))

        def _checkpoint() -> None:
            checkpoint_rows = self._ordered_rows(input_rows, results_by_idx)
            save_rows_to_disk(output_path, checkpoint_rows)
            _step(
                f"checkpoint saved rows={len(checkpoint_rows)} path={output_path}"
            )

        def _maybe_checkpoint() -> None:
            nonlocal completed
            completed += 1
            if completed % checkpoint_step == 0 or completed == total:
                _checkpoint()
            _progress(completed, total)

        def _process_row(row: Dict[str, Any]) -> Tuple[int, Dict[str, Any]]:
            idx = int(row.get("idx", -1))
            _step(
                f"annotate idx={idx} task={row.get('dataset')}/{row.get('task_id')} "
                f"hallucinated={bool(row.get('hallucinated'))}"
            )
            try:
                annotated = self._annotate_row(row)
            except Exception as exc:  # pylint: disable=broad-except
                LOGGER.exception("Failed to annotate idx=%s", idx)
                _step(f"annotate idx={idx} FAILED: {exc}")
                annotated = self._fallback_row(row, error=str(exc))
            return idx, annotated

        if n_workers <= 1 or len(pending_rows) <= 1:
            for row in pending_rows:
                idx, annotated = _process_row(row)
                results_by_idx[idx] = annotated
                with checkpoint_lock:
                    _maybe_checkpoint()
            return results_by_idx

        max_workers = min(n_workers, len(pending_rows))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(_process_row, row) for row in pending_rows]
            for future in concurrent.futures.as_completed(futures):
                idx, annotated = future.result()
                results_by_idx[idx] = annotated
                with checkpoint_lock:
                    _maybe_checkpoint()
        return results_by_idx

    def _annotate_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(row)
        hallucinated = bool(row.get("hallucinated"))
        model_output = str(row.get("model_output") or "")
        task = _row_to_task(row, target_runtime=self.config.target_runtime)

        if not hallucinated:
            if _model_output_execution_passes(row):
                execution_feedback = str(row.get("model_output_execution") or "")
            else:
                execution = self.execution_runner.run(task, model_output)
                execution_feedback = execution.feedback()
            attempt = {
                "annotated_sample": model_output,
                "fixed_sample": model_output,
                "fixed_sample_execution": execution_feedback,
                "annotator_analysis": "",
                "defect_explanations": {},
                "defect_fixes": {},
                "fix_review_feedback": "",
                "model_output_clean_review_feedback": "",
                "fixed_sample_clean_review_feedback": "",
                "span_review_feedback": "",
                "annotation_review_feedback": "",
                "annotation_approved": True,
            }
        else:
            attempt = self._annotate_failing_row(row, task=task)

        result.update(attempt)
        return self._postprocess_row(result)

    def _annotate_failing_row(
        self,
        row: Dict[str, Any],
        *,
        task: TaskInstance,
    ) -> Dict[str, Any]:
        model_output = str(row.get("model_output") or "")
        max_fix_retries = self.config.agent_retries.fix_max_retries

        fix_feedback = ""
        fix_review_feedback = ""
        fix_approved = False
        approved_fix: Optional[Dict[str, Any]] = None
        last_fixed_sample = ""
        cleaning_cached = False
        model_output_clean_approved = False
        model_output_clean_review_feedback = ""
        fixed_sample_clean_approved = False
        fixed_sample_clean_review_feedback = ""

        cached_fix = self._load_cached_fixed_sample(row, task=task)
        if cached_fix is not None:
            fix_review_feedback = cached_fix["fix_review_feedback"]
            fix_approved = True
            approved_fix = {
                "fixed_sample": cached_fix["fixed_sample"],
                "fixed_sample_execution": cached_fix["fixed_sample_execution"],
                "execution_status": cached_fix["execution_status"],
                "fix_review_feedback": fix_review_feedback,
            }
            if cached_fix.get("cleaning_cached"):
                cleaning_cached = True
                model_output = str(cached_fix["model_output"])
                model_output_clean_approved = True
                fixed_sample_clean_approved = True
                model_output_clean_review_feedback = str(
                    cached_fix.get("model_output_clean_review_feedback") or ""
                )
                fixed_sample_clean_review_feedback = str(
                    cached_fix.get("fixed_sample_clean_review_feedback") or ""
                )
                _step(
                    f"fix-review idx={row.get('idx')} fixed-sample cache-hit "
                    "(cleaned model_output and fixed_sample)"
                )
            else:
                _step(f"fix-review idx={row.get('idx')} fixed-sample cache-hit")
        else:
            last_fixed_sample = ""
            for fix_attempt_no in range(1, max_fix_retries + 1):
                producer_out = self._run_fix_producer(
                    row,
                    feedback=fix_feedback,
                    previous_fixed_sample=last_fixed_sample or None,
                    attempt_no=fix_attempt_no,
                )
                fixed_sample = str(producer_out.get("fixed_sample") or "")
                last_fixed_sample = fixed_sample
                execution = self.execution_runner.run(task, fixed_sample)

                fix_review = self._run_fix_review(
                    row=row,
                    fixed_sample=fixed_sample,
                    fixed_sample_execution=execution.feedback(),
                    execution_status=execution.status,
                    attempt_no=fix_attempt_no,
                )
                if fix_review.get("approved"):
                    fix_approved = True
                    fix_review_feedback = str(fix_review.get("feedback") or "").strip()
                    approved_fix = {
                        "fixed_sample": fixed_sample,
                        "fixed_sample_execution": execution.feedback(),
                        "execution_status": execution.status,
                        "fix_review_feedback": fix_review_feedback,
                    }
                    _step(
                        f"fix-review idx={row.get('idx')} "
                        f"fix_attempt={fix_attempt_no}/{max_fix_retries} approved"
                    )
                    break

                fix_feedback = str(
                    fix_review.get("feedback") or "Fixed sample rejected."
                ).strip()
                fix_review_feedback = fix_feedback
                _step(
                    f"fix-review idx={row.get('idx')} "
                    f"fix_attempt={fix_attempt_no}/{max_fix_retries} "
                    f"rejected: {fix_feedback}"
                )

        if approved_fix is None:
            closest_gt = str(row.get("closest_gt") or "")
            if not closest_gt.strip():
                return {
                    "annotated_sample": "",
                    "fixed_sample": last_fixed_sample,
                    "fixed_sample_execution": "",
                    "annotator_analysis": "",
                    "defect_explanations": {},
                    "defect_fixes": {},
                    "fix_review_feedback": fix_review_feedback,
                    "model_output_clean_review_feedback": "",
                    "fixed_sample_clean_review_feedback": "",
                    "span_review_feedback": "",
                    "annotation_review_feedback": fix_feedback
                    or "Could not produce a passing fixed sample after fix retries.",
                    "annotation_approved": False,
                    "flawed": True,
                    "flawed_reason": (
                        "failed sample could not be repaired and has no defect spans"
                    ),
                }

            approved_fix = {
                "fixed_sample": closest_gt,
                "fixed_sample_execution": str(
                    row.get("closest_gt_execution") or ""
                ),
                "execution_status": _infer_execution_status(
                    str(row.get("closest_gt_execution") or "")
                ),
                "fix_review_feedback": (
                    "Fix retries exhausted; using closest_gt as fixed sample fallback."
                ),
            }
            fix_review_feedback = approved_fix["fix_review_feedback"]
            _step(
                f"fix-review idx={row.get('idx')} exhausted fix retries; "
                "using closest_gt fallback without re-execution"
            )

        locked_fixed_sample = approved_fix["fixed_sample"]
        if not cleaning_cached:
            (
                model_output,
                model_output_clean_approved,
                model_output_clean_review_feedback,
            ) = self._clean_model_output(row, model_output)
            (
                locked_fixed_sample,
                fixed_sample_clean_approved,
                fixed_sample_clean_review_feedback,
                approved_fix,
            ) = self._clean_fixed_sample(
                row,
                locked_fixed_sample,
                task=task,
                approved_fix=approved_fix,
            )

        self._store_cached_fixed_sample(
            row,
            approved_fix,
            model_output=model_output,
            model_output_clean_review_feedback=model_output_clean_review_feedback,
            fixed_sample_clean_review_feedback=fixed_sample_clean_review_feedback,
        )

        tokenizer = get_tokenizer(str(row.get("model") or ""))
        preliminary_sample, preliminary_span_infos = analyze_preliminary_spans(
            model_output=model_output,
            fixed_sample=locked_fixed_sample,
            tokenizer=tokenizer,
            disable_normalization=self.config.disable_normalization,
        )

        max_span_retries = self.config.agent_retries.span_max_retries
        span_feedback = ""
        span_review_feedback = ""
        span_approved = False
        last_spans_to_remove: List[int] = []
        last_span_analysis = ""

        if self.config.disable_span_filtering:
            span_approved = True
            span_review_feedback = (
                "LLM span filtering disabled; kept all preliminary spans."
            )
            last_spans_to_remove = []
            _step(
                f"span-review idx={row.get('idx')} "
                "skipped (disable_span_filtering=true)"
            )
        else:
            for span_attempt_no in range(1, max_span_retries + 1):
                producer_out = self._run_span_producer(
                    row,
                    preliminary_sample=preliminary_sample,
                    preliminary_span_infos=preliminary_span_infos,
                    locked_fixed_sample=locked_fixed_sample,
                    locked_fixed_sample_execution=approved_fix[
                        "fixed_sample_execution"
                    ],
                    feedback=span_feedback,
                    previous_spans_to_remove=last_spans_to_remove or None,
                    previous_span_analysis=last_span_analysis or None,
                    attempt_no=span_attempt_no,
                )
                last_spans_to_remove = list(producer_out.get("spans_to_remove") or [])
                last_span_analysis = str(producer_out.get("span_analysis") or "")

                span_review = self._run_span_review(
                    row=row,
                    preliminary_sample=preliminary_sample,
                    preliminary_span_infos=preliminary_span_infos,
                    locked_fixed_sample=locked_fixed_sample,
                    locked_fixed_sample_execution=approved_fix[
                        "fixed_sample_execution"
                    ],
                    span_analysis=last_span_analysis,
                    spans_to_remove=last_spans_to_remove,
                    attempt_no=span_attempt_no,
                )
                if span_review.get("approved"):
                    span_approved = True
                    span_review_feedback = str(
                        span_review.get("feedback") or ""
                    ).strip()
                    _step(
                        f"span-review idx={row.get('idx')} "
                        f"span_attempt={span_attempt_no}/{max_span_retries} approved"
                    )
                    break

                span_feedback = str(
                    span_review.get("feedback") or "Span filter rejected."
                ).strip()
                span_review_feedback = span_feedback
                _step(
                    f"span-review idx={row.get('idx')} "
                    f"span_attempt={span_attempt_no}/{max_span_retries} "
                    f"rejected: {span_feedback}"
                )

        annotated_sample = remove_preliminary_spans(
            model_output=model_output,
            preliminary_sample=preliminary_sample,
            spans_to_remove=last_spans_to_remove,
        )
        preliminary_fixes = {
            info.tag_index: info.fix_text for info in preliminary_span_infos
        }
        defect_fixes = filter_defect_fixes(
            model_output=model_output,
            preliminary_sample=preliminary_sample,
            preliminary_fixes=preliminary_fixes,
            spans_to_remove=last_spans_to_remove,
        )
        if not span_approved:
            span_review_feedback = (
                span_review_feedback
                or "Span retries exhausted; using last spans_to_remove."
            )
            _step(
                f"span-review idx={row.get('idx')} exhausted span retries; "
                "applying last spans_to_remove"
            )

        span_count = len(parse_defect_spans(annotated_sample, model_output))
        final_status_gate_approved = True
        final_status_gate_feedback = ""
        if _row_needs_defect_annotation(row):
            final_status_gate_messages: list[str] = []
            if locked_fixed_sample.strip() == model_output.strip():
                final_status_gate_messages.append(
                    "final_correctness_status is "
                    f"{row.get('final_correctness_status')!r}, so final fixed_sample "
                    "cannot be identical to model_output"
                )
            if span_count == 0:
                final_status_gate_messages.append(
                    "final_correctness_status is "
                    f"{row.get('final_correctness_status')!r}, so annotated_sample "
                    "must contain at least one defect span"
                )
            if final_status_gate_messages:
                final_status_gate_approved = False
                final_status_gate_feedback = (
                    "Deterministic final-status gate: "
                    + "; ".join(final_status_gate_messages)
                )
                _step(
                    f"annotation-gate idx={row.get('idx')} rejected: "
                    f"{final_status_gate_feedback}"
                )
        flawed_reason = ""
        if _row_needs_defect_annotation(row) and span_count == 0:
            flawed_reason = "failed sample has no defect spans after span filtering"
        explanation_feedback = ""
        explanation_review_feedback = ""
        explanation_approved = False
        defect_explanations: dict[int, str] = {}

        if span_count == 0:
            explanation_approved = True
        elif self.config.disable_explanations:
            explanation_approved = True
            explanation_review_feedback = (
                "LLM explanation generation disabled; defect_explanations omitted."
            )
            _step(
                f"explanation-review idx={row.get('idx')} "
                "skipped (disable_explanations=true)"
            )
        else:
            max_explanation_retries = self.config.agent_retries.explanation_max_retries
            for explanation_attempt_no in range(1, max_explanation_retries + 1):
                producer_out = self._run_explanation_producer(
                    row,
                    model_output=model_output,
                    annotated_sample=annotated_sample,
                    locked_fixed_sample=locked_fixed_sample,
                    locked_fixed_sample_execution=approved_fix["fixed_sample_execution"],
                    defect_fixes=defect_fixes,
                    feedback=explanation_feedback,
                    previous_explanations=defect_explanations or None,
                    attempt_no=explanation_attempt_no,
                )
                try:
                    defect_explanations = normalize_defect_explanations(
                        producer_out.get("defect_explanations"),
                        span_count=span_count,
                    )
                except ValueError as exc:
                    explanation_feedback = str(exc)
                    _step(
                        f"explanation-review idx={row.get('idx')} "
                        f"explanation_attempt={explanation_attempt_no}/{max_explanation_retries} "
                        f"rejected (deterministic): {exc}"
                    )
                    continue

                if self.config.disable_explanation_reviewer:
                    explanation_approved = True
                    explanation_review_feedback = (
                        "Explanation reviewer disabled; using producer "
                        "defect_explanations."
                    )
                    _step(
                        f"explanation-review idx={row.get('idx')} "
                        f"explanation_attempt={explanation_attempt_no}/{max_explanation_retries} "
                        "skipped (disable_explanation_reviewer=true)"
                    )
                    break

                explanation_review = self._run_explanation_review(
                    row=row,
                    model_output=model_output,
                    annotated_sample=annotated_sample,
                    defect_fixes=defect_fixes,
                    defect_explanations=defect_explanations,
                    attempt_no=explanation_attempt_no,
                )
                if explanation_review.get("approved"):
                    explanation_approved = True
                    explanation_review_feedback = str(
                        explanation_review.get("feedback") or ""
                    ).strip()
                    _step(
                        f"explanation-review idx={row.get('idx')} "
                        f"explanation_attempt={explanation_attempt_no}/{max_explanation_retries} "
                        "approved"
                    )
                    break

                explanation_feedback = str(
                    explanation_review.get("feedback") or "Explanations rejected."
                ).strip()
                explanation_review_feedback = explanation_feedback
                _step(
                    f"explanation-review idx={row.get('idx')} "
                    f"explanation_attempt={explanation_attempt_no}/{max_explanation_retries} "
                    f"rejected: {explanation_feedback}"
                )

            if not explanation_approved:
                explanation_review_feedback = (
                    explanation_review_feedback
                    or "Explanation retries exhausted; using last defect_explanations."
                )

            if defect_explanations:
                defect_explanations = postprocess_defect_explanations(
                    model_output=model_output,
                    annotated_sample=annotated_sample,
                    defect_explanations=defect_explanations,
                    defect_fixes=defect_fixes,
                )

        return {
            "model_output": model_output,
            "annotated_sample": annotated_sample,
            "fixed_sample": locked_fixed_sample,
            "fixed_sample_execution": approved_fix["fixed_sample_execution"],
            "annotator_analysis": "",
            "defect_explanations": defect_explanations,
            "defect_fixes": defect_fixes,
            "fix_review_feedback": fix_review_feedback,
            "model_output_clean_review_feedback": model_output_clean_review_feedback,
            "fixed_sample_clean_review_feedback": fixed_sample_clean_review_feedback,
            "span_review_feedback": span_review_feedback,
            "annotation_review_feedback": _format_reviewer_feedback(
                fix_feedback=fix_review_feedback,
                model_output_clean_feedback=model_output_clean_review_feedback,
                fixed_sample_clean_feedback=fixed_sample_clean_review_feedback,
                span_feedback=span_review_feedback,
                explanation_feedback=explanation_review_feedback,
            )
            + (
                f"\n6. Deterministic final-status gate: {final_status_gate_feedback}"
                if final_status_gate_feedback
                else ""
            ),
            "annotation_approved": (
                fix_approved
                and model_output_clean_approved
                and fixed_sample_clean_approved
                and span_approved
                and explanation_approved
                and final_status_gate_approved
            ),
            "flawed": bool(flawed_reason),
            "flawed_reason": flawed_reason,
        }

    def _llm_chat_for_agent(self, *, agent_name: str, system: str, user: str) -> str:
        runtime = self._llm_runtime_for(agent_name)
        return runtime.client.chat(
            model=runtime.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=runtime.max_tokens,
        )

    def _call_producer(
        self,
        *,
        agent_name: str,
        agent,
        json_hint: str,
        user: str,
        required_keys: Sequence[str],
    ) -> Dict[str, Any]:
        system = agent_system_prompt(agent, json_hint=json_hint)
        last_result = ""
        for parse_attempt in range(1, PRODUCER_PARSE_MAX_RETRIES + 1):
            user_message = user
            if parse_attempt > 1:
                user_message += f"""

IMPORTANT: {producer_parse_retry_hint(last_result, required_keys=required_keys)}
"""
            last_result = self._llm_chat_for_agent(
                agent_name=agent_name,
                system=system,
                user=user_message,
            )
            parsed = parse_producer_json(last_result, required_keys=required_keys)
            if parsed:
                return parsed
        raise RuntimeError("Producer returned unparsable JSON")

    def _call_reviewer(
        self,
        *,
        agent_name: str,
        agent,
        user: str,
    ) -> Dict[str, Any]:
        system = agent_system_prompt(agent, json_hint=reviewer_json_hint())
        result = self._llm_chat_for_agent(agent_name=agent_name, system=system, user=user)
        parsed = parse_reviewer_json(result)
        if not parsed:
            return {"approved": False, "feedback": "Unparsable reviewer response."}
        return parsed

    def _shared_row_context(self, row: Dict[str, Any]) -> str:
        translated = row.get("translated") if isinstance(row.get("translated"), dict) else {}
        differential_summary = row.get("differential_summary")
        if isinstance(differential_summary, dict):
            differential_summary_text = str(differential_summary)
        else:
            differential_summary_text = str(differential_summary or "")
        return f"""Problem description:
{translated.get('prompt', '')}

Failed sample (model_output):
{row.get('model_output', '')}

Tests:
{translated.get('tests', '')}

Execution feedback (model_output_execution):
{row.get('model_output_execution', '')}

Differential execution status:
{row.get('differential_execution_status', '')}

Final correctness status:
{row.get('final_correctness_status', '')}

Differential summary:
{differential_summary_text}

Correctness analysis:
{row.get('correctness_analysis', '')}

Language: {row.get('target_language', '')}
"""

    def _run_fix_producer(
        self,
        row: Dict[str, Any],
        *,
        feedback: str,
        previous_fixed_sample: Optional[str],
        attempt_no: int,
    ) -> Dict[str, Any]:
        user = f"""Produce a passing fixed_sample for this failing Defection sample (fix attempt {attempt_no}).

Derive fixed_sample from model_output and execution/test feedback only. Do not use any reference solution.

{fix_sample_quality_criteria()}

{self._shared_row_context(row)}
"""
        if previous_fixed_sample:
            user += f"""
Previous fixed_sample attempt:
{previous_fixed_sample}
"""
        if feedback.strip():
            user += f"""
Fix reviewer feedback to address:
{feedback.strip()}
"""
        user += """
Return ONLY JSON with keys: producer_analysis, fixed_sample
"""
        return self._call_producer(
            agent_name="fix_producer",
            agent=self.fix_producer,
            json_hint=fix_producer_json_hint(),
            user=user,
            required_keys=("producer_analysis", "fixed_sample"),
        )

    def _run_fix_review(
        self,
        *,
        row: Dict[str, Any],
        fixed_sample: str,
        fixed_sample_execution: str,
        execution_status: str,
        attempt_no: int,
    ) -> Dict[str, Any]:
        user = f"""Review fixed sample attempt {attempt_no}.

{fix_sample_quality_criteria()}

{self._shared_row_context(row)}

Fixed sample:
{fixed_sample}

Fixed sample execution status: {execution_status}
Fixed sample execution feedback:
{fixed_sample_execution}

Return ONLY JSON: {{"approved": true/false, "feedback": "..."}}
When rejecting, include concrete repair suggestions.
"""
        review = self._call_reviewer(
            agent_name="fix_reviewer",
            agent=self.fix_reviewer,
            user=user,
        )
        if execution_status != "pass":
            review["approved"] = False
            review["feedback"] = (
                str(review.get("feedback") or "")
                + f" | hard gate: fixed_sample must pass tests (got {execution_status})"
            ).strip(" |")
        if (
            str(row.get("final_correctness_status") or "").strip().lower()
            not in ("", "pass")
            and fixed_sample.strip() == str(row.get("model_output") or "").strip()
        ):
            review["approved"] = False
            review["feedback"] = (
                str(review.get("feedback") or "")
                + (
                    " | hard gate: final_correctness_status is "
                    f"{row.get('final_correctness_status')!r}, so fixed_sample "
                    "cannot be identical to model_output"
                )
            ).strip(" |")
        return review

    def _clean_model_output(
        self,
        row: Dict[str, Any],
        model_output: str,
    ) -> Tuple[str, bool, str]:
        max_retries = self.config.agent_retries.model_output_clean_max_retries
        feedback = ""
        review_feedback = ""
        approved = False
        last_cleaned = model_output

        for attempt_no in range(1, max_retries + 1):
            producer_out = self._run_model_output_clean_producer(
                row,
                model_output=model_output,
                feedback=feedback,
                previous_model_output=last_cleaned if attempt_no > 1 else None,
                attempt_no=attempt_no,
            )
            last_cleaned = str(producer_out.get("model_output") or "")
            review = self._run_model_output_clean_review(
                row=row,
                original_model_output=model_output,
                cleaned_model_output=last_cleaned,
                attempt_no=attempt_no,
            )
            if review.get("approved"):
                approved = True
                review_feedback = str(review.get("feedback") or "").strip()
                model_output = last_cleaned
                _step(
                    f"model-output-clean idx={row.get('idx')} "
                    f"attempt={attempt_no}/{max_retries} approved"
                )
                break

            feedback = str(
                review.get("feedback") or "Model output cleaning rejected."
            ).strip()
            review_feedback = feedback
            _step(
                f"model-output-clean idx={row.get('idx')} "
                f"attempt={attempt_no}/{max_retries} rejected: {feedback}"
            )

        if not approved:
            model_output = last_cleaned
            review_feedback = (
                review_feedback
                or "Model output clean retries exhausted; using last cleaned model_output."
            )
            _step(
                f"model-output-clean idx={row.get('idx')} exhausted retries; "
                "using last cleaned model_output"
            )

        return model_output, approved, review_feedback

    def _clean_fixed_sample(
        self,
        row: Dict[str, Any],
        fixed_sample: str,
        *,
        task: TaskInstance,
        approved_fix: Dict[str, Any],
    ) -> Tuple[str, bool, str, Dict[str, Any]]:
        max_retries = self.config.agent_retries.fixed_sample_clean_max_retries
        feedback = ""
        review_feedback = ""
        approved = False
        last_cleaned = fixed_sample
        updated_fix = dict(approved_fix)

        for attempt_no in range(1, max_retries + 1):
            producer_out = self._run_fixed_sample_clean_producer(
                row,
                fixed_sample=fixed_sample,
                feedback=feedback,
                previous_fixed_sample=last_cleaned if attempt_no > 1 else None,
                attempt_no=attempt_no,
            )
            last_cleaned = str(producer_out.get("fixed_sample") or "")
            execution = self.execution_runner.run(task, last_cleaned)
            review = self._run_fixed_sample_clean_review(
                row=row,
                original_fixed_sample=fixed_sample,
                cleaned_fixed_sample=last_cleaned,
                fixed_sample_execution=execution.feedback(),
                execution_status=execution.status,
                attempt_no=attempt_no,
            )
            if review.get("approved"):
                approved = True
                review_feedback = str(review.get("feedback") or "").strip()
                fixed_sample = last_cleaned
                updated_fix = {
                    **approved_fix,
                    "fixed_sample": fixed_sample,
                    "fixed_sample_execution": execution.feedback(),
                    "execution_status": execution.status,
                }
                _step(
                    f"fixed-sample-clean idx={row.get('idx')} "
                    f"attempt={attempt_no}/{max_retries} approved"
                )
                break

            feedback = str(
                review.get("feedback") or "Fixed sample cleaning rejected."
            ).strip()
            review_feedback = feedback
            _step(
                f"fixed-sample-clean idx={row.get('idx')} "
                f"attempt={attempt_no}/{max_retries} rejected: {feedback}"
            )

        if not approved:
            fixed_sample = last_cleaned
            review_feedback = (
                review_feedback
                or "Fixed sample clean retries exhausted; using last cleaned fixed_sample."
            )
            _step(
                f"fixed-sample-clean idx={row.get('idx')} exhausted retries; "
                "using last cleaned fixed_sample"
            )

        return fixed_sample, approved, review_feedback, updated_fix

    def _run_model_output_clean_producer(
        self,
        row: Dict[str, Any],
        *,
        model_output: str,
        feedback: str,
        previous_model_output: Optional[str],
        attempt_no: int,
    ) -> Dict[str, Any]:
        user = f"""Clean model_output for this failing Defection sample (clean attempt {attempt_no}).

{code_cleaning_quality_criteria(field_name="model_output")}

{self._shared_row_context(row)}

Original model_output to clean:
{model_output}
"""
        if previous_model_output:
            user += f"""
Previous cleaned model_output attempt:
{previous_model_output}
"""
        if feedback.strip():
            user += f"""
Model output clean reviewer feedback to address:
{feedback.strip()}
"""
        user += """
Return ONLY JSON with keys: producer_analysis, model_output
"""
        return self._call_producer(
            agent_name="model_output_cleaner",
            agent=self.model_output_cleaner,
            json_hint=model_output_clean_producer_json_hint(),
            user=user,
            required_keys=("producer_analysis", "model_output"),
        )

    def _run_model_output_clean_review(
        self,
        *,
        row: Dict[str, Any],
        original_model_output: str,
        cleaned_model_output: str,
        attempt_no: int,
    ) -> Dict[str, Any]:
        user = f"""Review model_output cleaning attempt {attempt_no}.

{code_cleaning_quality_criteria(field_name="model_output")}

{self._shared_row_context(row)}

Original model_output:
{original_model_output}

Cleaned model_output:
{cleaned_model_output}

Approve only if the cleaned version removed comments, docstrings, and demos exclusively.
Return ONLY JSON: {{"approved": true/false, "feedback": "..."}}
When rejecting, list any executable code that was removed or altered.
"""
        return self._call_reviewer(
            agent_name="model_output_clean_reviewer",
            agent=self.model_output_clean_reviewer,
            user=user,
        )

    def _run_fixed_sample_clean_producer(
        self,
        row: Dict[str, Any],
        *,
        fixed_sample: str,
        feedback: str,
        previous_fixed_sample: Optional[str],
        attempt_no: int,
    ) -> Dict[str, Any]:
        user = f"""Clean fixed_sample for this failing Defection sample (clean attempt {attempt_no}).

{code_cleaning_quality_criteria(field_name="fixed_sample")}

{self._shared_row_context(row)}

Original fixed_sample to clean:
{fixed_sample}
"""
        if previous_fixed_sample:
            user += f"""
Previous cleaned fixed_sample attempt:
{previous_fixed_sample}
"""
        if feedback.strip():
            user += f"""
Fixed sample clean reviewer feedback to address:
{feedback.strip()}
"""
        user += """
Return ONLY JSON with keys: producer_analysis, fixed_sample
"""
        return self._call_producer(
            agent_name="fixed_sample_cleaner",
            agent=self.fixed_sample_cleaner,
            json_hint=fixed_sample_clean_producer_json_hint(),
            user=user,
            required_keys=("producer_analysis", "fixed_sample"),
        )

    def _run_fixed_sample_clean_review(
        self,
        *,
        row: Dict[str, Any],
        original_fixed_sample: str,
        cleaned_fixed_sample: str,
        fixed_sample_execution: str,
        execution_status: str,
        attempt_no: int,
    ) -> Dict[str, Any]:
        user = f"""Review fixed_sample cleaning attempt {attempt_no}.

{code_cleaning_quality_criteria(field_name="fixed_sample")}

{self._shared_row_context(row)}

Original fixed_sample:
{original_fixed_sample}

Cleaned fixed_sample:
{cleaned_fixed_sample}

Cleaned fixed_sample execution status: {execution_status}
Cleaned fixed_sample execution feedback:
{fixed_sample_execution}

Approve only if the cleaned version removed comments, docstrings, and demos exclusively.
Return ONLY JSON: {{"approved": true/false, "feedback": "..."}}
When rejecting, list any executable code that was removed or altered.
"""
        review = self._call_reviewer(
            agent_name="fixed_sample_clean_reviewer",
            agent=self.fixed_sample_clean_reviewer,
            user=user,
        )
        if execution_status != "pass":
            review["approved"] = False
            review["feedback"] = (
                str(review.get("feedback") or "")
                + f" | hard gate: cleaned fixed_sample must pass tests (got {execution_status})"
            ).strip(" |")
        return review

    def _format_preliminary_span_context(
        self,
        spans: Sequence[PreliminarySpanInfo],
    ) -> str:
        if not spans:
            return "(no preliminary spans)"
        lines = []
        for span in spans:
            lines.append(
                f"- {span.tag_index} ({span.kind}) "
                f"model={span.model_text!r} fixed={span.fix_text!r}"
            )
        return "\n".join(lines)

    def _run_span_producer(
        self,
        row: Dict[str, Any],
        *,
        preliminary_sample: str,
        preliminary_span_infos: Sequence[PreliminarySpanInfo],
        locked_fixed_sample: str,
        locked_fixed_sample_execution: str,
        feedback: str,
        previous_spans_to_remove: Optional[List[int]],
        previous_span_analysis: Optional[str],
        attempt_no: int,
    ) -> Dict[str, Any]:
        user = f"""Filter preliminary defect spans for this failing sample (span attempt {attempt_no}).

{span_filtering_quality_criteria()}

{self._shared_row_context(row)}

Preliminary span alignment (index, kind, model text, fixed text):
{self._format_preliminary_span_context(preliminary_span_infos)}

Preliminary annotated sample (cached; do not modify tags):
{preliminary_sample}

Locked fixed_sample:
{locked_fixed_sample}

Locked fixed_sample execution:
{locked_fixed_sample_execution}
"""
        if previous_span_analysis:
            user += f"""
Previous span_analysis:
{previous_span_analysis}
"""
        if previous_spans_to_remove is not None:
            user += f"""
Previous spans_to_remove:
{previous_spans_to_remove}
"""
        if feedback.strip():
            user += f"""
Span reviewer feedback to address:
{feedback.strip()}
"""
        user += """
Return ONLY JSON with keys: span_analysis, spans_to_remove
List ONLY syntactic-difference preliminary indices in spans_to_remove.
Do NOT output annotated_sample or suggest new spans.
"""
        return self._call_producer(
            agent_name="span_producer",
            agent=self.span_producer,
            json_hint=span_producer_json_hint(),
            user=user,
            required_keys=("span_analysis", "spans_to_remove"),
        )

    def _run_span_review(
        self,
        *,
        row: Dict[str, Any],
        preliminary_sample: str,
        preliminary_span_infos: Sequence[PreliminarySpanInfo],
        locked_fixed_sample: str,
        locked_fixed_sample_execution: str,
        span_analysis: str,
        spans_to_remove: List[int],
        attempt_no: int,
    ) -> Dict[str, Any]:
        user = f"""Review span filter attempt {attempt_no}.

{span_filtering_quality_criteria()}

{self._shared_row_context(row)}

Preliminary span alignment (index, kind, model text, fixed text):
{self._format_preliminary_span_context(preliminary_span_infos)}

Preliminary annotated sample:
{preliminary_sample}

Locked fixed_sample:
{locked_fixed_sample}

Locked fixed_sample execution:
{locked_fixed_sample_execution}

Span producer span_analysis:
{span_analysis}

Span producer spans_to_remove:
{spans_to_remove}

Evaluate ONLY whether spans_to_remove removes every syntactic-difference span and keeps every semantic defect span.
Do NOT evaluate tag structure or annotated_sample markup.

Return ONLY JSON: {{"approved": true/false, "feedback": "..."}}
"""
        return self._call_reviewer(
            agent_name="span_reviewer",
            agent=self.span_reviewer,
            user=user,
        )

    def _run_explanation_producer(
        self,
        row: Dict[str, Any],
        *,
        model_output: str,
        annotated_sample: str,
        locked_fixed_sample: str,
        locked_fixed_sample_execution: str,
        defect_fixes: dict[int, str],
        feedback: str,
        previous_explanations: Optional[dict[int, str]],
        attempt_no: int,
    ) -> Dict[str, Any]:
        defect_list = format_defect_list_section(
            model_output=model_output,
            annotated_sample=annotated_sample,
            defect_fixes=defect_fixes,
        )
        user = f"""Write defect explanations for this failing sample (explanation attempt {attempt_no}).

{defect_explanation_quality_criteria()}

{self._shared_row_context(row)}

Locked annotated_sample:
{annotated_sample}

Locked fixed_sample:
{locked_fixed_sample}

Locked fixed_sample execution:
{locked_fixed_sample_execution}

{defect_list}

Use the List of defects above. Write exactly one explanation for each listed defect index.
"""
        if previous_explanations:
            user += f"""
Previous defect_explanations:
{previous_explanations}
"""
        if feedback.strip():
            user += f"""
Explanation reviewer feedback to address:
{feedback.strip()}
"""
        user += """
Return ONLY JSON with keys: producer_analysis, defect_explanations
"""
        return self._call_producer(
            agent_name="explanation_producer",
            agent=self.explanation_producer,
            json_hint=explanation_producer_json_hint(),
            user=user,
            required_keys=("producer_analysis", "defect_explanations"),
        )

    def _run_explanation_review(
        self,
        *,
        row: Dict[str, Any],
        model_output: str,
        annotated_sample: str,
        defect_fixes: dict[int, str],
        defect_explanations: dict[int, str],
        attempt_no: int,
    ) -> Dict[str, Any]:
        defect_list = format_defect_list_section(
            model_output=model_output,
            annotated_sample=annotated_sample,
            defect_fixes=defect_fixes,
        )
        user = f"""Review defect explanations attempt {attempt_no}.

{defect_explanation_quality_criteria()}

Original model_output:
{row.get('model_output', '')}

Locked annotated_sample:
{annotated_sample}

{defect_list}

defect_explanations:
{defect_explanations}

Evaluate each explanation against the matching defect in the List of defects above.
Return ONLY JSON: {{"approved": true/false, "feedback": "..."}}
When rejecting, include per-defect edit suggestions.
"""
        return self._call_reviewer(
            agent_name="explanation_reviewer",
            agent=self.explanation_reviewer,
            user=user,
        )

    def _postprocess_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        return postprocess_row(row)

    def _fallback_row(self, row: Dict[str, Any], *, error: str) -> Dict[str, Any]:
        model_output = str(row.get("model_output") or "")
        fixed_sample = model_output
        fixed_sample_execution = str(row.get("model_output_execution") or "")

        if bool(row.get("hallucinated")):
            closest_gt = str(row.get("closest_gt") or "").strip()
            if closest_gt:
                fixed_sample = closest_gt
                fixed_sample_execution = str(row.get("closest_gt_execution") or "")

        fallback = dict(row)
        fallback.update(
            {
                "annotated_sample": model_output,
                "fixed_sample": fixed_sample,
                "fixed_sample_execution": fixed_sample_execution,
                "annotator_analysis": "",
                "defect_explanations": {},
                "defect_fixes": {},
                "fix_review_feedback": "",
                "model_output_clean_review_feedback": "",
                "fixed_sample_clean_review_feedback": "",
                "span_review_feedback": "",
                "annotation_review_feedback": error,
                "annotation_approved": False,
                "flawed": bool(row.get("hallucinated")),
                "flawed_reason": (
                    "annotation pipeline fallback after error"
                    if bool(row.get("hallucinated"))
                    else ""
                ),
            }
        )
        try:
            return self._postprocess_row(fallback)
        except Exception as post_exc:  # pylint: disable=broad-except
            LOGGER.exception("Postprocess fallback failed for idx=%s", row.get("idx"))
            try:
                tokenizer = get_tokenizer(str(row.get("model") or ""))
                tokenized_sample, uncertainty_labels = tokenize_model_labels(
                    model_output,
                    tokenizer,
                )
                question, reply, full_input, input_ids, prompt_tokens, prompt_len = (
                    build_full_sequence_fields(row, tokenizer)
                )
            except Exception:  # pylint: disable=broad-except
                tokenized_sample, uncertainty_labels = [], []
                prompt_tokens, prompt_len = [], 0
                question, reply, full_input, input_ids = "", str(
                    row.get("raw_model_output") or ""
                ), "", []
            if len(uncertainty_labels) < len(input_ids):
                prompt_len = len(input_ids) - len(uncertainty_labels)
                uncertainty_labels = [-100] * prompt_len + uncertainty_labels
            fallback.update(
                {
                    "tokenized_sample": tokenized_sample,
                    "uncertainty_labels": uncertainty_labels,
                    "prompt_tokens": prompt_tokens,
                    "prompt_len": int(prompt_len),
                    "question": question,
                    "reply": reply,
                    "full_input": full_input,
                    "input_ids": input_ids,
                }
            )
            fallback["annotation_review_feedback"] = (
                f"{error} | postprocess: {post_exc}"
            )
            return fallback


def _find_repo_root(config_path: Path) -> Path:
    candidate = config_path.parent
    while candidate != candidate.parent:
        if (candidate / "defection_agents").is_dir():
            return candidate
        candidate = candidate.parent
    raise FileNotFoundError(
        f"Could not locate defection-pipeline root from config path {config_path}"
    )


def run_from_config(
    config_path: str | Path,
    *,
    n_workers: Optional[int] = None,
    failed_only: bool = False,
    force_rewrite: bool = False,
) -> Path:
    config_path = Path(config_path).expanduser().resolve()
    config = load_config(config_path)
    if n_workers is not None:
        config.n_workers = int(n_workers)
    if failed_only:
        config.failed_only = True
    if force_rewrite:
        config.force_rewrite = True
    repo_root = _find_repo_root(config_path)
    pipeline = AnnotationPipeline(config, repo_root=repo_root)
    return pipeline.run()
