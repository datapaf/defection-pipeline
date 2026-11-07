from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from annotation_pipeline.config import AnnotationPipelineConfig, load_config
from annotation_pipeline.preliminary_spans import PreliminarySpanInfo
from annotation_pipeline.workflow import (
    AnnotationPipeline,
    PRODUCER_PARSE_MAX_RETRIES,
    _format_reviewer_feedback,
    _infer_execution_status,
    _model_output_execution_passes,
    _row_to_task,
)
from annotation_pipeline.tokenizer_registry import resolve_tokenizer_id


def _mock_llm_client(pipeline: AnnotationPipeline):
    mock = MagicMock()
    for runtime in pipeline._llm_runtimes.values():
        runtime.client = mock
    return mock


class WorkflowHelperTests(unittest.TestCase):
    def test_gpt_oss_tokenizer_mapping(self) -> None:
        self.assertEqual(resolve_tokenizer_id("gpt-oss-120b"), "openai/gpt-oss-120b")

    def test_infer_execution_status_pass(self) -> None:
        self.assertEqual(_infer_execution_status("All tests passed"), "pass")

    def test_infer_execution_status_fail(self) -> None:
        self.assertEqual(
            _infer_execution_status("AssertionError: expected 1"),
            "fail",
        )

    def test_model_output_execution_passes(self) -> None:
        row = {
            "hallucinated": False,
            "final_correctness_status": "pass",
            "model_output_execution": "ok",
        }
        self.assertTrue(_model_output_execution_passes(row))

    def test_model_output_execution_does_not_override_final_failure(self) -> None:
        row = {
            "hallucinated": True,
            "final_correctness_status": "fail",
            "differential_execution_status": "fail",
            "model_output_execution": "ok",
        }
        self.assertFalse(_model_output_execution_passes(row))

    def test_format_reviewer_feedback_numbered_list(self) -> None:
        feedback = _format_reviewer_feedback(
            fix_feedback="too large",
            model_output_clean_feedback="left docstring",
            fixed_sample_clean_feedback="removed import",
            span_feedback="overlap",
            explanation_feedback="vague",
        )
        self.assertIn("1. Fix reviewer: too large", feedback)
        self.assertIn("2. Model output clean reviewer: left docstring", feedback)
        self.assertIn("3. Fixed sample clean reviewer: removed import", feedback)
        self.assertIn("4. Span reviewer: overlap", feedback)
        self.assertIn("5. Explanation reviewer: vague", feedback)

    def test_racket_row_restores_external_runtime(self) -> None:
        task = _row_to_task(
            {
                "dataset": "humaneval",
                "task_id": "0",
                "target_language": "racket",
                "closest_gt": "#lang racket\n(provide f)\n(define (f) 1)\n",
                "translated": {
                    "prompt": "Return one.",
                    "tests": '#lang racket\n(require rackunit "solution.rkt")\n(check-equal? (f) 1)\n',
                },
                "meta": {"fn_name": "f"},
            }
        )

        self.assertEqual(task.language, "racket")
        self.assertEqual(task.tests.kind, "external_command")
        self.assertEqual(task.tests.command, 'racket "{test_path}"')
        self.assertEqual(task.tests.solution_filename, "solution.rkt")
        self.assertEqual(task.tests.test_filename, "tests.rkt")


def _mock_cleaning_passthrough(pipeline: AnnotationPipeline) -> None:
    pipeline._clean_model_output = MagicMock(
        side_effect=lambda row, code: (code, True, "approved")
    )
    pipeline._clean_fixed_sample = MagicMock(
        side_effect=lambda row, code, task, approved_fix: (
            code,
            True,
            "approved",
            approved_fix,
        )
    )


class AnnotationPipelineIntegrationTests(unittest.TestCase):
    def _pipeline(self) -> AnnotationPipeline:
        config = AnnotationPipelineConfig(
            input_dataset="artifacts/data/test_python",
            output_dataset="artifacts/data/test_python-annotated",
            fixed_sample_cache_path=None,
            execution={"backend": "local"},
        )
        repo_root = Path(__file__).resolve().parents[2]
        pipeline = AnnotationPipeline(config, repo_root=repo_root)
        _mock_llm_client(pipeline)
        pipeline.execution_runner = MagicMock()
        return pipeline

    def test_passing_row_skips_execution_when_cached_feedback_passes(self) -> None:
        pipeline = self._pipeline()
        row = {
            "idx": 1,
            "hallucinated": False,
            "model_output": "def f():\n    return 1\n",
            "model_output_execution": "pass",
            "model": "codellama-7b",
            "meta": {},
            "translated": {"prompt": "prompt", "tests": ""},
            "target_language": "python",
        }
        with patch.object(
            pipeline,
            "_postprocess_row",
            side_effect=lambda value: value,
        ):
            result = pipeline._annotate_row(row)
        pipeline.execution_runner.run.assert_not_called()
        self.assertEqual(result["fixed_sample_execution"], "pass")
        self.assertEqual(result["annotator_analysis"], "")

    def test_fix_producer_retries_on_unparsable_json(self) -> None:
        pipeline = self._pipeline()
        valid = json.dumps(
            {
                "producer_analysis": "fix analysis",
                "fixed_sample": "def f():\n    return 1\n",
            }
        )
        mock_client = _mock_llm_client(pipeline)
        mock_client.chat.side_effect = ["not json", "still not json", valid]
        row = {
            "idx": 44,
            "model_output": "def f():\n    return 0\n",
            "model_output_execution": "fail",
            "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            "target_language": "python",
        }
        parsed = pipeline._run_fix_producer(
            row,
            feedback="",
            previous_fixed_sample=None,
            attempt_no=1,
        )
        self.assertEqual(parsed["fixed_sample"], "def f():\n    return 1\n")
        self.assertEqual(mock_client.chat.call_count, PRODUCER_PARSE_MAX_RETRIES)

    def test_failing_row_uses_closest_gt_without_reexecution(self) -> None:
        pipeline = self._pipeline()
        pipeline.config.agent_retries.fix_max_retries = 1
        row = {
            "idx": 3,
            "hallucinated": True,
            "model_output": "def f():\n    return 0\n",
            "closest_gt": "def f():\n    return 1\n",
            "closest_gt_execution": "pass",
            "model_output_execution": "fail",
            "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            "target_language": "python",
            "meta": {},
            "dataset": "humaneval",
            "task_id": "0",
            "model": "codellama-7b",
        }
        task = MagicMock()

        pipeline._run_fix_producer = MagicMock(
            return_value={
                "producer_analysis": "attempt",
                "fixed_sample": "def f():\n    return 0\n",
            }
        )
        pipeline._run_fix_review = MagicMock(
            return_value={"approved": False, "feedback": "still failing"}
        )
        pipeline._run_span_producer = MagicMock(
            return_value={"span_analysis": "ok", "spans_to_remove": []}
        )
        pipeline._run_span_review = MagicMock(
            return_value={"approved": True, "feedback": "span ok"}
        )
        pipeline._run_explanation_producer = MagicMock(
            return_value={
                "producer_analysis": "ok",
                "defect_explanations": {"0": "Wrong return value."},
            }
        )
        pipeline._run_explanation_review = MagicMock(
            return_value={"approved": True, "feedback": "explain ok"}
        )

        with patch(
            "annotation_pipeline.workflow.analyze_preliminary_spans",
            return_value=(
                "def f():\n    return <0_RWRT>0</0_RWRT>\n",
                [],
            ),
        ), patch(
            "annotation_pipeline.workflow.get_tokenizer",
            return_value=MagicMock(),
        ):
            _mock_cleaning_passthrough(pipeline)
            result = pipeline._annotate_failing_row(row, task=task)

        pipeline.execution_runner.run.assert_called()
        self.assertEqual(result["fixed_sample"], row["closest_gt"])
        self.assertEqual(result["fixed_sample_execution"], row["closest_gt_execution"])

    def test_fix_review_rejects_identical_fix_for_final_failure(self) -> None:
        pipeline = self._pipeline()
        pipeline._call_reviewer = MagicMock(
            return_value={"approved": True, "feedback": "looks good"}
        )
        row = {
            "idx": 11,
            "hallucinated": True,
            "final_correctness_status": "fail",
            "differential_execution_status": "fail",
            "model_output": "def f():\n    return 0\n",
            "model_output_execution": "pass",
            "translated": {"prompt": "prompt", "tests": "assert f() == 0"},
            "target_language": "python",
        }

        review = pipeline._run_fix_review(
            row=row,
            fixed_sample=row["model_output"],
            fixed_sample_execution="pass",
            execution_status="pass",
            attempt_no=1,
        )

        self.assertFalse(review["approved"])
        self.assertIn("final_correctness_status", review["feedback"])

    def test_final_failure_requires_defect_span(self) -> None:
        pipeline = self._pipeline()
        row = {
            "idx": 12,
            "hallucinated": True,
            "final_correctness_status": "fail",
            "differential_execution_status": "fail",
            "model_output": "def f():\n    return 0\n",
            "model_output_execution": "pass",
            "closest_gt": "def f():\n    return 1\n",
            "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            "target_language": "python",
            "meta": {},
            "dataset": "humaneval",
            "task_id": "0",
            "model": "codellama-7b",
        }
        execution = MagicMock()
        execution.status = "pass"
        execution.feedback.return_value = "pass"
        pipeline.execution_runner.run.return_value = execution
        pipeline._run_fix_producer = MagicMock(
            return_value={
                "producer_analysis": "fix",
                "fixed_sample": "def f():\n    return 1\n",
            }
        )
        pipeline._run_fix_review = MagicMock(
            return_value={"approved": True, "feedback": "fix ok"}
        )
        _mock_cleaning_passthrough(pipeline)
        pipeline._run_span_producer = MagicMock(
            return_value={"span_analysis": "remove all", "spans_to_remove": [0]}
        )
        pipeline._run_span_review = MagicMock(
            return_value={"approved": True, "feedback": "span ok"}
        )

        with patch(
            "annotation_pipeline.workflow.analyze_preliminary_spans",
            return_value=(
                "def f():\n    return <0_RWRT>0</0_RWRT>\n",
                [PreliminarySpanInfo(0, "RWRT", 20, 21, "0", "1")],
            ),
        ), patch(
            "annotation_pipeline.workflow.get_tokenizer",
            return_value=MagicMock(),
        ):
            result = pipeline._annotate_failing_row(row, task=MagicMock())

        self.assertFalse(result["annotation_approved"])
        self.assertIn("must contain at least one defect span", result["annotation_review_feedback"])
        self.assertTrue(result["flawed"])
        self.assertEqual(
            result["flawed_reason"],
            "failed sample has no defect spans after span filtering",
        )

    def test_final_failure_rejects_cleaned_fixed_sample_identical_to_model_output(
        self,
    ) -> None:
        pipeline = self._pipeline()
        row = {
            "idx": 13,
            "hallucinated": True,
            "final_correctness_status": "fail",
            "differential_execution_status": "fail",
            "model_output": "def f():\n    return 0\n",
            "model_output_execution": "pass",
            "closest_gt": "def f():\n    return 1\n",
            "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            "target_language": "python",
            "meta": {},
            "dataset": "humaneval",
            "task_id": "0",
            "model": "codellama-7b",
        }
        execution = MagicMock()
        execution.status = "pass"
        execution.feedback.return_value = "pass"
        pipeline.execution_runner.run.return_value = execution
        pipeline._run_fix_producer = MagicMock(
            return_value={
                "producer_analysis": "fix",
                "fixed_sample": "def f():\n    return 1\n",
            }
        )
        pipeline._run_fix_review = MagicMock(
            return_value={"approved": True, "feedback": "fix ok"}
        )
        pipeline._clean_model_output = MagicMock(
            side_effect=lambda row, code: (code, True, "model clean ok")
        )
        pipeline._clean_fixed_sample = MagicMock(
            side_effect=lambda row, code, task, approved_fix: (
                row["model_output"],
                True,
                "fixed clean ok",
                {**approved_fix, "fixed_sample": row["model_output"]},
            )
        )
        pipeline._run_span_producer = MagicMock(
            return_value={"span_analysis": "keep span", "spans_to_remove": []}
        )
        pipeline._run_span_review = MagicMock(
            return_value={"approved": True, "feedback": "span ok"}
        )
        pipeline._run_explanation_producer = MagicMock(
            return_value={
                "producer_analysis": "ok",
                "defect_explanations": {"0": "Wrong return value."},
            }
        )
        pipeline._run_explanation_review = MagicMock(
            return_value={"approved": True, "feedback": "explain ok"}
        )

        with patch(
            "annotation_pipeline.workflow.analyze_preliminary_spans",
            return_value=(
                "def f():\n    return <0_RWRT>0</0_RWRT>\n",
                [PreliminarySpanInfo(0, "RWRT", 20, 21, "0", "1")],
            ),
        ), patch(
            "annotation_pipeline.workflow.get_tokenizer",
            return_value=MagicMock(),
        ):
            result = pipeline._annotate_failing_row(row, task=MagicMock())

        self.assertFalse(result["annotation_approved"])
        self.assertIn("cannot be identical to model_output", result["annotation_review_feedback"])

    def test_fixed_sample_cache_hit_skips_fix_loop(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "fixed_samples.json"
            config = AnnotationPipelineConfig(
                input_dataset="artifacts/data/test_python",
                output_dataset="artifacts/data/test_python-annotated",
                fixed_sample_cache_path=str(cache_path),
                execution={"backend": "local"},
            )
            pipeline = AnnotationPipeline(
                config, repo_root=Path(__file__).resolve().parents[2]
            )
            _mock_llm_client(pipeline)
            execution = MagicMock()
            execution.status = "pass"
            execution.feedback.return_value = "pass"
            pipeline.execution_runner = MagicMock()
            pipeline.execution_runner.run.return_value = execution

            row = {
                "idx": 7,
                "dataset": "humaneval",
                "task_id": "1",
                "model": "codellama-7b",
                "target_language": "python",
                "model_output": "def f():\n    return 0\n",
                "closest_gt": "def f():\n    return 1\n",
                "model_output_execution": "fail",
                "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            }
            task = MagicMock()
            pipeline.fixed_sample_cache.put(
                pipeline._fixed_sample_cache_key(row),
                {
                    "model_output": "def f():\n    return 0\n",
                    "fixed_sample": "def f():\n    return 1\n",
                    "fixed_sample_execution": "pass",
                    "execution_status": "pass",
                    "fix_review_feedback": "cached fix",
                    "model_output_clean_review_feedback": "cached model clean",
                    "fixed_sample_clean_review_feedback": "cached fixed clean",
                },
            )

            pipeline._run_fix_producer = MagicMock()
            pipeline._clean_model_output = MagicMock()
            pipeline._clean_fixed_sample = MagicMock()
            pipeline._run_span_producer = MagicMock(
                return_value={"span_analysis": "ok", "spans_to_remove": []}
            )
            pipeline._run_span_review = MagicMock(
                return_value={"approved": True, "feedback": "span ok"}
            )
            pipeline._run_explanation_producer = MagicMock(
                return_value={
                    "producer_analysis": "ok",
                    "defect_explanations": {"0": "Wrong return value."},
                }
            )
            pipeline._run_explanation_review = MagicMock(
                return_value={"approved": True, "feedback": "explain ok"}
            )

            with patch(
                "annotation_pipeline.workflow.analyze_preliminary_spans",
                return_value=(
                    "def f():\n    return <0_RWRT>0</0_RWRT>",
                    [],
                ),
            ), patch(
                "annotation_pipeline.workflow.get_tokenizer",
                return_value=MagicMock(),
            ):
                result = pipeline._annotate_failing_row(row, task=task)

            pipeline._run_fix_producer.assert_not_called()
            pipeline._clean_model_output.assert_not_called()
            pipeline._clean_fixed_sample.assert_not_called()
            self.assertIn("1. Fix reviewer: cached fix", result["annotation_review_feedback"])
            self.assertIn(
                "2. Model output clean reviewer: cached model clean",
                result["annotation_review_feedback"],
            )

    def test_cache_stores_cleaned_samples_after_cleaning(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "fixed_samples.json"
            config = AnnotationPipelineConfig(
                input_dataset="artifacts/data/test_python",
                output_dataset="artifacts/data/test_python-annotated",
                fixed_sample_cache_path=str(cache_path),
                execution={"backend": "local"},
            )
            pipeline = AnnotationPipeline(
                config, repo_root=Path(__file__).resolve().parents[2]
            )
            _mock_llm_client(pipeline)
            execution = MagicMock()
            execution.status = "pass"
            execution.feedback.return_value = "pass"
            pipeline.execution_runner = MagicMock()
            pipeline.execution_runner.run.return_value = execution

            row = {
                "idx": 21,
                "dataset": "humaneval",
                "task_id": "2",
                "model": "codellama-7b",
                "target_language": "python",
                "model_output": '"""doc"""\ndef f():\n    return 0\n',
                "model_output_execution": "fail",
                "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            }
            task = MagicMock()
            pipeline._run_fix_producer = MagicMock(
                return_value={
                    "producer_analysis": "fix",
                    "fixed_sample": "def f():\n    return 1\n",
                }
            )
            pipeline._run_fix_review = MagicMock(
                return_value={"approved": True, "feedback": "fix ok"}
            )
            pipeline._clean_model_output = MagicMock(
                side_effect=lambda row, code: (
                    "def f():\n    return 0\n",
                    True,
                    "model clean ok",
                )
            )
            pipeline._clean_fixed_sample = MagicMock(
                side_effect=lambda row, code, task, approved_fix: (
                    code,
                    True,
                    "fixed clean ok",
                    approved_fix,
                )
            )
            pipeline._run_span_producer = MagicMock(
                return_value={"span_analysis": "ok", "spans_to_remove": []}
            )
            pipeline._run_span_review = MagicMock(
                return_value={"approved": True, "feedback": "span ok"}
            )
            pipeline._run_explanation_producer = MagicMock(
                return_value={
                    "producer_analysis": "ok",
                    "defect_explanations": {"0": "Wrong return value."},
                }
            )
            pipeline._run_explanation_review = MagicMock(
                return_value={"approved": True, "feedback": "explain ok"}
            )

            with patch(
                "annotation_pipeline.workflow.analyze_preliminary_spans",
                return_value=("def f():\n    return <0_RWRT>0</0_RWRT>\n", []),
            ), patch(
                "annotation_pipeline.workflow.get_tokenizer",
                return_value=MagicMock(),
            ):
                pipeline._annotate_failing_row(row, task=task)

            cached = pipeline.fixed_sample_cache.get(pipeline._fixed_sample_cache_key(row))
            assert cached is not None
            self.assertEqual(cached["model_output"], "def f():\n    return 0")
            self.assertEqual(cached["fixed_sample"], "def f():\n    return 1")
            self.assertEqual(
                cached["model_output_clean_review_feedback"],
                "model clean ok",
            )
            self.assertEqual(
                cached["fixed_sample_clean_review_feedback"],
                "fixed clean ok",
            )

    def test_disabled_span_filtering_skips_llm_loop(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="artifacts/data/test_python",
            output_dataset="artifacts/data/test_python-annotated",
            fixed_sample_cache_path=None,
            execution={"backend": "local"},
            disable_span_filtering=True,
        )
        pipeline = AnnotationPipeline(
            config, repo_root=Path(__file__).resolve().parents[2]
        )
        _mock_llm_client(pipeline)
        execution = MagicMock()
        execution.status = "pass"
        execution.feedback.return_value = "pass"
        pipeline.execution_runner = MagicMock()
        pipeline.execution_runner.run.return_value = execution

        row = {
            "idx": 11,
            "hallucinated": True,
            "model_output": "def f():\n    return 0\n",
            "model_output_execution": "fail",
            "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            "target_language": "python",
            "meta": {},
            "dataset": "humaneval",
            "task_id": "0",
            "model": "codellama-7b",
        }
        task = MagicMock()

        pipeline._run_fix_producer = MagicMock(
            return_value={
                "producer_analysis": "fix",
                "fixed_sample": "def f():\n    return 1\n",
            }
        )
        pipeline._run_fix_review = MagicMock(
            return_value={"approved": True, "feedback": "fix ok"}
        )
        pipeline._run_span_producer = MagicMock()
        pipeline._run_span_review = MagicMock()
        pipeline._run_explanation_producer = MagicMock(
            return_value={
                "producer_analysis": "ok",
                "defect_explanations": {"0": "Wrong return value."},
            }
        )
        pipeline._run_explanation_review = MagicMock(
            return_value={"approved": True, "feedback": "explain ok"}
        )

        preliminary = "def f():\n    return <0_RWRT>0</0_RWRT>\n"
        with patch(
            "annotation_pipeline.workflow.analyze_preliminary_spans",
            return_value=(preliminary, []),
        ), patch(
            "annotation_pipeline.workflow.get_tokenizer",
            return_value=MagicMock(),
        ):
            _mock_cleaning_passthrough(pipeline)
            result = pipeline._annotate_failing_row(row, task=task)

        pipeline._run_span_producer.assert_not_called()
        pipeline._run_span_review.assert_not_called()
        self.assertIn("<0_RWRT>0</0_RWRT>", result["annotated_sample"])
        self.assertIn(
            "LLM span filtering disabled",
            result["span_review_feedback"],
        )
        self.assertTrue(result["annotation_approved"])

    def test_disabled_explanations_skips_llm_loop(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="artifacts/data/test_python",
            output_dataset="artifacts/data/test_python-annotated",
            fixed_sample_cache_path=None,
            execution={"backend": "local"},
            disable_explanations=True,
        )
        pipeline = AnnotationPipeline(
            config, repo_root=Path(__file__).resolve().parents[2]
        )
        _mock_llm_client(pipeline)
        execution = MagicMock()
        execution.status = "pass"
        execution.feedback.return_value = "pass"
        pipeline.execution_runner = MagicMock()
        pipeline.execution_runner.run.return_value = execution

        row = {
            "idx": 12,
            "hallucinated": True,
            "model_output": "def f():\n    return 0\n",
            "model_output_execution": "fail",
            "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            "target_language": "python",
            "meta": {},
            "dataset": "humaneval",
            "task_id": "0",
            "model": "codellama-7b",
        }
        task = MagicMock()

        pipeline._run_fix_producer = MagicMock(
            return_value={
                "producer_analysis": "fix",
                "fixed_sample": "def f():\n    return 1\n",
            }
        )
        pipeline._run_fix_review = MagicMock(
            return_value={"approved": True, "feedback": "fix ok"}
        )
        pipeline._run_span_producer = MagicMock(
            return_value={"span_analysis": "ok", "spans_to_remove": []}
        )
        pipeline._run_span_review = MagicMock(
            return_value={"approved": True, "feedback": "span ok"}
        )
        pipeline._run_explanation_producer = MagicMock()
        pipeline._run_explanation_review = MagicMock()

        preliminary = "def f():\n    return <0_RWRT>0</0_RWRT>\n"
        with patch(
            "annotation_pipeline.workflow.analyze_preliminary_spans",
            return_value=(preliminary, []),
        ), patch(
            "annotation_pipeline.workflow.get_tokenizer",
            return_value=MagicMock(),
        ):
            _mock_cleaning_passthrough(pipeline)
            result = pipeline._annotate_failing_row(row, task=task)

        pipeline._run_explanation_producer.assert_not_called()
        pipeline._run_explanation_review.assert_not_called()
        self.assertEqual(result["defect_explanations"], {})
        self.assertIn(
            "LLM explanation generation disabled",
            result["annotation_review_feedback"],
        )
        self.assertTrue(result["annotation_approved"])

    def test_disabled_explanation_reviewer_skips_reviewer_only(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="artifacts/data/test_python",
            output_dataset="artifacts/data/test_python-annotated",
            fixed_sample_cache_path=None,
            execution={"backend": "local"},
            disable_explanation_reviewer=True,
        )
        pipeline = AnnotationPipeline(
            config, repo_root=Path(__file__).resolve().parents[2]
        )
        _mock_llm_client(pipeline)
        execution = MagicMock()
        execution.status = "pass"
        execution.feedback.return_value = "pass"
        pipeline.execution_runner = MagicMock()
        pipeline.execution_runner.run.return_value = execution

        row = {
            "idx": 12,
            "hallucinated": True,
            "model_output": "def f():\n    return 0\n",
            "model_output_execution": "fail",
            "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            "target_language": "python",
            "meta": {},
            "dataset": "humaneval",
            "task_id": "0",
            "model": "codellama-7b",
        }
        task = MagicMock()

        pipeline._run_fix_producer = MagicMock(
            return_value={
                "producer_analysis": "fix",
                "fixed_sample": "def f():\n    return 1\n",
            }
        )
        pipeline._run_fix_review = MagicMock(
            return_value={"approved": True, "feedback": "fix ok"}
        )
        pipeline._run_span_producer = MagicMock(
            return_value={"span_analysis": "ok", "spans_to_remove": []}
        )
        pipeline._run_span_review = MagicMock(
            return_value={"approved": True, "feedback": "span ok"}
        )
        pipeline._run_explanation_producer = MagicMock(
            return_value={
                "producer_analysis": "ok",
                "defect_explanations": {"0": "Wrong return value."},
            }
        )
        pipeline._run_explanation_review = MagicMock()

        preliminary = "def f():\n    return <0_RWRT>0</0_RWRT>\n"
        span_infos = [
            PreliminarySpanInfo(
                tag_index=0,
                kind="RWRT",
                start=20,
                end=21,
                model_text="0",
                fix_text="1",
            )
        ]
        with patch(
            "annotation_pipeline.workflow.analyze_preliminary_spans",
            return_value=(preliminary, span_infos),
        ), patch(
            "annotation_pipeline.workflow.get_tokenizer",
            return_value=MagicMock(),
        ):
            _mock_cleaning_passthrough(pipeline)
            result = pipeline._annotate_failing_row(row, task=task)

        pipeline._run_explanation_producer.assert_called_once()
        pipeline._run_explanation_review.assert_not_called()
        self.assertEqual(
            result["defect_explanations"],
            {
                0: (
                    "Wrong return value.\n\n"
                    "REPLACE this code with the following code:\n"
                    "```\n"
                    "1\n"
                    "```"
                )
            },
        )
        self.assertIn(
            "Explanation reviewer disabled",
            result["annotation_review_feedback"],
        )
        self.assertTrue(result["annotation_approved"])


class CodeCleaningStageTests(unittest.TestCase):
    def _pipeline(self) -> AnnotationPipeline:
        config = AnnotationPipelineConfig(
            input_dataset="artifacts/data/test_python",
            output_dataset="artifacts/data/test_python-annotated",
            fixed_sample_cache_path=None,
            execution={"backend": "local"},
        )
        repo_root = Path(__file__).resolve().parents[2]
        pipeline = AnnotationPipeline(config, repo_root=repo_root)
        _mock_llm_client(pipeline)
        execution = MagicMock()
        execution.status = "pass"
        execution.feedback.return_value = "pass"
        pipeline.execution_runner = MagicMock()
        pipeline.execution_runner.run.return_value = execution
        return pipeline

    def _base_row(self) -> dict:
        return {
            "idx": 20,
            "hallucinated": True,
            "model_output": (
                '"""doc"""\n'
                "def f():\n"
                "    return 0\n"
            ),
            "model_output_execution": "fail",
            "translated": {"prompt": "prompt", "tests": "assert f() == 1"},
            "target_language": "python",
            "meta": {},
            "dataset": "humaneval",
            "task_id": "0",
            "model": "codellama-7b",
        }

    def test_cleaning_runs_before_preliminary_spans(self) -> None:
        pipeline = self._pipeline()
        row = self._base_row()
        task = MagicMock()
        cleaned_model_output = "def f():\n    return 0\n"
        cleaned_fixed_sample = "def f():\n    return 1\n"

        pipeline._run_fix_producer = MagicMock(
            return_value={
                "producer_analysis": "fix",
                "fixed_sample": cleaned_fixed_sample,
            }
        )
        pipeline._run_fix_review = MagicMock(
            return_value={"approved": True, "feedback": "fix ok"}
        )
        pipeline._run_model_output_clean_producer = MagicMock(
            return_value={
                "producer_analysis": "clean",
                "model_output": cleaned_model_output,
            }
        )
        pipeline._run_model_output_clean_review = MagicMock(
            return_value={"approved": True, "feedback": "model clean ok"}
        )
        pipeline._run_fixed_sample_clean_producer = MagicMock(
            return_value={
                "producer_analysis": "clean",
                "fixed_sample": cleaned_fixed_sample,
            }
        )
        pipeline._run_fixed_sample_clean_review = MagicMock(
            return_value={"approved": True, "feedback": "fixed clean ok"}
        )
        pipeline._run_span_producer = MagicMock(
            return_value={"span_analysis": "ok", "spans_to_remove": []}
        )
        pipeline._run_span_review = MagicMock(
            return_value={"approved": True, "feedback": "span ok"}
        )
        pipeline._run_explanation_producer = MagicMock(
            return_value={
                "producer_analysis": "ok",
                "defect_explanations": {"0": "Wrong return value."},
            }
        )
        pipeline._run_explanation_review = MagicMock(
            return_value={"approved": True, "feedback": "explain ok"}
        )

        preliminary = "def f():\n    return <0_RWRT>0</0_RWRT>\n"
        with patch(
            "annotation_pipeline.workflow.analyze_preliminary_spans",
            return_value=(preliminary, []),
        ) as analyze_mock, patch(
            "annotation_pipeline.workflow.get_tokenizer",
            return_value=MagicMock(),
        ):
            result = pipeline._annotate_failing_row(row, task=task)

        analyze_mock.assert_called_once()
        self.assertEqual(
            analyze_mock.call_args.kwargs["model_output"],
            cleaned_model_output,
        )
        self.assertEqual(
            analyze_mock.call_args.kwargs["fixed_sample"],
            cleaned_fixed_sample,
        )
        self.assertEqual(result["model_output"], cleaned_model_output)
        self.assertEqual(result["fixed_sample"], cleaned_fixed_sample)
        self.assertIn(
            "2. Model output clean reviewer: model clean ok",
            result["annotation_review_feedback"],
        )

    def test_model_output_clean_retries_until_approved(self) -> None:
        pipeline = self._pipeline()
        pipeline.config.agent_retries.model_output_clean_max_retries = 2
        row = self._base_row()
        cleaned = "def f():\n    return 0\n"

        pipeline._run_model_output_clean_producer = MagicMock(
            return_value={
                "producer_analysis": "clean",
                "model_output": cleaned,
            }
        )
        pipeline._run_model_output_clean_review = MagicMock(
            side_effect=[
                {"approved": False, "feedback": "removed executable code"},
                {"approved": True, "feedback": "approved"},
            ]
        )

        result_code, approved, feedback = pipeline._clean_model_output(
            row,
            str(row["model_output"]),
        )

        self.assertEqual(pipeline._run_model_output_clean_producer.call_count, 2)
        self.assertEqual(result_code, cleaned)
        self.assertTrue(approved)
        self.assertEqual(feedback, "approved")

    def test_fixed_sample_clean_hard_gate_requires_passing_execution(self) -> None:
        pipeline = self._pipeline()
        row = self._base_row()
        pipeline._call_reviewer = MagicMock(
            return_value={"approved": True, "feedback": "looks fine"}
        )

        review = pipeline._run_fixed_sample_clean_review(
            row=row,
            original_fixed_sample="def f():\n    return 1\n",
            cleaned_fixed_sample="def f():\n    return 1\n",
            fixed_sample_execution="AssertionError",
            execution_status="fail",
            attempt_no=1,
        )

        self.assertFalse(review["approved"])
        self.assertIn("hard gate", review["feedback"])


class ConfigTests(unittest.TestCase):
    def test_load_config_uses_shared_llm(self) -> None:
        config_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "annotation"
            / "test_python.yaml"
        )
        config = load_config(config_path)
        self.assertEqual(config.llms["producer"].llm_model, "gpt-oss-120b")
        self.assertEqual(config.llms["producer"].max_tokens, 10_000)
        self.assertEqual(config.execution.workspace, "artifacts/workspace")

    def test_disable_span_filtering_defaults_false(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
        )
        self.assertFalse(config.disable_span_filtering)

    def test_disable_span_filtering_can_be_enabled(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
            disable_span_filtering=True,
        )
        self.assertTrue(config.disable_span_filtering)

    def test_disable_explanations_defaults_false(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
        )
        self.assertFalse(config.disable_explanations)

    def test_disable_explanations_can_be_enabled(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
            disable_explanations=True,
        )
        self.assertTrue(config.disable_explanations)

    def test_disable_explanation_reviewer_defaults_false(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
        )
        self.assertFalse(config.disable_explanation_reviewer)

    def test_disable_explanation_reviewer_can_be_enabled(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
            disable_explanation_reviewer=True,
        )
        self.assertTrue(config.disable_explanation_reviewer)

    def test_disable_normalization_defaults_false(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
        )
        self.assertFalse(config.disable_normalization)

    def test_disable_normalization_can_be_enabled(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
            disable_normalization=True,
        )
        self.assertTrue(config.disable_normalization)

    def test_checkpoint_step_defaults_to_one(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
        )
        self.assertEqual(config.checkpoint_step, 1)

    def test_checkpoint_step_can_be_configured(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
            checkpoint_step=100,
        )
        self.assertEqual(config.checkpoint_step, 100)


if __name__ == "__main__":
    unittest.main()
