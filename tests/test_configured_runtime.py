from pathlib import Path
from tempfile import TemporaryDirectory
import json
import shlex
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from defection_agents.config import load_config
from defection_agents.data import TaskInstance, TestSpec
from defection_agents.execution import ExecutionRunner
from defection_agents.differential import DifferentialRunner, InputCase
from defection_agents.crew.workflow import (
    AgenticDefectionPipeline,
    SampledCandidate,
    TranslatedArtifacts,
    _adapter_probe_passes_gate,
    _differential_failure_summary,
    _reference_solution_error_guidance,
    _translation_repair_feedback,
)
from defection_agents.execution import ExecutionResult
from defection_agents.sandbox import CommandResult, CommandRunner


class InspectingRunner(CommandRunner):
    def __init__(self) -> None:
        self.solution = ""
        self.tests = ""

    def run(self, command, *, cwd, env=None, timeout=120.0):
        directory = Path(cwd)
        self.solution = (directory / "solution.any").read_text(encoding="utf-8")
        self.tests = (directory / "tests.any").read_text(encoding="utf-8")
        assert str(directory / "solution.any") in command[-1]
        assert str(directory / "tests.any") in command[-1]
        return CommandResult(returncode=0, stdout="ok", stderr="", command=list(command))


class ProtocolRunner(CommandRunner):
    def run(self, command, *, cwd, env=None, timeout=120.0):
        parts = shlex.split(command[-1])
        input_path = Path(parts[-2])
        output_path = Path(parts[-1])
        cases = json.loads(input_path.read_text(encoding="utf-8"))
        output_path.write_text(
            json.dumps(
                [
                    {
                        "status": "pass",
                        "value": args[0],
                        "error": "",
                        "args_after": args,
                    }
                    for args in cases
                ]
            ),
            encoding="utf-8",
        )
        return CommandResult(returncode=0, stdout="", stderr="", command=list(command))


class FailingProtocolRunner(CommandRunner):
    def run(self, command, *, cwd, env=None, timeout=120.0):
        return CommandResult(
            returncode=1,
            stdout="",
            stderr="candidate does not compile",
            command=list(command),
        )


class ConfiguredRuntimeTests(unittest.TestCase):
    def test_execution_failure_is_the_primary_translation_repair_target(self) -> None:
        feedback = json.loads(
            _translation_repair_feedback(
                {"reason_code": "TARGET_ADAPTER_PROBE_FAILED", "feedback": "mixed"},
                ExecutionResult(status="fail", stdout="", stderr="syntax error"),
                {"status": "not_run", "approved": False},
            )
        )
        self.assertEqual(
            feedback["repair_focus"],
            "reference_solution_or_translated_tests_execution",
        )
        self.assertIn("syntax error", feedback["execution"]["feedback"])

    def test_unexecuted_failed_adapter_probe_cannot_pass_gate(self) -> None:
        self.assertFalse(
            _adapter_probe_passes_gate(
                {"status": "not_run", "approved": False, "reason_code": "NO_CHANGE"}
            )
        )
        self.assertTrue(
            _adapter_probe_passes_gate(
                {"status": "no_cases", "approved": True}
            )
        )

    def test_reference_solution_error_guidance_points_to_unknown_symbols(self) -> None:
        guidance = _reference_solution_error_guidance(
            ExecutionResult(
                status="fail",
                stdout="",
                stderr="helper_name: unbound identifier",
            )
        )

        self.assertEqual(guidance["category"], "missing_or_unknown_symbol")
        self.assertIn("symbol_resolution", guidance["tags"])
        self.assertTrue(
            any("standard-library" in action for action in guidance["actions"])
        )

    def test_reference_solution_error_guidance_tracks_value_shapes(self) -> None:
        guidance = _reference_solution_error_guidance(
            ExecutionResult(
                status="fail",
                stdout="",
                stderr="expected integer list, actual vector with 15.0",
            )
        )

        self.assertEqual(guidance["category"], "type_or_call_shape_mismatch")
        self.assertIn("numeric_representation", guidance["tags"])
        self.assertIn("data_representation", guidance["tags"])

    def test_adapter_repair_preserves_prompt_solution_and_tests(self) -> None:
        pipeline = AgenticDefectionPipeline.__new__(AgenticDefectionPipeline)
        pipeline.config = SimpleNamespace(
            target_runtime=SimpleNamespace(),
            agent_retries=SimpleNamespace(adapter_max_retries=2),
            prompt_translation=SimpleNamespace(
                model="translator",
                temperature=0.0,
                max_tokens=1000,
                resolved_system=lambda: "system",
            ),
        )
        pipeline.openai_client = SimpleNamespace(
            chat=lambda **kwargs: "repaired adapter"
        )
        recorded = []
        pipeline._record_translation_attempt = lambda **event: recorded.append(event)
        pipeline._probe_translation_adapter = lambda task, artifacts: {
            "approved": artifacts.adapter == "repaired adapter",
            "reason_code": "ADAPTER_PROBE_PASSED",
        }
        task = TaskInstance(
            dataset="sample",
            task_id="1",
            prompt="source prompt",
            question="source prompt",
            answer="source solution",
            language="python",
            entry_point="solve",
            canonical_solutions=["source solution"],
            tests=TestSpec(kind="script", content="source tests"),
        )
        artifacts = TranslatedArtifacts(
            prompt="translated prompt",
            solution="translated solution",
            tests="translated tests",
            language="future-language",
            source_language="python",
            test_kind="external_command",
            entry_point="solve",
            adapter="broken adapter",
            submitted_prompts={"adapter_instructions": "Build an adapter."},
        )

        repaired, probe = pipeline._repair_translation_adapter(
            original_task=task,
            artifacts=artifacts,
            initial_probe={"approved": False, "failures": ["broken"]},
            translation_attempt=4,
        )

        self.assertTrue(probe["approved"])
        self.assertEqual(repaired.adapter, "repaired adapter")
        self.assertEqual(repaired.prompt, "translated prompt")
        self.assertEqual(repaired.solution, "translated solution")
        self.assertEqual(repaired.tests, "translated tests")
        self.assertEqual(recorded[0]["event_type"], "adapter_repair")
        self.assertEqual(recorded[0]["raw_model_output"], "repaired adapter")

    def test_external_runtime_receives_solution_and_translated_tests(self) -> None:
        with TemporaryDirectory() as directory:
            command_runner = InspectingRunner()
            execution = ExecutionRunner(
                timeout_seconds=5,
                workspace=Path(directory),
                command_runner=command_runner,
            )
            task = TaskInstance(
                dataset="sample",
                task_id="1",
                prompt="",
                question="",
                answer="",
                language="future-language",
                entry_point="solve",
                canonical_solutions=[],
                tests=TestSpec(
                    kind="external_command",
                    content="translated tests",
                    command='runner "{solution_path}" "{test_path}"',
                    solution_filename="solution.any",
                    test_filename="tests.any",
                ),
            )

            result = execution.run(task, "candidate solution")

            self.assertEqual(result.status, "pass")
            self.assertEqual(command_runner.solution, "candidate solution")
            self.assertEqual(command_runner.tests, "translated tests")

    def test_racket_configs_are_valid(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for name in ("test_racket.yaml", "dsc_racket.yaml"):
            config = load_config(root / "configs" / name)
            self.assertEqual(config.target_language, "racket")
            self.assertIsNotNone(config.target_runtime)
            self.assertTrue(config.target_runtime.command)
            self.assertIsNotNone(config.reviewer_openai)
            self.assertEqual(
                config.eval_models[0].host, "http://127.0.0.1:11434"
            )
            adapter_instructions = (
                config.prompt_translation.resolved_adapter_instructions()
            )
            self.assertIn("__defection_complex__", adapter_instructions)
            self.assertIn("make-rectangular", adapter_instructions)
            self.assertIn("real-part", adapter_instructions)
            self.assertIn("imag-part", adapter_instructions)

    def test_adapter_template_replaces_llm_adapter_generation(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as directory:
            raw = (root / "configs" / "test_racket.yaml").read_text(encoding="utf-8")
            config_path = Path(directory) / "racket.yaml"
            config_path.write_text(raw, encoding="utf-8")
            import yaml

            data = yaml.safe_load(raw)
            data["target_runtime"]["adapter_template_path"] = str(
                root / "configs" / "adapters" / "racket_adapter.rkt"
            )
            data["prompt_translation"].pop("adapter_instructions", None)
            config_path.write_text(yaml.safe_dump(data), encoding="utf-8")
            config = load_config(config_path)

        pipeline = AgenticDefectionPipeline.__new__(AgenticDefectionPipeline)
        pipeline.config = config
        pipeline.adapter_template = (
            root / "configs" / "adapters" / "racket_adapter.rkt"
        ).read_text(encoding="utf-8")
        calls = []

        def chat(**kwargs):
            calls.append(kwargs["messages"][-1]["content"])
            return "#lang racket\n(provide solve)\n(define (solve x) x)"

        pipeline.openai_client = SimpleNamespace(chat=chat)
        task = TaskInstance(
            dataset="sample",
            task_id="1",
            prompt="Return x.",
            question="Return x.",
            answer="def solve(x):\n    return x",
            language="python",
            entry_point="solve",
            canonical_solutions=["def solve(x):\n    return x"],
            tests=TestSpec(kind="script", content="assert solve(1) == 1"),
        )

        artifacts = pipeline._run_translator(
            task=task,
            source_language="python",
            target_language="racket",
            feedback="",
            attempt=1,
        )

        self.assertEqual(len(calls), 3)
        self.assertIsNone(artifacts.submitted_prompts["adapter_instructions"])
        self.assertIn('(string->symbol "solve")', artifacts.adapter)
        self.assertIn('"solution.rkt"', artifacts.adapter)
        self.assertNotIn("__DEFECTION_", artifacts.adapter)

    def test_adapter_probe_rejects_complex_protocol_runtime_mismatch(self) -> None:
        pipeline = AgenticDefectionPipeline.__new__(AgenticDefectionPipeline)
        pipeline.config = SimpleNamespace(
            target_runtime=SimpleNamespace(
                solution_filename="solution.rkt",
                adapter_filename="adapter.rkt",
                case_command="racket {adapter_path} {input_path} {output_path}",
                environment={},
            ),
            differential_testing=SimpleNamespace(enabled=True),
        )
        pipeline.differential_runner = SimpleNamespace(
            evaluate_python=lambda solution, entry_point, cases: [
                {
                    "status": "pass",
                    "value": 1j,
                    "error": "",
                    "args_after": [0, 1j],
                }
            ],
            evaluate_protocol=lambda **kwargs: [
                {
                    "status": "pass",
                    "value": {"__defection_complex__": [0, 1]},
                    "error": "",
                    "args_after": [0, {"__defection_complex__": [0, 1]}],
                }
            ],
        )
        task = TaskInstance(
            dataset="mbpp",
            task_id="124",
            prompt="",
            question="",
            answer="def angle_complex(a, b):\n    return b",
            language="python",
            entry_point="angle_complex",
            canonical_solutions=["def angle_complex(a, b):\n    return b"],
            tests=TestSpec(
                kind="script",
                content="assert angle_complex(0, 1j) == 1j",
            ),
        )
        translated = TranslatedArtifacts(
            prompt="",
            solution="#lang racket",
            tests="",
            language="racket",
            source_language="python",
            test_kind="external_command",
            entry_point="angle_complex",
            adapter="#lang racket\n;; __defection_complex__ mentioned in a comment only\n",
            solution_filename="solution.rkt",
            adapter_filename="adapter.rkt",
            case_command="racket {adapter_path} {input_path} {output_path}",
        )

        probe = pipeline._probe_translation_adapter(task, translated)

        self.assertFalse(probe["approved"])
        self.assertEqual(probe["reason_code"], "ADAPTER_PROBE_MISMATCH")
        self.assertIn("__defection_complex__", probe["failures"][0]["args_json"])

    def test_python_same_language_config_is_valid(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_config(root / "configs" / "dsc_python.yaml")

        self.assertEqual(config.target_language, "python")
        self.assertIsNone(config.target_runtime)

    def test_python_target_differential_compares_translated_python_solution(
        self,
    ) -> None:
        with TemporaryDirectory() as directory:
            execution = ExecutionRunner(
                timeout_seconds=5,
                workspace=Path(directory),
            )
            pipeline = AgenticDefectionPipeline.__new__(AgenticDefectionPipeline)
            pipeline.config = SimpleNamespace(
                differential_testing=SimpleNamespace(
                    enabled=True,
                    seed=0,
                    max_generated_cases=0,
                ),
                target_runtime=None,
            )
            pipeline.differential_runner = DifferentialRunner(
                execution,
                case_timeout_seconds=1,
            )
            pipeline._differential_suite_cache = {}
            recorded = []
            pipeline._record_test_case = lambda **event: recorded.append(event)

            original = TaskInstance(
                dataset="sample",
                task_id="1",
                prompt="Return x + 1.",
                question="Return x + 1.",
                answer="def add_one(x):\n    return x + 1",
                language="python",
                entry_point="add_one",
                canonical_solutions=["def add_one(x):\n    return x + 1"],
                tests=TestSpec(
                    kind="script",
                    content="assert add_one(1) == 2",
                ),
            )
            translated = TranslatedArtifacts(
                prompt="Return x + 1.",
                solution="def add_one(x):\n    return x + 1",
                tests="assert add_one(1) == 2",
                language="python",
                source_language="python",
                test_kind="script",
                entry_point="add_one",
                meta={},
            )

            verified = pipeline._build_differential_suite(original, translated)

            self.assertEqual(len(verified), 1)
            self.assertTrue(verified[0]["behavior_match"])
            self.assertEqual(verified[0]["target_language"], "python")
            self.assertEqual(recorded[0]["verification_status"], "differential_verified")

    def test_reference_repair_preserves_official_entry_point(self) -> None:
        pipeline = AgenticDefectionPipeline.__new__(AgenticDefectionPipeline)
        pipeline.config = SimpleNamespace(target_runtime=None)
        task = TaskInstance(
            dataset="sample",
            task_id="10",
            prompt="Make a palindrome.",
            question="Make a palindrome.",
            answer="def make_palindrome(s):\n    return s",
            language="python",
            entry_point="make_palindrome",
            canonical_solutions=["def make_palindrome(s):\n    return s"],
            tests=TestSpec(kind="script", content="assert make_palindrome('x') == 'x'"),
        )
        artifacts = TranslatedArtifacts(
            prompt="Make a palindrome.",
            solution=(
                "def is_palindrome(s):\n"
                "    return s == s[::-1]\n\n"
                "def make_palindrome(s):\n"
                "    return s\n"
            ),
            tests="assert make_palindrome('x') == 'x'",
            language="python",
            source_language="python",
            test_kind="script",
            entry_point="is_palindrome",
            meta={},
        )

        pipeline._refresh_translated_solution_metadata(task, artifacts)

        self.assertEqual(artifacts.entry_point, "make_palindrome")
        self.assertEqual(artifacts.meta["fn_name"], "make_palindrome")

    def test_differential_summary_prioritizes_required_case_mismatch(self) -> None:
        cases = [
            InputCase("original-1", "original", [1]),
            InputCase("generated-1", "fuzz", [2]),
        ]
        records = [
            {
                "case_id": "original-1",
                "origin": "original",
                "behavior_match": False,
                "blocking": True,
                "python_status": "pass",
                "target_reference_status": "pass",
                "verification_status": "required_case_mismatch",
            },
            {
                "case_id": "generated-1",
                "origin": "fuzz",
                "behavior_match": True,
                "blocking": False,
                "python_status": "pass",
                "target_reference_status": "pass",
                "verification_status": "differential_verified",
            },
        ]

        summary = _differential_failure_summary(
            cases=cases,
            records=records,
            python_results=[{"status": "pass"}, {"status": "pass"}],
            target_results=[{"status": "pass"}, {"status": "pass"}],
            target_language="python",
        )

        self.assertEqual(summary["primary_reason_code"], "REQUIRED_CASE_MISMATCH")
        self.assertEqual(summary["verified_count"], 1)

    def test_language_neutral_json_differential_protocol(self) -> None:
        with TemporaryDirectory() as directory:
            execution = ExecutionRunner(
                timeout_seconds=5,
                workspace=Path(directory),
                command_runner=ProtocolRunner(),
            )
            differential = DifferentialRunner(execution, case_timeout_seconds=1)
            cases = [InputCase("case-1", "test", [7])]

            results = differential.evaluate_protocol(
                solution="target solution",
                adapter="target adapter",
                solution_filename="solution.any",
                adapter_filename="adapter.any",
                case_command='runtime "{adapter_path}" "{input_path}" "{output_path}"',
                cases=cases,
            )

            self.assertEqual(results[0]["status"], "pass")
            self.assertEqual(results[0]["value"], 7)
            self.assertEqual(results[0]["args_after"], [7])

    def test_candidate_protocol_failures_are_not_labelled_adapter_failures(self) -> None:
        with TemporaryDirectory() as directory:
            execution = ExecutionRunner(
                timeout_seconds=5,
                workspace=Path(directory),
                command_runner=FailingProtocolRunner(),
            )
            differential = DifferentialRunner(execution, case_timeout_seconds=1)
            results = differential.evaluate_protocol(
                solution="broken candidate",
                adapter="working adapter",
                solution_filename="solution.any",
                adapter_filename="adapter.any",
                case_command='runtime "{adapter_path}" "{input_path}" "{output_path}"',
                cases=[InputCase("case-1", "test", [7])],
                error_code_scope="TARGET_CANDIDATE",
            )

            self.assertEqual(results[0]["error_code"], "TARGET_CANDIDATE_EXECUTION_ERROR")

    def test_sampling_reviewer_empty_feedback_allows_approval(self) -> None:
        pipeline = AgenticDefectionPipeline.__new__(AgenticDefectionPipeline)
        pipeline.reviewer_client = object()
        pipeline.sampling_reviewer = object()
        pipeline.config = SimpleNamespace(
            prompt_translation=SimpleNamespace(
                resolved_reviewer_model=lambda: "reviewer"
            )
        )
        candidate = SampledCandidate(
            model_output="solution",
            raw_model_output="raw",
            execution=ExecutionResult(status="fail", stdout="", stderr="failed"),
            final_correctness_status="fail",
        )
        task = TaskInstance(
            dataset="sample",
            task_id="1",
            prompt="prompt",
            question="prompt",
            answer="reference",
            language="future-language",
            entry_point="solve",
            canonical_solutions=["reference"],
            tests=TestSpec(kind="script", content="tests"),
            meta={"start_code": "signature"},
        )
        empty_approval = '{"approved":true,"feedback":"","invalid_sampler_action":false}'
        with patch(
            "defection_agents.crew.workflow._gpt_oss_agent_chat",
            return_value=empty_approval,
        ):
            review = pipeline._run_sampling_review(
                candidate=candidate,
                translated_task=task,
                sample_k=1,
                k_samples=1,
            )

        self.assertTrue(review["approved"])
        self.assertEqual(review["feedback"], "")
        self.assertFalse(review["invalid_sampler_action"])

    def test_sampling_reviewer_reject_without_feedback_fails_closed(self) -> None:
        pipeline = AgenticDefectionPipeline.__new__(AgenticDefectionPipeline)
        pipeline.reviewer_client = object()
        pipeline.sampling_reviewer = object()
        pipeline.config = SimpleNamespace(
            prompt_translation=SimpleNamespace(
                resolved_reviewer_model=lambda: "reviewer"
            )
        )
        candidate = SampledCandidate(
            model_output="solution",
            raw_model_output="raw",
            execution=ExecutionResult(status="fail", stdout="", stderr="failed"),
            final_correctness_status="fail",
        )
        task = TaskInstance(
            dataset="sample",
            task_id="1",
            prompt="prompt",
            question="prompt",
            answer="reference",
            language="future-language",
            entry_point="solve",
            canonical_solutions=["reference"],
            tests=TestSpec(kind="script", content="tests"),
            meta={"start_code": "signature"},
        )
        empty_reject = '{"approved":false,"feedback":"","invalid_sampler_action":false}'
        with patch(
            "defection_agents.crew.workflow._gpt_oss_agent_chat",
            return_value=empty_reject,
        ):
            review = pipeline._run_sampling_review(
                candidate=candidate,
                translated_task=task,
                sample_k=1,
                k_samples=1,
            )

        self.assertFalse(review["approved"])
        self.assertEqual(review["feedback"], "Rejected without feedback.")
