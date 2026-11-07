import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from defection_agents.differential import (
    DifferentialRunner,
    InputCase,
    build_verified_cases,
    has_blocking_reference_mismatch,
    cases_from_input_vectors,
    evaluate_candidate_results,
    extract_python_assert_cases,
    generate_deterministic_cases,
    parse_go_signature,
    inspect_go_signature,
    _rename_conflicting_go_main,
)
from defection_agents import differential
from defection_agents.utils import merge_with_start_code


class DifferentialTests(unittest.TestCase):
    def test_equivalent_handles_arbitrarily_large_integers(self):
        huge = 10 ** 10000
        self.assertTrue(differential._equivalent(huge, huge))
        self.assertFalse(differential._equivalent(huge, huge + 1))

    def test_safe_json_handles_mixed_mapping_keys(self):
        encoded = differential._safe_json({1: "integer", "1": "string"})
        self.assertEqual(json.loads(encoded), {"1": "string"})

    def test_case_identity_handles_mixed_mapping_keys(self):
        encoded = differential._json_key([{1: "integer", "text": "string"}])
        self.assertEqual(json.loads(encoded), [{"1": "integer", "text": "string"}])

    def test_protocol_input_serializes_complex_args(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            seen_payload = {}

            class FakeProcessRunner:
                def run(self, command, cwd=None, env=None, timeout=None):
                    workdir = Path(cwd)
                    seen_payload["cases"] = json.loads(
                        (workdir / "cases.json").read_text(encoding="utf-8")
                    )
                    (workdir / "results.json").write_text(
                        json.dumps(
                            [
                                {
                                    "status": "pass",
                                    "value": None,
                                    "error": "",
                                    "args_after": [],
                                }
                            ]
                        ),
                        encoding="utf-8",
                    )
                    return SimpleNamespace(timed_out=False, returncode=0, stdout="", stderr="")

            execution_runner = SimpleNamespace(
                workspace=Path(tmpdir),
                timeout=5,
                runner=FakeProcessRunner(),
            )
            runner = DifferentialRunner(execution_runner)
            results = runner.evaluate_protocol(
                solution="",
                adapter="#lang racket",
                solution_filename="solution.rkt",
                adapter_filename="adapter.rkt",
                case_command="unused",
                cases=[InputCase("complex", "original", [1 + 2j])],
            )

            self.assertEqual(results[0]["status"], "pass")
            self.assertEqual(
                seen_payload["cases"],
                [[{"__defection_complex__": [1.0, 2.0]}]],
            )

    def test_extracts_literal_humaneval_and_mbpp_calls(self):
        cases = extract_python_assert_cases(
            "def check(candidate):\n    assert candidate([1.0, 1.5], 0.5) == False",
            dataset="humaneval", task_id="0", entry_point="has_close_elements",
        )
        self.assertEqual(cases[0].args, [[1.0, 1.5], 0.5])

    def test_extracts_entry_call_wrapped_by_isclose_with_complex_args(self):
        cases = extract_python_assert_cases(
            "import math\nassert math.isclose(angle_complex(0, 1j), 1.5708, rel_tol=0.001)",
            dataset="mbpp",
            task_id="124",
            entry_point="angle_complex",
        )
        self.assertEqual(cases[0].args, [0, 1j])
        encoded = differential._json_key(cases[0].args)
        self.assertEqual(json.loads(encoded), [0, {"__defection_complex__": [0.0, 1.0]}])

    def test_extracts_entry_call_on_right_side_of_compare(self):
        cases = extract_python_assert_cases(
            "assert 3 == f(1, 2)",
            dataset="x",
            task_id="right",
            entry_point="f",
        )
        self.assertEqual(cases[0].args, [1, 2])

    def test_does_not_extract_entry_call_nested_in_unknown_wrapper(self):
        cases = extract_python_assert_cases(
            "assert helper(f(1, 2)) == 3",
            dataset="x",
            task_id="nested",
            entry_point="f",
        )
        self.assertEqual(cases, [])

    def test_generation_is_seeded_and_contains_equality_boundary(self):
        originals = extract_python_assert_cases(
            "assert f([1.0, 2.0], 0.5) == False",
            dataset="x", task_id="1", entry_point="f",
        )
        first = generate_deterministic_cases(originals, dataset="x", task_id="1", seed=7)
        second = generate_deterministic_cases(originals, dataset="x", task_id="1", seed=7)
        self.assertEqual([x.args for x in first], [x.args for x in second])
        self.assertIn([[0.0, 0.5], 0.5], [x.args for x in first])

    def test_evalplus_inputs_become_individual_cases(self):
        cases = cases_from_input_vectors(
            [[[1, 2], 3], [[4], 5]],
            dataset="x",
            task_id="1",
            origin="evalplus_plus",
        )
        self.assertEqual([case.args for case in cases], [[[1, 2], 3], [[4], 5]])
        self.assertTrue(all(case.origin == "evalplus_plus" for case in cases))

    def test_parses_common_go_signatures(self):
        self.assertEqual(
            parse_go_signature("func F(numbers []float64, threshold float64) bool {", "F"),
            (["[]float64", "float64"], "bool"),
        )

    def test_supports_multiple_go_return_values(self):
        audit = inspect_go_signature("func F(x int) (int, error) {", "F")
        self.assertTrue(audit["supported"])
        self.assertEqual(audit["return_types"], ["int", "error"])
        named = inspect_go_signature("func F(x int) (value int, ok bool) {", "F")
        self.assertEqual(named["return_types"], ["int", "bool"])
        self.assertEqual(
            parse_go_signature("func Sum(a, b int) int {", "Sum"),
            (["int", "int"], "int"),
        )

    def test_renames_only_conflicting_top_level_main(self):
        source = "package main\nfunc main() {}\nfunc F() int { return 1 }"
        renamed = _rename_conflicting_go_main(source, entry_point="F")
        self.assertIn("func __defectionOriginalMain()", renamed)
        self.assertIn("func F()", renamed)
        self.assertEqual(
            _rename_conflicting_go_main(source, entry_point="main"), source
        )

    def test_verification_and_candidate_status(self):
        from defection_agents.differential import InputCase
        case = InputCase("x", "boundary", [[0.0, 0.5], 0.5])
        records = build_verified_cases(
            [case], [{"status":"pass","value":False,"error":""}],
            [{"status":"pass","value":False,"error":""}],
        )
        status, results = evaluate_candidate_results(
            records, [{"status":"pass","value":True,"error":""}]
        )
        self.assertEqual(status, "fail")
        self.assertEqual(results[0]["status"], "fail")

    def test_candidate_timeout_remains_distinct(self):
        from defection_agents.differential import InputCase
        case = InputCase("x", "fuzz", [1])
        records = build_verified_cases(
            [case], [{"status":"pass","value":2,"error":""}],
            [{"status":"pass","value":2,"error":""}],
        )
        status, results = evaluate_candidate_results(
            records, [{"status":"timeout","value":None,"error":"timeout"}]
        )
        self.assertEqual(status, "timeout")
        self.assertEqual(results[0]["status"], "timeout")

    def test_candidate_input_mutation_is_a_failure(self):
        from defection_agents.differential import InputCase
        case = InputCase("x", "boundary", [[3, 1, 2]])
        records = build_verified_cases(
            [case],
            [{"status":"pass","value":False,"error":"","args_after":[[3,1,2]],"mutated":False}],
            [{"status":"pass","value":False,"error":"","args_after":[[3,1,2]]}],
        )
        status, results = evaluate_candidate_results(
            records,
            [{"status":"pass","value":False,"error":"","args_after":[[1,2,3]]}],
        )
        self.assertEqual(status, "fail")
        self.assertTrue(results[0]["result_match"])
        self.assertTrue(results[0]["input_mutation_mismatch"])

    def test_same_error_behavior_is_equivalent(self):
        case = InputCase("x", "evalplus_plus", [[], 2])
        records = build_verified_cases(
            [case],
            [{"status": "error", "value": None, "error": "IndexError", "args_after": [[], 2]}],
            [{"status": "error", "value": False, "error": "list-ref", "args_after": [[], 2]}],
            target_language="racket",
        )
        self.assertTrue(records[0]["behavior_match"])
        self.assertTrue(records[0]["error_behavior_match"])
        self.assertFalse(has_blocking_reference_mismatch(records))

    def test_generated_mismatch_is_a_nonblocking_warning(self):
        case = InputCase("x", "boundary", [-1])
        records = build_verified_cases(
            [case],
            [{"status": "error", "value": None, "error": "ValueError", "args_after": [-1]}],
            [{"status": "pass", "value": False, "error": "", "args_after": [-1]}],
            target_language="racket",
        )
        self.assertEqual(records[0]["verification_status"], "generated_case_warning")
        self.assertEqual(
            records[0]["warning_code"], "NONBLOCKING_GENERATED_CASE_MISMATCH"
        )
        self.assertFalse(records[0]["blocking"])
        self.assertFalse(has_blocking_reference_mismatch(records))

    def test_original_mismatch_is_blocking(self):
        case = InputCase("x", "original", [1])
        records = build_verified_cases(
            [case],
            [{"status": "pass", "value": 1, "error": "", "args_after": [1]}],
            [{"status": "pass", "value": 2, "error": "", "args_after": [1]}],
        )
        self.assertEqual(records[0]["verification_status"], "required_case_mismatch")
        self.assertTrue(records[0]["blocking"])
        self.assertTrue(has_blocking_reference_mismatch(records))

    def test_evalplus_mismatch_is_nonblocking_warning(self):
        case = InputCase("x", "evalplus_plus", [1])
        records = build_verified_cases(
            [case],
            [{"status": "pass", "value": 1, "error": "", "args_after": [1]}],
            [{"status": "pass", "value": 2, "error": "", "args_after": [1]}],
            target_language="racket",
        )
        self.assertEqual(records[0]["verification_status"], "reference_case_warning")
        self.assertEqual(
            records[0]["warning_code"], "NONBLOCKING_REFERENCE_CASE_MISMATCH"
        )
        self.assertFalse(records[0]["blocking"])
        self.assertFalse(has_blocking_reference_mismatch(records))

    def test_restores_humaneval_body_first_line_indentation(self):
        merged = merge_with_start_code(
            "value = x + 1\n    return value",
            start_code="def f(x):\n    \"\"\"doc\"\"\"\n",
            language="python",
        )
        compile(merged, "<merged>", "exec")
        self.assertIn("\n    value = x + 1", merged)


if __name__ == "__main__":
    unittest.main()
