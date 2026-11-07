import unittest

from defection_agents.correctness import classify_correctness, summarize_differential_results


class CorrectnessClassificationTests(unittest.TestCase):
    def test_positive_requires_final_pass(self):
        result = classify_correctness({
            "model_output_execution_status": "pass",
            "differential_execution_status": "pass",
            "final_correctness_status": "pass",
            "differential_test_results": [],
        })
        self.assertEqual(result["label"], "positive")

    def test_source_backed_semantic_negative(self):
        result = classify_correctness({
            "model_output_execution_status": "pass",
            "differential_execution_status": "fail",
            "final_correctness_status": "fail",
            "differential_test_results": [{
                "status": "fail", "origin": "evalplus_plus", "error": "", "reason_code": ""
            }],
        })
        self.assertEqual(result["failure_kind"], "semantic_or_mutation_mismatch")
        self.assertEqual(result["evidence_scope"], "source_backed")

    def test_compile_negative(self):
        result = classify_correctness({
            "model_output_execution_status": "fail",
            "model_output_execution": "undefined: MissingFunction",
            "differential_execution_status": "fail",
            "final_correctness_status": "fail",
            "differential_test_results": [],
        })
        self.assertEqual(result["failure_kind"], "compile_or_signature_error")

    def test_compact_summary_preserves_failure_evidence(self):
        summary = summarize_differential_results([{
            "status": "fail",
            "origin": "evalplus_plus",
            "reason_code": "GO_CASE_PROCESS_ERROR",
            "error": "panic: index out of range",
        }])
        result = classify_correctness({
            "model_output_execution_status": "pass",
            "differential_execution_status": "fail",
            "final_correctness_status": "fail",
            "differential_summary": summary,
        })
        self.assertEqual(summary["total_cases"], 1)
        self.assertEqual(result["failure_kind"], "runtime_error")
        self.assertEqual(result["evidence_scope"], "source_backed")


if __name__ == "__main__":
    unittest.main()
