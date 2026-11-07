import unittest

from defection_agents.execution import ExecutionResult
from defection_agents.storage import DefectionRecord


def _record(*, save_audit_logs=False):
    execution = ExecutionResult(status="pass", stdout="", stderr="")
    return DefectionRecord(
        idx=0,
        run_id="run",
        model="model",
        dataset="dataset",
        task_id="task",
        meta={
            "translation": {
                "system": "system prompt",
                "prompt_instructions": "prompt payload",
                "solution_instructions": "solution payload",
                "test_instructions": "test payload",
            }
        },
        model_output="func f() {}",
        raw_model_output="raw",
        closest_gt="func f() {}",
        model_output_execution=execution,
        closest_gt_execution=execution,
        target_language="go",
        source_language="python",
        original={"prompt": "p", "solution": "s", "tests": "t"},
        translated={"prompt": "p", "solution": "s", "tests": "t"},
        test_translation_audit={
            "audit_version": 1,
            "approved_by_static_gates": True,
            "original_facts": [{"call": "f()"}],
            "semantic_review": {"approved": True, "case_mapping": [0]},
        },
        solution_identity={"normalized_sha256": "abc"},
        go_ast_analysis={"analyzer": "go/parser"},
        sampler_transformation_analysis={
            "approved": True,
            "mode": "agent_only_no_manual_transformation",
            "unified_diff": ["-raw", "+model"],
        },
        candidate_policy_analysis={
            "approved": True,
            "mode": "agent_only_no_manual_policy",
            "violations": [],
        },
        differential_execution_status="pass",
        differential_test_results=[],
        final_correctness_status="pass",
        translation_review_feedback="approved",
        sampling_review_feedback="approved",
        save_audit_logs=save_audit_logs,
    )


class StorageAuditLogTests(unittest.TestCase):
    def test_default_compacts_row_level_audit_payloads(self):
        row = _record().to_row()

        self.assertFalse(row["meta"]["translation"]["audit_saved"])
        self.assertNotIn("prompt_instructions", row["meta"]["translation"])
        self.assertFalse(row["test_translation_audit"]["audit_saved"])
        self.assertNotIn("original_facts", row["test_translation_audit"])
        self.assertNotIn("unified_diff", row["sampler_transformation_analysis"])
        self.assertTrue(row["sampler_transformation_analysis"]["approved"])
        self.assertTrue(row["candidate_policy_analysis"]["approved"])

    def test_save_audit_logs_preserves_full_payloads(self):
        row = _record(save_audit_logs=True).to_row()

        self.assertEqual(row["meta"]["translation"]["prompt_instructions"], "prompt payload")
        self.assertEqual(row["test_translation_audit"]["original_facts"], [{"call": "f()"}])
        self.assertEqual(row["sampler_transformation_analysis"]["unified_diff"], ["-raw", "+model"])
        self.assertEqual(row["candidate_policy_analysis"]["violations"], [])


if __name__ == "__main__":
    unittest.main()
