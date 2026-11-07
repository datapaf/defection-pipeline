import tempfile
import unittest
from pathlib import Path

from defection_agents.run_report import write_run_report
from defection_agents.solution_identity import annotate_solution_duplicates


class SolutionIdentityTests(unittest.TestCase):
    def test_whitespace_normalization_does_not_tokenize_go(self):
        rows = [
            {"idx": 1, "dataset": "x", "task_id": "1", "model": "m", "target_language": "go", "model_output": "package main\nfunc F() int { return 1 }"},
            {"idx": 2, "dataset": "x", "task_id": "1", "model": "m", "target_language": "go", "model_output": "// comment\npackage other\nfunc F() int{return 1}"},
        ]
        annotate_solution_duplicates(rows)
        self.assertFalse(rows[1]["solution_identity"]["is_normalized_duplicate"])
        self.assertEqual(rows[1]["solution_identity"]["duplicate_of_idx"], -1)

    def test_report_counts_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "dataset"
            rows = [
                {"solution_identity": {"is_normalized_duplicate": False}, "dataset": "x", "final_correctness_status": "pass", "model_output_execution_status": "pass"},
                {"solution_identity": {"is_normalized_duplicate": True}, "dataset": "x", "final_correctness_status": "fail", "model_output_execution_status": "fail"},
            ]
            json_path, md_path = write_run_report(output, rows)
            self.assertIn('"normalized_duplicate_rows": 1', json_path.read_text())
            self.assertTrue(md_path.is_file())


if __name__ == "__main__":
    unittest.main()
