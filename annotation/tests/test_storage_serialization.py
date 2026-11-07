from __future__ import annotations

import unittest

from annotation_pipeline.defect_tags import serialize_defect_explanations
from defection_agents.storage import save_rows_to_disk, load_rows_from_disk
from pathlib import Path
import tempfile


class StorageSerializationTests(unittest.TestCase):
    def test_defect_explanations_serialized_on_save(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "dataset"
            rows = [
                {
                    "idx": 0,
                    "model": "codellama-7b",
                    "dataset": "ds",
                    "task_id": "1",
                    "meta": {},
                    "model_output": "x",
                    "raw_model_output": "x",
                    "closest_gt": "x",
                    "model_output_execution": "pass",
                    "closest_gt_execution": "pass",
                    "all_tries_correct": False,
                    "hallucinated": True,
                    "target_language": "python",
                    "source_language": "python",
                    "original": {"prompt": "p", "solution": "s", "tests": "t"},
                    "translated": {"prompt": "p", "solution": "s", "tests": "t"},
                    "translation_review_feedback": "ok",
                    "sampling_review_feedback": "ok",
                    "annotated_sample": "x",
                    "defect_explanations": {0: "Wrong value."},
                    "defect_fixes": {0: "fixed"},
                }
            ]
            save_rows_to_disk(path, rows)
            loaded = load_rows_from_disk(path)
            self.assertIsInstance(loaded[0]["defect_explanations"], str)
            self.assertEqual(
                loaded[0]["defect_explanations"],
                serialize_defect_explanations({0: "Wrong value."}),
            )
            self.assertEqual(loaded[0]["defect_fixes"], '{"0": "fixed"}')


if __name__ == "__main__":
    unittest.main()
