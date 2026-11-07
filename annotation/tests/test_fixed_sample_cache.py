from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from annotation_pipeline.fixed_sample_cache import FixedSampleCache


class FixedSampleCacheTests(unittest.TestCase):
    def test_put_get_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "fixed_samples.json"
            cache = FixedSampleCache(cache_path)
            key = FixedSampleCache.make_key(
                dataset="ds",
                task_id="1",
                model="m",
                target_language="python",
                model_output="code",
            )
            cache.put(
                key,
                {
                    "model_output": "cleaned code",
                    "fixed_sample": "fixed",
                    "fixed_sample_execution": "pass",
                    "execution_status": "pass",
                    "fix_review_feedback": "ok",
                    "model_output_clean_review_feedback": "clean ok",
                    "fixed_sample_clean_review_feedback": "clean ok",
                },
            )
            loaded = cache.get(key)
            assert loaded is not None
            self.assertEqual(loaded["model_output"], "cleaned code")
            self.assertEqual(loaded["fixed_sample"], "fixed")

    def test_delete_removes_entry(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cache_path = Path(tmpdir) / "fixed_samples.json"
            cache = FixedSampleCache(cache_path)
            key = "abc"
            cache.put(key, {"fixed_sample": "x", "execution_status": "pass"})
            cache.delete(key)
            self.assertIsNone(cache.get(key))


if __name__ == "__main__":
    unittest.main()
