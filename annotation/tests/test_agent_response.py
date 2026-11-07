from __future__ import annotations

import unittest

from annotation_pipeline.agent_response import (
    parse_producer_json,
    parse_reviewer_json,
    producer_parse_retry_hint,
)


class AgentResponseTests(unittest.TestCase):
    def test_parse_fix_producer_json(self) -> None:
        parsed = parse_producer_json(
            '{"producer_analysis": "analysis", "fixed_sample": "code"}',
            required_keys=("producer_analysis", "fixed_sample"),
        )
        self.assertEqual(parsed["fixed_sample"], "code")

    def test_parse_span_producer_json(self) -> None:
        parsed = parse_producer_json(
            '{"span_analysis": "ok", "spans_to_remove": [1, 3]}',
            required_keys=("span_analysis", "spans_to_remove"),
        )
        self.assertEqual(parsed["spans_to_remove"], [1, 3])

    def test_parse_reviewer_json(self) -> None:
        parsed = parse_reviewer_json('{"approved": true, "feedback": ""}')
        self.assertTrue(parsed["approved"])

    def test_retry_hint_lists_missing_keys(self) -> None:
        hint = producer_parse_retry_hint(
            "broken",
            required_keys=("producer_analysis", "fixed_sample"),
        )
        self.assertIn("fixed_sample", hint)


if __name__ == "__main__":
    unittest.main()
