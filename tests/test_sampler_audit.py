import unittest

from defection_agents.sampler_audit import (
    agent_only_candidate_policy,
    audit_agent_transformation,
)


class SamplerAuditTests(unittest.TestCase):
    def test_audit_records_diff_without_changing_sources(self):
        raw = "(define (f x) (+ x 1))"
        model = "#lang racket\n(define (f x) (+ x 1))"

        result = audit_agent_transformation(raw, model, "racket")

        self.assertEqual(result["mode"], "agent_only_no_manual_transformation")
        self.assertTrue(result["changed"])
        self.assertTrue(result["raw_sha256"])
        self.assertTrue(result["model_output_sha256"])
        self.assertIn("+#lang racket", result["unified_diff"])
        self.assertEqual(raw, "(define (f x) (+ x 1))")
        self.assertEqual(model, "#lang racket\n(define (f x) (+ x 1))")

    def test_policy_is_language_neutral_and_does_not_reject(self):
        for language in ("go", "racket", "python"):
            with self.subTest(language=language):
                result = agent_only_candidate_policy(language)
                self.assertTrue(result["approved"])
                self.assertEqual(result["violations"], [])
                self.assertEqual(result["language"], language)


if __name__ == "__main__":
    unittest.main()
