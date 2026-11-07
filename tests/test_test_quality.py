import unittest

from defection_agents.test_quality import audit_test_translation, python_test_facts


class TestTestQuality(unittest.TestCase):
    def test_literal_coverage_and_hashes_are_recorded(self):
        audit = audit_test_translation(
            "assert add(1, 2) == 3\nassert add(-4, 4) == 0",
            'if got := add(1, 2); got != 3 { t.Errorf("got %d", got) }\n'
            'if got := add(-4, 4); got != 0 { t.Errorf("got %d", got) }',
        )
        self.assertTrue(audit["approved_by_static_gates"])
        self.assertEqual(audit["literal_coverage"]["ratio"], 1.0)
        self.assertEqual(len(audit["original_tests_sha256"]), 64)

    def test_rejects_clock_seeded_tests(self):
        audit = audit_test_translation(
            "assert f(1) == 1",
            "rand.Seed(time.Now().UnixNano())\nif f(1) != 1 { t.Fatal() }",
        )
        self.assertIn("NONDETERMINISTIC_OR_EXTERNAL_TESTS", audit["errors"])
        self.assertFalse(audit["approved_by_static_gates"])

    def test_rejects_global_randomness_even_without_manual_seed(self):
        audit = audit_test_translation(
            "assert f(1) == 1",
            "if f(rand.Intn(3)) != 1 { t.Fatal() }",
        )
        self.assertIn("NONDETERMINISTIC_OR_EXTERNAL_TESTS", audit["errors"])

    def test_rejects_tests_without_detectable_assertions(self):
        audit = audit_test_translation("assert f(1) == 1", "result := f(1)")
        self.assertIn("NO_DETECTED_GO_ASSERTIONS", audit["errors"])

    def test_dynamic_source_is_explicit(self):
        facts = python_test_facts("for x in range(10):\n    assert f(x) == x")
        self.assertTrue(facts["dynamic"])


if __name__ == "__main__":
    unittest.main()
