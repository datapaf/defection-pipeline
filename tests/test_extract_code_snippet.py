import unittest

from defection_agents.utils import extract_code_snippet


class ExtractCodeSnippetTests(unittest.TestCase):
    def test_preserves_lang_directive_before_fence(self) -> None:
        raw = "#lang racket\n\n```racket\n(define (f x) x)\n```"
        out = extract_code_snippet(raw, language="racket")
        self.assertTrue(out.lstrip().startswith("#lang racket"))
        self.assertIn("(define (f x) x)", out)

    def test_preserves_lang_inside_fence(self) -> None:
        raw = "```racket\n#lang racket\n(define (f x) x)\n```"
        out = extract_code_snippet(raw, language="racket")
        self.assertEqual(out, "#lang racket\n(define (f x) x)")

    def test_does_not_duplicate_lang_directive(self) -> None:
        raw = "#lang racket\n```racket\n#lang racket\n(define (f x) x)\n```"
        out = extract_code_snippet(raw, language="racket")
        self.assertEqual(out.count("#lang racket"), 1)

    def test_unfenced_racket_keeps_lang(self) -> None:
        raw = "Sure.\n#lang racket\n(define (f x) x)\n"
        out = extract_code_snippet(raw, language="racket")
        self.assertTrue(out.lstrip().startswith("#lang racket"))


if __name__ == "__main__":
    unittest.main()
