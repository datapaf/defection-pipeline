from __future__ import annotations

import unittest
from unittest.mock import patch

from annotation_pipeline import preliminary_spans
from annotation_pipeline.preliminary_spans import (
    _normalize_sequence,
    _raw_sequence,
    analyze_preliminary_spans,
    compute_preliminary_spans,
)


class CharTokenizer:
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ):
        return {"offset_mapping": [(index, index + 1) for index in range(len(text))]}


class PreliminarySpansTests(unittest.TestCase):
    def test_whitespace_only_diff_emits_no_tags(self) -> None:
        model_output = "a+b"
        fixed_sample = "a + b"
        annotated = compute_preliminary_spans(
            model_output=model_output,
            fixed_sample=fixed_sample,
            tokenizer=CharTokenizer(),
        )
        self.assertEqual(annotated, model_output)

    def test_operator_change_emits_rwrt(self) -> None:
        model_output = "return a+b"
        fixed_sample = "return a*b"
        annotated = compute_preliminary_spans(
            model_output=model_output,
            fixed_sample=fixed_sample,
            tokenizer=CharTokenizer(),
        )
        self.assertIn("<0_RWRT>", annotated)
        self.assertIn("+", annotated)

    def test_pure_deletion_emits_rm(self) -> None:
        model_output = "return a+b"
        fixed_sample = "return ab"
        annotated, span_infos = analyze_preliminary_spans(
            model_output=model_output,
            fixed_sample=fixed_sample,
            tokenizer=CharTokenizer(),
        )
        self.assertIn("<0_RM>", annotated)
        self.assertEqual(span_infos[0].kind, "RM")
        self.assertEqual(span_infos[0].fix_text, "")

    def test_analyze_preliminary_spans_captures_fix_text(self) -> None:
        model_output = "return a+b"
        fixed_sample = "return a*b"
        annotated, span_infos = analyze_preliminary_spans(
            model_output=model_output,
            fixed_sample=fixed_sample,
            tokenizer=CharTokenizer(),
        )
        self.assertIn("<0_RWRT>", annotated)
        self.assertEqual(len(span_infos), 1)
        self.assertEqual(span_infos[0].fix_text, "*")
        self.assertEqual(span_infos[0].model_text, "+")

    def test_disable_normalization_uses_raw_sequence(self) -> None:
        model_output = "return a+b"
        fixed_sample = "return a*b"
        tokenizer = CharTokenizer()
        with patch.object(
            preliminary_spans,
            "_normalize_sequence",
            wraps=_normalize_sequence,
        ) as normalize_mock, patch.object(
            preliminary_spans,
            "_raw_sequence",
            wraps=_raw_sequence,
        ) as raw_mock:
            compute_preliminary_spans(
                model_output=model_output,
                fixed_sample=fixed_sample,
                tokenizer=tokenizer,
                disable_normalization=True,
            )

        raw_mock.assert_called()
        normalize_mock.assert_not_called()

    def test_default_normalization_uses_normalized_sequence(self) -> None:
        model_output = "return a+b"
        fixed_sample = "return a*b"
        tokenizer = CharTokenizer()
        with patch.object(
            preliminary_spans,
            "_normalize_sequence",
            wraps=_normalize_sequence,
        ) as normalize_mock, patch.object(
            preliminary_spans,
            "_raw_sequence",
            wraps=_raw_sequence,
        ) as raw_mock:
            compute_preliminary_spans(
                model_output=model_output,
                fixed_sample=fixed_sample,
                tokenizer=tokenizer,
            )

        normalize_mock.assert_called()
        raw_mock.assert_not_called()

    def test_raw_sequence_preserves_whitespace_tokens(self) -> None:
        offsets = [(0, 1), (1, 2), (2, 3), (3, 4)]
        tokens = _raw_sequence("a  b", offsets)
        self.assertEqual([token.value for token in tokens], ["a", " ", " ", "b"])
        self.assertEqual([token.is_ws for token in tokens], [False, True, True, False])


if __name__ == "__main__":
    unittest.main()
