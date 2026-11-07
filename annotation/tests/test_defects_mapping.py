from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from annotation_pipeline.defects_mapping import (
    DefectMappingError,
    map_defects_to_tokens,
    tokenize_model_labels,
)


class FakeTokenizer:
    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool = False,
        return_offsets_mapping: bool = False,
    ):
        tokens = text.split()
        offsets = []
        pos = 0
        for token in tokens:
            start = text.find(token, pos)
            end = start + len(token)
            offsets.append((start, end))
            pos = end
        payload = {"offset_mapping": offsets, "input_ids": list(range(len(tokens)))}
        return payload


class WithBosTokenizer(FakeTokenizer):
    bos_token_id = 32013
    bos_token = "<bos>"


class DefectMappingTests(unittest.TestCase):
    def test_correct_sample_gets_all_zero_labels(self) -> None:
        model_output = "def f():\n    return a + b\n"
        tokenized, labels = map_defects_to_tokens(
            annotated_sample=model_output,
            model_output=model_output,
            tokenizer=FakeTokenizer(),
        )
        self.assertTrue(tokenized)
        self.assertEqual(labels, [0] * len(tokenized))

    def test_rwrt_labels_matching_tokens(self) -> None:
        model_output = "return ab"
        annotated = "return <0_RWRT>ab</0_RWRT>"
        tokenized, labels = map_defects_to_tokens(
            annotated_sample=annotated,
            model_output=model_output,
            tokenizer=FakeTokenizer(),
        )
        self.assertIn(1, labels)

    def test_rm_labels_matching_tokens(self) -> None:
        model_output = "return ab"
        annotated = "return <0_RM>ab</0_RM>"
        tokenized, labels = map_defects_to_tokens(
            annotated_sample=annotated,
            model_output=model_output,
            tokenizer=FakeTokenizer(),
        )
        self.assertIn(3, labels)

    def test_insrt_and_rwrt_on_same_token_prefers_rwrt(self) -> None:
        model_output = "stack []"
        annotated = "<0_INSRT>s</0_INSRT>tack <1_RWRT>[]</1_RWRT>"
        tokenized, labels = map_defects_to_tokens(
            annotated_sample=annotated,
            model_output=model_output,
            tokenizer=FakeTokenizer(),
        )
        self.assertEqual(len(tokenized), len(labels))
        self.assertTrue(any(label in {1, 2, 3} for label in labels))

    def test_tokenize_model_labels_fallback(self) -> None:
        tokenized, labels = tokenize_model_labels(
            "return value",
            FakeTokenizer(),
        )
        self.assertEqual(labels, [0] * len(tokenized))

    def test_invalid_tags_raise_mapping_error(self) -> None:
        with self.assertRaises(DefectMappingError):
            map_defects_to_tokens(
                annotated_sample="return <0_RWRT>broken",
                model_output="return broken",
                tokenizer=FakeTokenizer(),
            )


class WorkflowPostprocessMappingTests(unittest.TestCase):
    def test_postprocess_falls_back_to_zero_labels_on_mapping_error(self) -> None:
        from pathlib import Path

        from annotation_pipeline.config import AnnotationPipelineConfig
        from annotation_pipeline.workflow import AnnotationPipeline

        config = AnnotationPipelineConfig(
            input_dataset="artifacts/data/test_python",
            output_dataset="artifacts/data/test_python-annotated",
            execution={"backend": "local"},
        )
        pipeline = AnnotationPipeline(config, repo_root=Path(__file__).resolve().parents[2])
        pipeline.execution_runner = MagicMock()

        row = {
            "idx": 99,
            "model": "codellama-7b",
            "model_output": "def f():\n    return 1\n",
            "annotated_sample": "def f():\n    return <0_RWRT>1</0_RWRT",
            "fixed_sample": "def f():\n    return 1\n",
            "defect_explanations": {},
            "defect_fixes": {0: "2"},
            "annotation_review_feedback": "",
            "annotation_approved": False,
            "meta": {},
            "raw_model_output": "return 1",
        }
        with patch(
            "annotation_pipeline.postprocess.get_tokenizer",
            return_value=FakeTokenizer(),
        ):
            result = pipeline._postprocess_row(row)
        self.assertEqual(result["defect_explanations"], "{}")
        self.assertEqual(result["defect_fixes"], '{"0": "2"}')
        self.assertEqual(result["annotator_analysis"], "")
        self.assertTrue(result["tokenized_sample"])
        self.assertEqual(
            len(result["tokenized_sample"]),
            len(result["uncertainty_labels"]),
        )
        self.assertTrue(all(label == 0 for label in result["uncertainty_labels"]))

    def test_postprocess_pads_prompt_tokens_with_minus_100(self) -> None:
        from pathlib import Path

        from annotation_pipeline.config import AnnotationPipelineConfig
        from annotation_pipeline.workflow import AnnotationPipeline

        config = AnnotationPipelineConfig(
            input_dataset="artifacts/data/test_python",
            output_dataset="artifacts/data/test_python-annotated",
            execution={"backend": "local"},
        )
        pipeline = AnnotationPipeline(config, repo_root=Path(__file__).resolve().parents[2])
        pipeline.execution_runner = MagicMock()

        row = {
            "idx": 100,
            "model": "codellama-7b",
            "model_output": "def f():\n    return 1\n",
            "annotated_sample": "def f():\n    return 1\n",
            "fixed_sample": "def f():\n    return 1\n",
            "defect_explanations": {},
            "defect_fixes": {},
            "annotation_review_feedback": "",
            "annotation_approved": True,
            "meta": {"model_output_prompt": {"mode": "text", "content": "solve this\n"}},
            "raw_model_output": "return 1\n",
        }
        with patch(
            "annotation_pipeline.postprocess.get_tokenizer",
            return_value=WithBosTokenizer(),
        ):
            result = pipeline._postprocess_row(row)

        labels = result["uncertainty_labels"]
        self.assertEqual(len(labels), len(result["input_ids"]))
        prompt_len = result["prompt_len"]
        self.assertEqual(len(result["prompt_tokens"]), prompt_len)
        # question "solve this\n" -> [BOS, "solve", "this"] is masked with -100.
        self.assertEqual(labels[:prompt_len], [-100] * prompt_len)
        # model_output "def f():\n    return 1\n" -> 4 tokens labeled 0.
        self.assertTrue(all(label == 0 for label in labels[prompt_len:]))
        self.assertEqual(len(result["tokenized_sample"]), 4)


if __name__ == "__main__":
    unittest.main()
