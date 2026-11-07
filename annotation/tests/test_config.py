from __future__ import annotations

import unittest
from pathlib import Path

from annotation_pipeline.config import (
    ANNOTATION_AGENT_NAMES,
    AnnotationPipelineConfig,
    load_config,
)


class AnnotationConfigTests(unittest.TestCase):
    def test_legacy_llm_fields_are_coerced_to_llms(self) -> None:
        config = AnnotationPipelineConfig(
            input_dataset="in",
            output_dataset="out",
            llm={
                "llm_model": "producer-model",
                "max_tokens": 1000,
            },
            reviewer_llm={
                "llm_model": "reviewer-model",
                "max_tokens": 2000,
            },
        )
        self.assertIn("producer", config.llms)
        self.assertIn("reviewer", config.llms)
        self.assertEqual(config.llms["producer"].llm_model, "producer-model")
        self.assertEqual(config.llms["reviewer"].llm_model, "reviewer-model")
        self.assertEqual(
            sorted(
                agent
                for profile in config.llms.values()
                for agent in profile.agents
            ),
            sorted(ANNOTATION_AGENT_NAMES),
        )

    def test_explicit_llms_assign_each_agent_once(self) -> None:
        config_path = (
            Path(__file__).resolve().parents[2]
            / "configs"
            / "annotation"
            / "dsc_python_smoke.yaml"
        )
        config = load_config(config_path)
        self.assertEqual(config.llms["gpt"].llm_model, "gpt-oss-120b")
        self.assertEqual(
            config.llms["gemma"].llm_model,
            "google/gemma-4-31B-it",
        )
        self.assertEqual(
            config.agent_llm_profile_name("fix_producer"),
            "gpt",
        )
        self.assertEqual(
            config.agent_llm_profile_name("span_reviewer"),
            "gemma",
        )

    def test_duplicate_agent_assignment_raises(self) -> None:
        with self.assertRaises(ValueError):
            AnnotationPipelineConfig(
                input_dataset="in",
                output_dataset="out",
                llms={
                    "one": {
                        "llm_model": "a",
                        "agents": list(ANNOTATION_AGENT_NAMES),
                    },
                    "two": {
                        "llm_model": "b",
                        "agents": ["fix_producer"],
                    },
                },
            )

    def test_missing_agent_assignment_raises(self) -> None:
        with self.assertRaises(ValueError):
            AnnotationPipelineConfig(
                input_dataset="in",
                output_dataset="out",
                llms={
                    "only": {
                        "llm_model": "a",
                        "agents": ["fix_producer"],
                    },
                },
            )


if __name__ == "__main__":
    unittest.main()
