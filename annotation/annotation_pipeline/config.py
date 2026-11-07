from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from defection_agents.config import ExecutionConfig, OpenAIConfig, TargetRuntimeConfig

ANNOTATION_AGENT_NAMES = (
    "fix_producer",
    "fix_reviewer",
    "model_output_cleaner",
    "model_output_clean_reviewer",
    "fixed_sample_cleaner",
    "fixed_sample_clean_reviewer",
    "span_producer",
    "span_reviewer",
    "explanation_producer",
    "explanation_reviewer",
)

DEFAULT_PRODUCER_AGENTS = (
    "fix_producer",
    "model_output_cleaner",
    "fixed_sample_cleaner",
    "span_producer",
    "explanation_producer",
)

DEFAULT_REVIEWER_AGENTS = (
    "fix_reviewer",
    "model_output_clean_reviewer",
    "fixed_sample_clean_reviewer",
    "span_reviewer",
    "explanation_reviewer",
)


class AnnotationAgentRetryConfig(BaseModel):
    fix_max_retries: int = 10
    model_output_clean_max_retries: int = 10
    fixed_sample_clean_max_retries: int = 10
    span_max_retries: int = 10
    explanation_max_retries: int = 10


class AnnotationExecutionConfig(ExecutionConfig):
    execution_timeout: int = 120
    workspace: str = "artifacts/workspace"


class AnnotationLLMConfig(BaseModel):
    llm_model: str = "gpt-oss-120b"
    max_tokens: int = 10_000
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)

    @field_validator("max_tokens")
    @classmethod
    def _positive_max_tokens(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("max_tokens must be positive")
        return int(value)


class AnnotationLLMProfileConfig(AnnotationLLMConfig):
    agents: list[str] = Field(default_factory=list)

    @field_validator("agents")
    @classmethod
    def _nonempty_agents(cls, value: list[str]) -> list[str]:
        agents = [str(agent).strip() for agent in value if str(agent).strip()]
        if not agents:
            raise ValueError("each llm profile must list at least one agent")
        return agents


class AnnotationPipelineConfig(BaseModel):
    input_dataset: str
    output_dataset: str
    llms: Dict[str, AnnotationLLMProfileConfig] = Field(default_factory=dict)
    llm: Optional[AnnotationLLMConfig] = None
    reviewer_llm: Optional[AnnotationLLMConfig] = None
    disable_span_filtering: bool = False
    disable_explanations: bool = False
    disable_explanation_reviewer: bool = False
    disable_normalization: bool = False
    n_workers: int = 10
    limit: Optional[int] = None
    failed_only: bool = False
    force_rewrite: bool = False
    checkpoint_step: int = 1
    agent_retries: AnnotationAgentRetryConfig = Field(
        default_factory=AnnotationAgentRetryConfig
    )
    execution: AnnotationExecutionConfig = Field(
        default_factory=AnnotationExecutionConfig
    )
    target_runtime: Optional[TargetRuntimeConfig] = None
    fixed_sample_cache_path: Optional[str] = "artifacts/cache/fixed_samples.json"

    @field_validator("input_dataset", "output_dataset")
    @classmethod
    def _nonempty_path(cls, value: str) -> str:
        if not str(value or "").strip():
            raise ValueError("dataset path must be non-empty")
        return str(value).strip()

    @field_validator("n_workers")
    @classmethod
    def _positive_n_workers(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("n_workers must be positive")
        return int(value)

    @field_validator("limit")
    @classmethod
    def _positive_limit(cls, value: Optional[int]) -> Optional[int]:
        if value is None:
            return None
        if int(value) <= 0:
            raise ValueError("limit must be positive")
        return int(value)

    @field_validator("checkpoint_step")
    @classmethod
    def _positive_checkpoint_step(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("checkpoint_step must be positive")
        return int(value)

    @model_validator(mode="before")
    @classmethod
    def _coerce_llms_from_legacy(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        if data.get("llms"):
            return data

        producer_cfg = dict(data.get("llm") or {})
        reviewer_cfg = dict(data.get("reviewer_llm") or producer_cfg)
        coerced = dict(data)
        coerced["llms"] = {
            "producer": {
                **producer_cfg,
                "agents": list(DEFAULT_PRODUCER_AGENTS),
            },
            "reviewer": {
                **reviewer_cfg,
                "agents": list(DEFAULT_REVIEWER_AGENTS),
            },
        }
        return coerced

    @model_validator(mode="after")
    def _validate_llm_agent_assignments(self) -> "AnnotationPipelineConfig":
        if not self.llms:
            raise ValueError("llms must define at least one profile")

        assignments: Dict[str, str] = {}
        for profile_name, profile in self.llms.items():
            for agent_name in profile.agents:
                if agent_name not in ANNOTATION_AGENT_NAMES:
                    raise ValueError(
                        f"Unknown agent {agent_name!r} in llms.{profile_name}.agents; "
                        f"expected one of {list(ANNOTATION_AGENT_NAMES)}"
                    )
                if agent_name in assignments:
                    raise ValueError(
                        f"Agent {agent_name!r} is assigned to multiple llm profiles: "
                        f"{assignments[agent_name]!r} and {profile_name!r}"
                    )
                assignments[agent_name] = profile_name

        missing = [
            agent_name
            for agent_name in ANNOTATION_AGENT_NAMES
            if agent_name not in assignments
        ]
        if missing:
            raise ValueError(
                "Every annotation agent must be assigned to exactly one llm profile; "
                f"missing: {missing}"
            )
        return self

    def agent_llm_profile_name(self, agent_name: str) -> str:
        for profile_name, profile in self.llms.items():
            if agent_name in profile.agents:
                return profile_name
        raise KeyError(f"No llm profile assigned to agent {agent_name!r}")

    def agent_llm_profile(self, agent_name: str) -> AnnotationLLMProfileConfig:
        profile_name = self.agent_llm_profile_name(agent_name)
        return self.llms[profile_name]

    def legacy_producer_llm(self) -> AnnotationLLMConfig:
        return self.agent_llm_profile(DEFAULT_PRODUCER_AGENTS[0])

    def legacy_reviewer_llm(self) -> AnnotationLLMConfig:
        return self.agent_llm_profile(DEFAULT_REVIEWER_AGENTS[0])


def load_config(path: str | Path) -> AnnotationPipelineConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return AnnotationPipelineConfig.model_validate(raw)
