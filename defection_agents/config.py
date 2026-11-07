from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class PromptConfig(BaseModel):
    mode: Literal["text", "chat"] = "chat"
    system: Optional[str] = None
    prefix: Optional[str] = None
    suffix: Optional[str] = None
    few_shot_path: Optional[str] = None


class DatasetConfig(BaseModel):
    name: str
    source: Literal["humaneval", "mbpp", "jsonl"]
    task_type: Literal["cg", "apr"] = "cg"
    language: Optional[str] = None
    path: Optional[str] = None
    limit: Optional[int] = None
    prompt: PromptConfig = Field(default_factory=PromptConfig)
    extra: Dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _require_jsonl_path(self) -> "DatasetConfig":
        if self.source == "jsonl" and not self.path:
            raise ValueError("jsonl datasets require 'path'")
        return self


class LLMConfig(BaseModel):
    name: str
    model: str
    backend: Literal["ollama", "openai"] = "ollama"
    host: Optional[str] = None
    temperature: float = 0.9
    max_tokens: int = 1400
    top_p: float = 1.0
    extra: Dict[str, Any] = Field(default_factory=dict)


class OllamaConfig(BaseModel):
    host: str = "http://127.0.0.1:11434"
    auto_pull: bool = True
    timeout_seconds: float = 600.0
    pull_timeout_seconds: float = 7200.0


class OpenAIConfig(BaseModel):
    base_url: str = "http://127.0.0.1:8000/v1"
    api_key_path: str = "secrets/openai_api_key"
    api_key: Optional[str] = None
    timeout_seconds: float = 600.0
    reasoning_effort: str = "low"
    include_reasoning: bool = False


class ExecutionConfig(BaseModel):
    backend: Literal["docker", "local"] = "docker"
    image: str = "defection-runner:latest"
    memory: str = "1g"
    cpus: str = "1"
    network: str = "none"


class AgentRetryConfig(BaseModel):
    """Max refinement loops for translator / sampler review cycles."""

    translation_max_retries: int = 5
    reference_solution_max_retries: int = 2
    adapter_max_retries: int = 3
    sampling_max_retries: int = 5

    @field_validator(
        "translation_max_retries",
        "reference_solution_max_retries",
        "adapter_max_retries",
        "sampling_max_retries",
    )
    @classmethod
    def _positive_retry_counts(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("agent retry counts must be positive")
        return int(value)


class DifferentialTestingConfig(BaseModel):
    enabled: bool = True
    seed: int = 0
    max_generated_cases: int = 20
    case_timeout_seconds: float = 5.0
    allow_translated_test_fallback: bool = False

    @field_validator("max_generated_cases")
    @classmethod
    def _nonnegative_cases(cls, value: int) -> int:
        if int(value) < 0:
            raise ValueError("max_generated_cases must be non-negative")
        return int(value)

    @field_validator("case_timeout_seconds")
    @classmethod
    def _positive_case_timeout(cls, value: float) -> float:
        if float(value) <= 0:
            raise ValueError("case_timeout_seconds must be positive")
        return float(value)


class TargetRuntimeConfig(BaseModel):
    """Configuration-only contract for executing a translated language."""

    command: str
    solution_filename: str = "solution.txt"
    test_filename: str = "tests.txt"
    adapter_filename: Optional[str] = None
    # Deterministic adapter source used instead of LLM generation/repair.
    # Relative to the repo root unless absolute. Placeholders:
    #   __DEFECTION_ENTRY_POINT__, __DEFECTION_SOLUTION_FILENAME__
    adapter_template_path: Optional[str] = None
    case_command: Optional[str] = None
    workdir: Optional[str] = None
    environment: Dict[str, str] = Field(default_factory=dict)
    signature_pattern: Optional[str] = None

    @field_validator("solution_filename", "test_filename", "adapter_filename")
    @classmethod
    def _safe_filename(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        name = str(value or "").strip()
        if not name or Path(name).name != name or name in {".", ".."}:
            raise ValueError("runtime filenames must be plain file names")
        return name

    @field_validator("command")
    @classmethod
    def _nonempty_command(cls, value: str) -> str:
        command = str(value or "").strip()
        if not command:
            raise ValueError("target_runtime.command must not be empty")
        return command

    @field_validator("signature_pattern")
    @classmethod
    def _valid_signature_pattern(cls, value: Optional[str]) -> Optional[str]:
        if value is None or not str(value).strip():
            return None
        try:
            re.compile(str(value))
        except re.error as exc:
            raise ValueError(f"invalid target_runtime.signature_pattern: {exc}") from exc
        return str(value)


DEFAULT_TRANSLATION_SYSTEM = (
    "You are an expert software engineer who translates coding-benchmark "
    "prompts between programming languages while preserving problem semantics."
)

DEFAULT_PROMPT_TRANSLATION_INSTRUCTIONS = """\
Rewrite the coding task below from {source_language} into {target_language}.

Output ONLY the translated prompt using this exact section layout.
Omit any section that would be empty (do not print its header).

TASK FORMULATION
<natural-language problem statement>

EXAMPLES
<examples rewritten into idiomatic {target_language}>

FUNCTION SIGNATURE
<idiomatic {target_language} function signature(s) to implement>

Rules:
- TASK FORMULATION must keep the original natural-language wording unchanged \
(copy it; do not paraphrase, shorten, or expand). Exclude source-language code \
stubs, imports, type annotations, and doctest/assert lines from this section; \
those belong in EXAMPLES / FUNCTION SIGNATURE when present.
- EXAMPLES must rewrite every original example/doctest/assert into idiomatic \
{target_language} call/result form. If the original has no examples, omit the \
EXAMPLES section entirely.
- FUNCTION SIGNATURE must give the idiomatic {target_language} signature(s) for \
the function(s) the model should implement. If no entry point can be inferred, \
omit the FUNCTION SIGNATURE section entirely.
- Do not solve the problem. Do not include implementations.
- Do not use markdown fences or any commentary outside the sections.
- Section headers must appear exactly as: TASK FORMULATION, EXAMPLES, \
FUNCTION SIGNATURE (when the section is included).
- Separate consecutive sections with a single blank line.
"""

DEFAULT_SOLUTION_TRANSLATION_INSTRUCTIONS = """\
Translate the reference solution below from {source_language} into {target_language}.

Requirements:
- Preserve the algorithm and behavior.
- Produce a complete, idiomatic {target_language} implementation.
- Output ONLY the translated code. No markdown fences, no commentary.

Original prompt (for context):
{prompt}

Reference solution:
{solution}
"""

DEFAULT_TEST_TRANSLATION_INSTRUCTIONS = """\
Translate the unit tests / assertions below from {source_language} into {target_language}.

Requirements:
- Preserve every test case and expected outcome.
- Rewrite calls, types, and assertions into idiomatic {target_language}.
- Keep the same coverage; do not add or remove cases.
- Tests must be deterministic: do not seed randomness from the clock, read the
  environment, use the network, or depend on execution order.
- Output ONLY the translated tests. No markdown fences, no commentary.

Function / entry point (if known): {entry_point}

Original prompt (for context):
{prompt}

Tests:
{tests}
"""


class PromptTranslationConfig(BaseModel):
    enabled: bool = True
    translate_solutions: bool = True
    model: str = "gpt-oss-120b"
    reviewer_model: Optional[str] = None
    temperature: float = 0.0
    max_tokens: int = 2048
    # Relative to the repo root unless absolute.
    cache_path: Optional[str] = "artifacts/cache/prompt_translations.json"
    # When true, always re-run translation (skip cache reads; still write cache).
    enforce_translation: bool = False
    # The current deterministic audit understands Python-to-Go syntax. Disable it
    # for other targets and rely on execution plus the independent semantic reviewer.
    static_test_audit_enabled: bool = True
    # Optional prompt overrides. Placeholders:
    #   system: (none)
    #   prompt_instructions: {source_language}, {target_language}, {entry_point}
    #   solution_instructions: {source_language}, {target_language}, {entry_point},
    #                          {prompt}, {solution}
    #   test_instructions: {source_language}, {target_language}, {entry_point},
    #                       {prompt}, {tests}
    system: Optional[str] = None
    prompt_instructions: Optional[str] = None
    solution_instructions: Optional[str] = None
    test_instructions: Optional[str] = None
    adapter_instructions: Optional[str] = None

    def resolved_system(self) -> str:
        text = self.system if self.system is not None else DEFAULT_TRANSLATION_SYSTEM
        return str(text).strip() or DEFAULT_TRANSLATION_SYSTEM

    def resolved_reviewer_model(self) -> str:
        return str(self.reviewer_model or self.model).strip()

    def resolved_prompt_instructions(self) -> str:
        text = (
            self.prompt_instructions
            if self.prompt_instructions is not None
            else DEFAULT_PROMPT_TRANSLATION_INSTRUCTIONS
        )
        return str(text).strip() or DEFAULT_PROMPT_TRANSLATION_INSTRUCTIONS

    def resolved_solution_instructions(self) -> str:
        text = (
            self.solution_instructions
            if self.solution_instructions is not None
            else DEFAULT_SOLUTION_TRANSLATION_INSTRUCTIONS
        )
        return str(text).strip() or DEFAULT_SOLUTION_TRANSLATION_INSTRUCTIONS

    def resolved_test_instructions(self) -> str:
        text = (
            self.test_instructions
            if self.test_instructions is not None
            else DEFAULT_TEST_TRANSLATION_INSTRUCTIONS
        )
        return str(text).strip() or DEFAULT_TEST_TRANSLATION_INSTRUCTIONS

    def resolved_adapter_instructions(self) -> str:
        return str(self.adapter_instructions or "").strip()

    def prompt_fingerprint(self) -> str:
        """Stable digest of active translation prompts (for cache keys)."""
        digest = hashlib.sha256()
        for part in (
            self.resolved_system(),
            self.resolved_prompt_instructions(),
            self.resolved_solution_instructions(),
            self.resolved_test_instructions(),
            self.resolved_adapter_instructions(),
        ):
            digest.update(part.encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()


class PipelineConfig(BaseModel):
    output_dataset: str = "artifacts/data/defection-agentic"
    datasets: List[DatasetConfig]
    eval_models: List[LLMConfig]
    target_language: Optional[str] = None
    k_samples: int = 10
    n_workers: int = 10
    hallucinations_only: bool = False
    save_audit_logs: bool = False
    allow_partial_samples: bool = True
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    openai: OpenAIConfig = Field(default_factory=OpenAIConfig)
    prompt_translation: PromptTranslationConfig = Field(
        default_factory=PromptTranslationConfig
    )
    agent_retries: AgentRetryConfig = Field(default_factory=AgentRetryConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    differential_testing: DifferentialTestingConfig = Field(
        default_factory=DifferentialTestingConfig
    )
    # Optional generic runner for target languages without a built-in executor.
    # Language-specific commands and filenames belong in YAML, not workflow code.
    target_runtime: Optional[TargetRuntimeConfig] = None
    # Optional independent OpenAI-compatible endpoint for both reviewer agents.
    reviewer_openai: Optional[OpenAIConfig] = None
    execution_timeout: int = 120
    workspace: str = "artifacts/workspace"

    @field_validator("datasets")
    @classmethod
    def _nonempty_datasets(cls, value: List[DatasetConfig]) -> List[DatasetConfig]:
        if not value:
            raise ValueError("At least one dataset is required")
        return value

    @field_validator("eval_models")
    @classmethod
    def _nonempty_models(cls, value: List[LLMConfig]) -> List[LLMConfig]:
        if not value:
            raise ValueError("At least one eval model is required")
        return value

    @field_validator("k_samples")
    @classmethod
    def _positive_k_samples(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("k_samples must be positive")
        return int(value)

    @field_validator("n_workers")
    @classmethod
    def _positive_n_workers(cls, value: int) -> int:
        if int(value) <= 0:
            raise ValueError("n_workers must be positive")
        return int(value)

    @model_validator(mode="after")
    def _validate_protocol_runtime(self) -> "PipelineConfig":
        runtime = self.target_runtime
        if self.differential_testing.enabled and runtime is not None:
            if not runtime.adapter_filename or not str(runtime.case_command or "").strip():
                raise ValueError(
                    "differential target_runtime requires adapter_filename and case_command"
                )
            if (
                not runtime.adapter_template_path
                and not self.prompt_translation.resolved_adapter_instructions()
            ):
                raise ValueError(
                    "differential target_runtime requires "
                    "target_runtime.adapter_template_path or "
                    "prompt_translation.adapter_instructions"
                )
        return self


def load_config(path: str | Path) -> PipelineConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    if "output_csv" in raw and "output_dataset" not in raw:
        raw["output_dataset"] = str(raw.pop("output_csv")).removesuffix(".csv")
    if "batch_size" in raw and "n_workers" not in raw:
        raw["n_workers"] = raw.pop("batch_size")
    return PipelineConfig.model_validate(raw)
