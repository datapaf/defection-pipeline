from __future__ import annotations

from typing import Any, Optional

from crewai import Agent, LLM

from defection_agents.agents import _agent, agent_system_prompt, build_gpt_oss_llm
from defection_agents.config import OpenAIConfig


def build_annotation_llm(
    openai_cfg: OpenAIConfig,
    *,
    model: str = "gpt-oss-120b",
    max_tokens: int = 10_000,
    repo_root: Optional[Any] = None,
) -> LLM:
    return build_gpt_oss_llm(
        openai_cfg,
        model=model,
        temperature=0.0,
        max_tokens=max_tokens,
        repo_root=repo_root,
    )


def make_fix_producer(llm: LLM) -> Agent:
    return _agent(
        role="Fix producer",
        goal=(
            "Produce a passing fixed_sample for a failing row by applying the "
            "smallest code repairs to model_output that address test failures."
        ),
        backstory=(
            "You are an expert debugger who repairs failing generated code while "
            "preserving all correct regions of the original sample."
        ),
        llm=llm,
    )


def make_fix_reviewer(llm: LLM) -> Agent:
    return _agent(
        role="Fix reviewer",
        goal=(
            "Validate that fixed_sample passes all tests and is a reasonable "
            "correction of model_output, not an unrelated rewrite."
        ),
        backstory=(
            "You reject fixes that fail tests or solve a different problem than "
            "the one implied by the prompt and execution feedback."
        ),
        llm=llm,
    )


def make_span_producer(llm: LLM) -> Agent:
    return _agent(
        role="Span producer",
        goal=(
            "Select which preliminary defect spans to remove because they are "
            "syntactic differences only (formatting, spacing, equivalent renames)."
        ),
        backstory=(
            "You keep every semantic defect span and drop only spans that differ "
            "from fixed_sample cosmetically, without changing program behavior."
        ),
        llm=llm,
    )


def make_span_reviewer(llm: LLM) -> Agent:
    return _agent(
        role="Span reviewer",
        goal=(
            "Verify spans_to_remove lists every syntactic-difference preliminary span "
            "and keeps every semantic defect span."
        ),
        backstory=(
            "You audit only whether the filter removed cosmetic diff noise while "
            "preserving true failure-causing defects."
        ),
        llm=llm,
    )


def make_explanation_producer(llm: LLM) -> Agent:
    return _agent(
        role="Explanation producer",
        goal=(
            "Write one short sentence per defect in the List of defects, "
            "explaining the true core issue for each defect verbatim span."
        ),
        backstory=(
            "You read the List of defects (type, verbatim text, and fix) and "
            "describe what is wrong with each defect without prescribing how to fix it."
        ),
        llm=llm,
    )


def make_model_output_cleaner(llm: LLM) -> Agent:
    return _agent(
        role="Model output cleaner",
        goal=(
            "Remove comments, docstrings, and demo blocks from model_output while "
            "preserving every executable statement."
        ),
        backstory=(
            "You strip documentation and demo noise from generated code without "
            "changing program behavior or fixing defects."
        ),
        llm=llm,
    )


def make_model_output_clean_reviewer(llm: LLM) -> Agent:
    return _agent(
        role="Model output clean reviewer",
        goal=(
            "Verify the cleaned model_output removed only comments, docstrings, and "
            "demos, leaving all executable code unchanged."
        ),
        backstory=(
            "You reject cleanings that delete or rewrite executable code, even when "
            "the result still looks plausible."
        ),
        llm=llm,
    )


def make_fixed_sample_cleaner(llm: LLM) -> Agent:
    return _agent(
        role="Fixed sample cleaner",
        goal=(
            "Remove comments, docstrings, and demo blocks from fixed_sample while "
            "preserving every executable statement."
        ),
        backstory=(
            "You strip documentation and demo noise from repaired code without "
            "changing program behavior."
        ),
        llm=llm,
    )


def make_fixed_sample_clean_reviewer(llm: LLM) -> Agent:
    return _agent(
        role="Fixed sample clean reviewer",
        goal=(
            "Verify the cleaned fixed_sample removed only comments, docstrings, and "
            "demos, leaving all executable code unchanged."
        ),
        backstory=(
            "You reject cleanings that delete or rewrite executable code and ensure "
            "the cleaned sample still passes tests when applicable."
        ),
        llm=llm,
    )


def make_explanation_reviewer(llm: LLM) -> Agent:
    return _agent(
        role="Explanation reviewer",
        goal=(
            "Validate defect_explanations completeness and quality against the "
            "List of defects: one clear sentence per defect with keys 0..K-1."
        ),
        backstory=(
            "You ensure every defect explanation names the actual mistake for "
            "the corresponding entry in the List of defects, briefly and without "
            "fix instructions."
        ),
        llm=llm,
    )


def fix_producer_json_hint() -> str:
    return 'JSON {"producer_analysis": str, "fixed_sample": str}'


def model_output_clean_producer_json_hint() -> str:
    return 'JSON {"producer_analysis": str, "model_output": str}'


def fixed_sample_clean_producer_json_hint() -> str:
    return 'JSON {"producer_analysis": str, "fixed_sample": str}'


def span_producer_json_hint() -> str:
    return 'JSON {"span_analysis": str, "spans_to_remove": [int, ...]}'


def explanation_producer_json_hint() -> str:
    return 'JSON {"producer_analysis": str, "defect_explanations": {"0": str, ...}}'


def reviewer_json_hint() -> str:
    return 'JSON {"approved": bool, "feedback": str}'


__all__ = [
    "agent_system_prompt",
    "build_annotation_llm",
    "explanation_producer_json_hint",
    "fix_producer_json_hint",
    "fixed_sample_clean_producer_json_hint",
    "make_explanation_producer",
    "make_explanation_reviewer",
    "make_fix_producer",
    "make_fix_reviewer",
    "make_fixed_sample_clean_reviewer",
    "make_fixed_sample_cleaner",
    "make_model_output_clean_reviewer",
    "make_model_output_cleaner",
    "make_span_producer",
    "make_span_reviewer",
    "model_output_clean_producer_json_hint",
    "reviewer_json_hint",
    "span_producer_json_hint",
]
