from __future__ import annotations

from typing import Any, Optional

from crewai import Agent, LLM

from defection_agents.config import OpenAIConfig, OllamaConfig, LLMConfig
from defection_agents.secrets import load_openai_api_key_optional
from defection_agents.llm_clients import DEFAULT_OPENAI_API_KEY


def build_gpt_oss_llm(
    openai_cfg: OpenAIConfig,
    *,
    model: str = "gpt-oss-120b",
    temperature: float = 0.0,
    max_tokens: int = 4096,
    repo_root: Optional[Any] = None,
) -> LLM:
    api_key = (openai_cfg.api_key or "").strip() or load_openai_api_key_optional(
        openai_cfg.api_key_path,
        repo_root=repo_root,
        default=DEFAULT_OPENAI_API_KEY,
    )
    return LLM(
        model=f"openai/{model}",
        base_url=openai_cfg.base_url.rstrip("/"),
        api_key=api_key or DEFAULT_OPENAI_API_KEY,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def build_ollama_llm(
    ollama_cfg: OllamaConfig,
    eval_model: LLMConfig,
) -> LLM:
    # Ollama exposes an OpenAI-compatible surface at /v1.
    host = (eval_model.host or ollama_cfg.host).rstrip("/")
    if host.endswith("/v1"):
        base_url = host
    else:
        base_url = f"{host}/v1"
    return LLM(
        model=f"openai/{eval_model.model}",
        base_url=base_url,
        api_key="ollama",
        temperature=eval_model.temperature,
        max_tokens=eval_model.max_tokens,
    )


def agent_system_prompt(agent: Agent, *, json_hint: str = "") -> str:
    """Build an OpenAI-style system prompt from a CrewAI agent definition."""
    parts = [f"You are the {agent.role}."]
    goal = str(getattr(agent, "goal", "") or "").strip()
    backstory = str(getattr(agent, "backstory", "") or "").strip()
    if goal:
        parts.append(f"Goal: {goal}")
    if backstory:
        parts.append(backstory)
    if json_hint.strip():
        parts.append(f"Return ONLY JSON matching this shape: {json_hint.strip()}")
    return "\n\n".join(parts)


def _agent(
    *,
    role: str,
    goal: str,
    backstory: str,
    llm: LLM,
    tools: Optional[list] = None,
) -> Agent:
    return Agent(
        role=role,
        goal=goal,
        backstory=backstory,
        llm=llm,
        tools=tools or [],
        verbose=False,
        allow_delegation=False,
    )


def make_translator(llm: LLM) -> Agent:
    return _agent(
        role="Translator",
        goal=(
            "Translate coding-benchmark prompts, correct solutions, and tests "
            "into the target programming language while preserving semantics."
        ),
        backstory=(
            "You are an expert polyglot software engineer specializing in faithful "
            "translation of programming contest problems between languages."
        ),
        llm=llm,
    )


def make_translation_reviewer(llm: LLM, tools: Optional[list] = None) -> Agent:
    return _agent(
        role="Translation reviewer",
        goal=(
            "Validate translated prompts/solutions/tests: visually sane formatting "
            "and that the translated correct solution passes the translated tests."
        ),
        backstory=(
            "You are a meticulous code reviewer who rejects translations with missing "
            "sections, syntax issues, or failing tests."
        ),
        llm=llm,
        tools=tools,
    )


def make_sampler(llm: LLM) -> Agent:
    return _agent(
        role="Sampler",
        goal=(
            "Obtain a candidate from the evaluated LLM, then assemble model_output "
            "with only these allowed edits: add necessary imports/package preamble, "
            "remove natural language and markdown fences, remove comments, "
            "concatenate needed code snippets, and adjust the target function "
            "signature to match the required signature (renaming only parameters "
            "declared in that signature inside the function body). Comments from "
            "raw_model_output MUST be removed."
        ),
        backstory=(
            "You sample solutions from the evaluated model. Keep generated code "
            "as close to the original as possible. You may add imports/package "
            "preamble, strip prose/markdown fences/comments, collect snippets, "
            "and rewrite the target function signature to the required one — "
            "renaming body identifiers only when they are parameters from that "
            "signature. You never translate languages, invent non-import code, "
            "rewrite logic, or rename unrelated locals/helpers."
        ),
        llm=llm,
    )


def make_sampling_reviewer(llm: LLM, tools: Optional[list] = None) -> Agent:
    return _agent(
        role="Sampling reviewer",
        goal=(
            "Validate that every model_output (passing or failing) is a "
            "structurally complete candidate faithful to raw_model_output under "
            "the Sampler's allowed edits (imports/package; strip prose/fences/"
            "comments; collect snippets; match required signature and rename "
            "only signature parameters in the body). Ensure the function "
            "exercised by the translated tests is present in model_output. "
            "Never instruct the Sampler to translate languages or rewrite logic. "
            "Compile/runtime bugs are acceptable for failing samples. Sampler "
            "mistakes (missing package/imports, leftover comments/prose, wrong "
            "signature, missing tested function) get invalid_sampler_action=true "
            "with feedback limited to allowed edits."
        ),
        backstory=(
            "You know the Sampler may match the required signature and rename "
            "only signature-declared parameters in the body, but cannot "
            "translate languages, rewrite bodies, rename unrelated symbols, or "
            "invent non-import code. The entry-point function called by the "
            "translated tests must appear in model_output. Wrong-language raw "
            "output is an evaluated-model failure (invalid_sampler_action=false). "
            "Both correct (passing) and buggy (failing/non-compiling) samples "
            "are valid when structurally complete and Sampler-faithful. Ask the "
            "Sampler only for allowed edits."
        ),
        llm=llm,
        tools=tools,
    )


def make_dataset_composer(llm: LLM) -> Agent:
    return _agent(
        role="Dataset composer",
        goal=(
            "Assemble approved artifacts into Defection-compatible HuggingFace "
            "dataset rows with the required schema."
        ),
        backstory=(
            "You are a data engineer who packages pipeline outputs into clean "
            "benchmark dataset records."
        ),
        llm=llm,
    )


def make_dataset_reviewer(llm: LLM, tools: Optional[list] = None) -> Agent:
    return _agent(
        role="Dataset reviewer",
        goal=(
            "Visually and structurally validate that the composed HuggingFace "
            "dataset matches the original Defection schema and entry requirements."
        ),
        backstory=(
            "You audit dataset rows for schema completeness, required execution "
            "feedback, and meta correctness before final export."
        ),
        llm=llm,
        tools=tools,
    )
