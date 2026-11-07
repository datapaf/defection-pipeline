from __future__ import annotations

"""CrewAI tool wrappers for Docker execution and dataset checks."""

from typing import Optional, Type

from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:  # pragma: no cover
    from langchain.tools import BaseTool  # type: ignore


class RunTestsInput(BaseModel):
    code: str = Field(..., description="Candidate or reference solution source code")
    language: str = Field(..., description="Programming language of the code")
    tests: str = Field(..., description="Test source code for the target language")
    test_kind: str = Field(
        default="script",
        description="Test kind: humaneval | mbpp_assert | script | external_command",
    )
    entry_point: Optional[str] = Field(
        default=None, description="HumanEval entry point / function name"
    )
    dataset: str = Field(default="unknown")
    task_id: str = Field(default="0")


class RunTestsInDockerTool(BaseTool):
    """Run solution + tests inside the configured Docker/local sandbox."""

    name: str = "run_tests_in_docker"
    description: str = (
        "Execute a candidate solution against translated tests in an isolated "
        "Docker container (or local backend). Returns status and execution feedback."
    )
    args_schema: Type[BaseModel] = RunTestsInput
    execution_runner: object = None

    def _run(
        self,
        code: str,
        language: str,
        tests: str,
        test_kind: str = "script",
        entry_point: Optional[str] = None,
        dataset: str = "unknown",
        task_id: str = "0",
    ) -> str:
        from defection_agents.data import TaskInstance, TestSpec
        from defection_agents.execution import ExecutionRunner

        runner: ExecutionRunner = self.execution_runner  # type: ignore[assignment]
        if runner is None:
            return "error: execution_runner is not configured"

        kind = test_kind if test_kind in {"humaneval", "mbpp_assert", "script", "external_command"} else "script"
        task = TaskInstance(
            dataset=dataset,
            task_id=str(task_id),
            prompt="",
            question="",
            answer="",
            language=language,
            entry_point=entry_point,
            canonical_solutions=[],
            tests=TestSpec(kind=kind, content=tests or ""),
            meta={},
        )
        result = runner.run(task, code)
        return (
            f"status={result.status}\n"
            f"feedback:\n{result.feedback()}"
        )


class ValidateSchemaInput(BaseModel):
    rows_json: str = Field(..., description="JSON list of dataset rows to validate")


class ValidateDatasetSchemaTool(BaseTool):
    name: str = "validate_dataset_schema"
    description: str = (
        "Validate that dataset rows follow the Defection HuggingFace schema "
        "(idx, model, dataset, task_id, meta, model_output, raw_model_output, "
        "closest_gt, model_output_execution, closest_gt_execution, "
        "all_tries_correct, hallucinated, target_language, source_language, original, "
        "translated, translation_review_feedback, sampling_review_feedback). "
        "original and translated are dicts with prompt, solution, and tests."
    )
    args_schema: Type[BaseModel] = ValidateSchemaInput

    def _run(self, rows_json: str) -> str:
        import json

        from defection_agents.storage import validate_dataset_rows
        from defection_agents.utils import parse_json_blob

        try:
            parsed = json.loads(rows_json)
        except json.JSONDecodeError:
            blob = parse_json_blob(rows_json)
            parsed = blob.get("rows", blob)
        if isinstance(parsed, dict) and "rows" in parsed:
            rows = parsed["rows"]
        else:
            rows = parsed
        if not isinstance(rows, list):
            return "error: expected a JSON list of rows"
        issues = validate_dataset_rows(rows)
        if not issues:
            return "approved: schema and required fields look correct"
        return "rejected:\n- " + "\n- ".join(issues)
