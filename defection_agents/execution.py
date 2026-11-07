from __future__ import annotations

import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from .data import TaskInstance
from .sandbox import (
    DEFAULT_DOCKER_IMAGE,
    CommandRunner,
    create_command_runner,
    shell_command_for_platform,
)


@dataclass
class ExecutionResult:
    status: str
    stdout: str
    stderr: str
    command: Optional[List[str]] = None

    def feedback(self) -> str:
        parts = []
        if self.stderr.strip():
            parts.append(self.stderr.strip())
        if self.stdout.strip():
            parts.append(self.stdout.strip())
        if not parts:
            parts.append(self.status)
        return "\n\n".join(parts)


def _python_test_epilogue(entry_point: Optional[str]) -> str:
    """Call tests that were defined but not executed.

    Python translations often wrap asserts in ``test_*`` or ``check(candidate)``
    and never invoke them. A script that only defines those functions would
    otherwise exit 0 for any candidate, including ``pass``.
    """
    return (
        "def __defection_run_defined_tests():\n"
        "    namespace = globals()\n"
        f"    entry = namespace.get({entry_point!r})\n"
        "    checker = namespace.get('check')\n"
        "    if callable(checker) and entry is not None:\n"
        "        checker(entry)\n"
        "    for _name, _fn in list(namespace.items()):\n"
        "        if _name.startswith('test_') and callable(_fn):\n"
        "            _fn()\n"
        "__defection_run_defined_tests()\n"
    )


class ExecutionRunner:
    def __init__(
        self,
        timeout_seconds: int,
        workspace: Path,
        *,
        backend: str = "local",
        docker_image: str = DEFAULT_DOCKER_IMAGE,
        docker_memory: str = "1g",
        docker_cpus: str = "1",
        docker_network: str = "none",
        project_root: Optional[Path] = None,
        command_runner: Optional[CommandRunner] = None,
    ):
        self.timeout = timeout_seconds
        self.workspace = workspace
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.backend = (backend or "local").strip().lower()
        self.project_root = (
            Path(project_root).resolve()
            if project_root
            else Path(__file__).resolve().parents[2]
        )
        self.runner = command_runner or create_command_runner(
            backend=self.backend,
            project_root=self.project_root,
            image=docker_image,
            memory=docker_memory,
            cpus=docker_cpus,
            network=docker_network,
        )

    def run(self, task: TaskInstance, code: str) -> ExecutionResult:
        if not code.strip():
            return ExecutionResult(status="empty", stdout="", stderr="empty generation")
        language = (task.language or "").strip().lower()
        if language == "python":
            return self._run_python(task, code)
        if language in {"go", "golang"}:
            return self._run_go(task, code)
        if task.tests.kind == "external_command":
            return self._run_external_command(task, code)
        return ExecutionResult(
            status="unsupported",
            stdout="",
            stderr=f"Language not supported: {task.language!r}",
        )

    def _run_python(self, task: TaskInstance, code: str) -> ExecutionResult:
        script_segments = [code.rstrip()]
        tests = task.tests
        if tests.kind == "humaneval":
            script_segments.append(tests.content.strip())
            if not task.entry_point:
                return ExecutionResult(
                    status="error",
                    stdout="",
                    stderr="missing entry point for HumanEval task",
                )
            script_segments.append(f"check({task.entry_point})")
        elif tests.kind in {"mbpp_assert", "script"}:
            if tests.content:
                script_segments.append(tests.content.strip())
            script_segments.append(_python_test_epilogue(task.entry_point))
        script = "\n\n".join(segment for segment in script_segments if segment)
        script_path = self._write_temp_file(script, suffix=".py")
        try:
            python_bin = (
                "python3" if self.backend in {"local", "host", "subprocess"} else "python"
            )
            result = self.runner.run(
                [python_bin, script_path.name],
                cwd=script_path.parent,
                timeout=self.timeout,
            )
            return self._result_from_command(result)
        finally:
            _cleanup_tree(script_path.parent)

    def _run_go(self, task: TaskInstance, code: str) -> ExecutionResult:
        test_src = (task.tests.content or "").strip()
        if not test_src:
            return ExecutionResult(
                status="error",
                stdout="",
                stderr="missing Go tests for candidate execution",
            )
        tmp_dir = Path(tempfile.mkdtemp(prefix="go_candidate_", dir=self.workspace))
        try:
            solution_src = _prepare_go_source(code, default_package="main")
            test_src = _prepare_go_source(test_src, default_package="main")
            package_name = _go_package_name(solution_src)
            test_src = _ensure_go_package(test_src, package_name)
            (tmp_dir / "go.mod").write_text(
                "module defection_candidate\n\ngo 1.22\n", encoding="utf-8"
            )
            (tmp_dir / "solution.go").write_text(solution_src, encoding="utf-8")
            (tmp_dir / "solution_test.go").write_text(test_src, encoding="utf-8")
            cache_root = self._go_cache_root()
            env = {
                "GOCACHE": str(cache_root / "build"),
                "GOPATH": str(cache_root / "path"),
                "GO111MODULE": "on",
                "GOPROXY": "off",
            }
            result = self.runner.run(
                ["go", "test", "-count=1", "."],
                cwd=tmp_dir,
                env=env,
                timeout=self.timeout,
            )
            return self._result_from_command(result)
        finally:
            _cleanup_tree(tmp_dir)

    def _go_cache_root(self) -> Path:
        """Persistent Go cache path in both the host and mounted container."""
        host_cache = self.workspace / ".go-cache"
        host_cache.mkdir(parents=True, exist_ok=True)
        if self.backend not in {"docker", "container"}:
            return host_cache
        try:
            relative = host_cache.resolve().relative_to(self.project_root)
        except ValueError:
            return Path("/tmp/defection-go-cache")
        return Path("/workspace") / relative

    def _run_external_command(self, task: TaskInstance, code: str) -> ExecutionResult:
        tests = task.tests
        if not tests.command:
            return ExecutionResult(status="error", stdout="", stderr="missing command")
        tmp_dir = Path(tempfile.mkdtemp(prefix="external_candidate_", dir=self.workspace))
        solution_name = tests.solution_filename or "solution.txt"
        test_name = tests.test_filename or "tests.txt"
        if Path(solution_name).name != solution_name or Path(test_name).name != test_name:
            _cleanup_tree(tmp_dir)
            return ExecutionResult(
                status="error", stdout="", stderr="unsafe external runtime filename"
            )
        code_path = tmp_dir / solution_name
        test_path = tmp_dir / test_name
        code_path.write_text(code, encoding="utf-8")
        test_path.write_text(tests.content or "", encoding="utf-8")
        command = tests.command.format(
            code_path=str(code_path),
            solution_path=str(code_path),
            test_path=str(test_path),
            workdir=str(tmp_dir),
            dataset=task.dataset,
            task_id=task.task_id,
        )
        env = {k: v for k, v in tests.environment.items() if v is not None}
        env.update(
            {
                "DEFECTION_CODE_PATH": str(code_path),
                "DEFECTION_SOLUTION_PATH": str(code_path),
                "DEFECTION_TEST_PATH": str(test_path),
                "DEFECTION_TASK_ID": str(task.task_id),
                "DEFECTION_DATASET": task.dataset,
            }
        )
        proc_cwd = Path(tests.workdir) if tests.workdir else tmp_dir
        if self.backend in {"docker", "container"}:
            proc_command = ["bash", "-lc", command]
        else:
            proc_command = shell_command_for_platform(
                command, project_root=self.project_root
            )
        try:
            result = self.runner.run(
                proc_command,
                cwd=proc_cwd,
                env=env,
                timeout=self.timeout,
            )
            return self._result_from_command(result)
        finally:
            _cleanup_tree(tmp_dir)

    @staticmethod
    def _result_from_command(result) -> ExecutionResult:
        if result.timed_out:
            return ExecutionResult(
                status="timeout",
                stdout=result.stdout,
                stderr=result.stderr,
                command=result.command,
            )
        status = "pass" if result.returncode == 0 else "fail"
        return ExecutionResult(
            status=status,
            stdout=result.stdout,
            stderr=result.stderr,
            command=result.command,
        )

    def _write_temp_file(self, content: str, suffix: str) -> Path:
        tmp_dir = Path(tempfile.mkdtemp(dir=self.workspace))
        tmp_path = tmp_dir / f"task-{uuid.uuid4().hex}{suffix}"
        tmp_path.write_text(content, encoding="utf-8")
        return tmp_path


_GO_PACKAGE_RE = re.compile(r"(?m)^\s*package\s+([A-Za-z_]\w*)\s*$")


def _prepare_go_source(source: str, *, default_package: str = "main") -> str:
    text = (source or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return f"package {default_package}\n"
    fenced = re.search(
        r"```(?:go|golang)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL
    )
    if fenced:
        text = fenced.group(1).strip()
    if not _GO_PACKAGE_RE.search(text):
        text = f"package {default_package}\n\n{text}"
    if not text.endswith("\n"):
        text += "\n"
    return text


def _go_package_name(source: str) -> str:
    match = _GO_PACKAGE_RE.search(source or "")
    return match.group(1) if match else "main"


def _ensure_go_package(source: str, package_name: str) -> str:
    text = source or ""
    if _GO_PACKAGE_RE.search(text):
        return _GO_PACKAGE_RE.sub(f"package {package_name}", text, count=1)
    return f"package {package_name}\n\n{text.lstrip()}"


def _cleanup_tree(path: Path) -> None:
    try:
        shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass
