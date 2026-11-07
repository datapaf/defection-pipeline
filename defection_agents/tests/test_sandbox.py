from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from defection_agents.sandbox import DockerCommandRunner


class DockerCommandRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ensure_docker_patch = patch.object(
            DockerCommandRunner, "_ensure_docker", return_value=None
        )
        self.ensure_docker_patch.start()
        self.runner = DockerCommandRunner(
            project_root=Path("/tmp/defection-project"),
            image="defection-runner:latest",
        )

    def tearDown(self) -> None:
        self.ensure_docker_patch.stop()

    @patch("defection_agents.sandbox.subprocess.run")
    def test_timeout_force_removes_container(self, mock_run) -> None:
        def side_effect(cmd, **kwargs):
            if cmd[:3] == ["docker", "version", "--format"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="24.0.0", stderr="")
            if cmd[:2] == ["docker", "run"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="container-123\n", stderr="")
            if cmd[:2] == ["docker", "wait"]:
                raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs["timeout"])
            if cmd[:2] == ["docker", "logs"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="still running\n", stderr="")
            if cmd[:2] == ["docker", "rm"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            raise AssertionError(f"unexpected command: {cmd}")

        mock_run.side_effect = side_effect

        result = self.runner.run(
            ["python", "task-example.py"],
            cwd=Path("/tmp/defection-project/artifacts/workspace/tmp123"),
            timeout=1.0,
        )

        self.assertTrue(result.timed_out)
        self.assertEqual(result.stdout, "still running\n")
        self.assertEqual(result.stderr, "docker timeout")
        rm_calls = [
            call
            for call in mock_run.call_args_list
            if call.args and call.args[0][:2] == ["docker", "rm"]
        ]
        self.assertEqual(len(rm_calls), 1)
        self.assertEqual(rm_calls[0].args[0][3], "container-123")

    @patch("defection_agents.sandbox.subprocess.run")
    def test_successful_run_removes_container_when_auto_remove_enabled(
        self, mock_run
    ) -> None:
        def side_effect(cmd, **kwargs):
            if cmd[:3] == ["docker", "version", "--format"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="24.0.0", stderr="")
            if cmd[:2] == ["docker", "run"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="container-456\n", stderr="")
            if cmd[:2] == ["docker", "wait"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="0\n", stderr="")
            if cmd[:2] == ["docker", "logs"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="ok\n", stderr="")
            if cmd[:2] == ["docker", "rm"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            raise AssertionError(f"unexpected command: {cmd}")

        mock_run.side_effect = side_effect

        result = self.runner.run(
            ["python", "task-example.py"],
            cwd=Path("/tmp/defection-project/artifacts/workspace/tmp123"),
            timeout=1.0,
        )

        self.assertFalse(result.timed_out)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "ok\n")
        rm_calls = [
            call
            for call in mock_run.call_args_list
            if call.args and call.args[0][:2] == ["docker", "rm"]
        ]
        self.assertEqual(len(rm_calls), 1)


if __name__ == "__main__":
    unittest.main()
