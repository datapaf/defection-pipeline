from __future__ import annotations

import logging
import os
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

LOGGER = logging.getLogger(__name__)

DEFAULT_DOCKER_IMAGE = "defection-runner:latest"


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    command: Optional[List[str]] = None


class CommandRunner:
    def run(
        self,
        command: Sequence[str],
        *,
        cwd: Path | str,
        env: Optional[Mapping[str, str]] = None,
        timeout: float = 120.0,
    ) -> CommandResult:
        raise NotImplementedError


class LocalCommandRunner(CommandRunner):
    def run(
        self,
        command: Sequence[str],
        *,
        cwd: Path | str,
        env: Optional[Mapping[str, str]] = None,
        timeout: float = 120.0,
    ) -> CommandResult:
        cmd = [str(part) for part in command]
        merged_env = {**os.environ, **(dict(env) if env else {})}
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                capture_output=True,
                text=True,
                timeout=timeout,
                env=merged_env,
            )
            return CommandResult(
                returncode=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                timed_out=False,
                command=cmd,
            )
        except subprocess.TimeoutExpired as exc:
            return CommandResult(
                returncode=-1,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "timeout",
                timed_out=True,
                command=cmd,
            )


class DockerCommandRunner(CommandRunner):
    def __init__(
        self,
        *,
        image: str = DEFAULT_DOCKER_IMAGE,
        project_root: Path,
        memory: str = "1g",
        cpus: str = "1",
        network: str = "none",
        auto_remove: bool = True,
    ):
        self.image = image
        self.project_root = Path(project_root).resolve()
        self.memory = memory
        self.cpus = cpus
        self.network = network
        self.auto_remove = auto_remove
        self._ensure_docker()

    def _ensure_docker(self) -> None:
        try:
            probe = subprocess.run(
                ["docker", "version", "--format", "{{.Server.Version}}"],
                capture_output=True,
                text=True,
                timeout=30,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Docker CLI not found. Install Docker or set execution.backend: local."
            ) from exc
        if probe.returncode != 0:
            raise RuntimeError(
                f"Docker daemon not reachable: {probe.stderr.strip()!r}"
            )

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: Path | str,
        env: Optional[Mapping[str, str]] = None,
        timeout: float = 120.0,
    ) -> CommandResult:
        host_cwd = Path(cwd).resolve()
        guest_project = "/workspace"
        guest_cwd = self._map_to_guest(host_cwd, guest_project)
        container_name = f"defection-{uuid.uuid4().hex}"

        docker_cmd: List[str] = [
            "docker",
            "run",
            "--rm" if self.auto_remove else "",
            "--name",
            container_name,
            f"--network={self.network}",
            f"--memory={self.memory}",
            f"--cpus={self.cpus}",
            "--pids-limit=256",
            "-v",
            f"{self.project_root}:{guest_project}:rw",
        ]
        docker_cmd = [part for part in docker_cmd if part]

        if not _is_relative_to(host_cwd, self.project_root):
            guest_extra = "/work"
            docker_cmd.extend(["-v", f"{host_cwd}:{guest_extra}:rw"])
            guest_cwd = guest_extra

        for key, value in (env or {}).items():
            remapped = self._remap_text(str(value), guest_project)
            docker_cmd.extend(["-e", f"{key}={remapped}"])

        docker_cmd.extend(["-w", guest_cwd, self.image])
        guest_command = [self._remap_text(str(part), guest_project) for part in command]
        docker_cmd.extend(guest_command)

        outer_timeout = max(float(timeout) + 15.0, float(timeout) * 1.1)
        try:
            proc = subprocess.run(
                docker_cmd,
                capture_output=True,
                text=True,
                timeout=outer_timeout,
            )
            return CommandResult(
                returncode=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                timed_out=False,
                command=docker_cmd,
            )
        except subprocess.TimeoutExpired as exc:
            # Killing the local `docker run` client does not stop its container.
            # Always remove the explicitly named child so timed-out executions
            # cannot continue consuming CPU in the background.
            subprocess.run(
                ["docker", "rm", "-f", container_name],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return CommandResult(
                returncode=-1,
                stdout=exc.stdout or "",
                stderr=exc.stderr or "docker timeout",
                timed_out=True,
                command=docker_cmd,
            )

    def _map_to_guest(self, host_path: Path, guest_project: str) -> str:
        host_path = host_path.resolve()
        if _is_relative_to(host_path, self.project_root):
            relative = host_path.relative_to(self.project_root).as_posix()
            return f"{guest_project}/{relative}" if relative != "." else guest_project
        return host_path.as_posix()

    def _remap_text(self, value: str, guest_project: str) -> str:
        text = value
        host_root = str(self.project_root)
        host_root_posix = self.project_root.as_posix()
        replacements = [
            (host_root, guest_project),
            (host_root_posix, guest_project),
        ]
        if os.name == "nt":
            replacements.append((host_root.replace("/", "\\"), guest_project))
        for host_prefix, guest_prefix in replacements:
            if host_prefix and host_prefix in text:
                text = text.replace(host_prefix, guest_prefix)
        if os.name == "nt" and guest_project in text:
            text = text.replace("\\", "/")
        return text


def create_command_runner(
    *,
    backend: str = "local",
    project_root: Path,
    image: str = DEFAULT_DOCKER_IMAGE,
    memory: str = "1g",
    cpus: str = "1",
    network: str = "none",
) -> CommandRunner:
    normalized = (backend or "local").strip().lower()
    if normalized in {"local", "host", "subprocess"}:
        return LocalCommandRunner()
    if normalized in {"docker", "container"}:
        return DockerCommandRunner(
            image=image,
            project_root=project_root,
            memory=memory,
            cpus=cpus,
            network=network,
        )
    raise ValueError(f"Unsupported execution backend '{backend}'")


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def shell_command_for_platform(command: str, *, project_root: Path) -> List[str]:
    if os.name == "nt":
        return ["powershell", "-NoProfile", "-Command", command]
    return ["bash", "-lc", command]
