#!/usr/bin/env python
"""CLI entrypoint for the CrewAI Defection multi-agent sampling pipeline.

Recommended environment:
  conda activate agentic-defection
  python run_sampling.py --config configs/sampling/dsc_python.yaml
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Callable, TextIO

from tqdm import tqdm

_PROGRESS_FILE = sys.stderr


def _configure_quiet_runtime() -> None:
    """Disable CrewAI / OpenTelemetry noise before those packages import."""
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    os.environ.setdefault("TELEMETRY_OPT_OUT", "true")
    os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")


class _SuppressApiUsageFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "OpenAI API usage" not in record.getMessage()


class _TqdmLogHandler(logging.Handler):
    """Route logging records through tqdm.write so they appear above the bar."""

    def __init__(self, writer: Callable[[str], None]) -> None:
        super().__init__()
        self._writer = writer

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._writer(self.format(record))
        except Exception:  # pylint: disable=broad-except
            self.handleError(record)


class PipelineProgressBar:
    """Standard tqdm bar; logs print above via tqdm.write."""

    def __init__(self) -> None:
        tqdm.set_lock(threading.RLock())
        self._pbar = tqdm(
            total=0,
            file=_PROGRESS_FILE,
        )

    def write_step(self, line: str) -> None:
        self._pbar.write(line, file=_PROGRESS_FILE)

    def update(self, completed: int, total: int) -> None:
        if self._pbar.total != total:
            self._pbar.reset(total=total)
        delta = completed - self._pbar.n
        if delta > 0:
            self._pbar.update(delta)
        elif delta < 0:
            self._pbar.n = completed
            self._pbar.refresh()

    def close(self) -> None:
        self._pbar.close()


class PipelineLogSession:
    """Mirror pipeline log lines to the console and a .txt file under artifacts/logs."""

    def __init__(self, log_path: Path) -> None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log_path = log_path
        self._file: TextIO = log_path.open("w", encoding="utf-8", buffering=1)
        self._lock = threading.RLock()
        self.progress = PipelineProgressBar()

    def write(self, line: str) -> None:
        with self._lock:
            self.progress.write_step(line)
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            self.progress.close()
            self._file.close()


def _log_stamp() -> str:
    now = datetime.now()
    return f"[{now:%Y-%m-%d %H:%M:%S},{now.microsecond // 1000:03d}]"


def _pipeline_log_path(*, package_root: Path, config_path: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return package_root / "artifacts" / "logs" / f"{config_path.stem}-{stamp}.txt"


def _configure_logging(*, level: str, writer: Callable[[str], None]) -> None:
    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(getattr(logging, level))
    handler = _TqdmLogHandler(writer)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    usage_filter = _SuppressApiUsageFilter()
    handler.addFilter(usage_filter)
    root_logger.addFilter(usage_filter)
    root_logger.addHandler(handler)
    for name in (
        "opentelemetry",
        "httpx",
        "httpcore",
        "openai",
        "urllib3",
        "crewai",
        "crewai_core",
        "litellm",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)


def main(argv: list[str] | None = None) -> int:
    _configure_quiet_runtime()

    parser = argparse.ArgumentParser(description="CrewAI Defection multi-agent pipeline")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config (see configs/sampling/)",
    )
    parser.add_argument(
        "--enforce_translation",
        action="store_true",
        help=(
            "Force re-translation even when a cache entry exists "
            "(still writes updated results to the translation cache)"
        ),
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--k-samples",
        type=int,
        default=None,
        help="Number of sampled solutions to store per task (default: config value, usually 10).",
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help=(
            "Concurrent sample jobs (generate, postprocess, execute). "
            "Default: min(k_samples, 10)."
        ),
    )
    parser.add_argument(
        "--hallucinations-only",
        action="store_true",
        help="Store only samples whose execution does not pass tests.",
    )
    parser.add_argument(
        "--save_audit_logs",
        action="store_true",
        help=(
            "Embed detailed translation/sampling audit payloads in dataset rows. "
            "By default rows keep only compact validation summaries."
        ),
    )
    parser.add_argument(
        "--task",
        action="append",
        default=None,
        help="Process only dataset/task_id (repeatable); checkpoint rows are preserved.",
    )
    args = parser.parse_args(argv)

    package_root = Path(__file__).resolve().parent
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))

    from defection_agents.crew import run_from_config
    from defection_agents.crew.workflow import set_pipeline_reporters

    config_path = Path(args.config).expanduser()
    log_path = _pipeline_log_path(package_root=package_root, config_path=config_path)
    session = PipelineLogSession(log_path)
    _configure_logging(level=args.log_level, writer=session.write)
    set_pipeline_reporters(
        step_writer=session.write,
        progress_callback=session.progress.update,
    )
    session.write(f"{_log_stamp()} log file: {log_path}")

    output = None
    try:
        output = run_from_config(
            args.config,
            enforce_translation=args.enforce_translation,
            k_samples=args.k_samples,
            n_workers=args.n_workers,
            hallucinations_only=args.hallucinations_only,
            save_audit_logs=args.save_audit_logs,
            task_filter=args.task,
        )
    finally:
        set_pipeline_reporters(step_writer=None, progress_callback=None)
        if output is not None:
            session.write(f"{_log_stamp()} [done] dataset written to {output}")
        session.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
