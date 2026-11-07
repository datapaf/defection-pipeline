#!/usr/bin/env python
"""CLI entrypoint for the Defection annotation pipeline.

Usage:
  python run_annotation.py --config configs/annotation/dsc_python.yaml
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
    os.environ.setdefault("CREWAI_TRACING_ENABLED", "false")
    os.environ.setdefault("CREWAI_DISABLE_TELEMETRY", "true")
    os.environ.setdefault("OTEL_SDK_DISABLED", "true")
    os.environ.setdefault("TELEMETRY_OPT_OUT", "true")
    os.environ.setdefault("CREWAI_TELEMETRY_OPT_OUT", "true")
    os.environ.setdefault("HF_DATASETS_DISABLE_PROGRESS_BARS", "1")


class _TqdmLogHandler(logging.Handler):
    def __init__(self, writer: Callable[[str], None]) -> None:
        super().__init__()
        self._writer = writer

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._writer(self.format(record))
        except Exception:  # pylint: disable=broad-except
            self.handleError(record)


class PipelineProgressBar:
    def __init__(self) -> None:
        tqdm.set_lock(threading.RLock())
        self._pbar = tqdm(total=0, file=_PROGRESS_FILE)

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
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root_logger.addHandler(handler)
    for name in ("httpx", "httpcore", "openai", "urllib3", "crewai", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)


def main(argv: list[str] | None = None) -> int:
    _configure_quiet_runtime()

    parser = argparse.ArgumentParser(description="Defection annotation pipeline")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config (see configs/annotation/dsc_python.yaml)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
        help=(
            "Concurrent annotation jobs (LLM calls, execution, postprocessing). "
            "Default: config value (usually 10)."
        ),
    )
    parser.add_argument(
        "--failed-only",
        action="store_true",
        help="Annotate and store only samples whose execution did not pass tests.",
    )
    parser.add_argument(
        "--force-rewrite",
        action="store_true",
        help="Ignore checkpoint and re-annotate all selected rows.",
    )
    args = parser.parse_args(argv)

    package_root = Path(__file__).resolve().parent
    annotation_root = package_root / "annotation"
    if str(package_root) not in sys.path:
        sys.path.insert(0, str(package_root))
    if str(annotation_root) not in sys.path:
        sys.path.insert(0, str(annotation_root))

    from annotation_pipeline.workflow import run_from_config, set_pipeline_reporters

    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (package_root / config_path).resolve()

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
            config_path,
            n_workers=args.n_workers,
            failed_only=args.failed_only,
            force_rewrite=args.force_rewrite,
        )
    finally:
        set_pipeline_reporters(step_writer=None, progress_callback=None)
        if output is not None:
            session.write(f"{_log_stamp()} [done] annotated dataset written to {output}")
        session.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
