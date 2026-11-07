"""Defection helpers retained for dataset visualization."""

from importlib.metadata import PackageNotFoundError, version

try:  # pragma: no cover - best effort metadata
    __version__ = version("defection-agents")
except PackageNotFoundError:  # pragma: no cover - local usage without install
    __version__ = "0.0.0"
