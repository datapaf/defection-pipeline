#!/usr/bin/env python
"""CLI entrypoint for the Defection augmentation pipeline.

Stages (each copies every row produced so far and tags the copy):
  fixed       -> annotated fixed samples become passing "no defect" samples
  obfuscation -> user-declared identifiers renamed to random letters
  commentary  -> comments / docstrings recovered from raw model outputs
  junk        -> one behaviour-neutral construct inserted

Usage:
  python run_augmentation.py --config configs/augmentation/dsc_d.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Defection augmentation pipeline")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to YAML config (see configs/augmentation/dsc_d.yaml)",
    )
    args = parser.parse_args(argv)

    package_root = Path(__file__).resolve().parent
    annotation_root = package_root / "annotation"
    for path in (package_root, annotation_root):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    for name in ("httpx", "httpcore", "crewai", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)

    from annotation_pipeline.augmentation.config import load_config
    from annotation_pipeline.augmentation.pipeline import run_augmentation

    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = (package_root / config_path).resolve()
    config = load_config(config_path)
    output = run_augmentation(config, repo_root=package_root)
    logging.getLogger("run_augmentation").info("augmented dataset written to %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
