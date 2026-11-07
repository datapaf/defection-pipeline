from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml
from pydantic import BaseModel, Field, field_validator


class AugmentationStagesConfig(BaseModel):
    fixed: bool = True
    obfuscation: bool = True
    commentary: bool = True
    junk: bool = True


class AugmentationConfig(BaseModel):
    input_dataset: str
    # Defaults to an ``augmented`` directory next to ``input_dataset``.
    output_dataset: Optional[str] = None
    seed: int = 0
    stages: AugmentationStagesConfig = Field(default_factory=AugmentationStagesConfig)
    # Flawed / unapproved annotations are copied through but never augmented.
    augment_flawed: bool = False
    limit: Optional[int] = None

    @field_validator("input_dataset")
    @classmethod
    def _nonempty_path(cls, value: str) -> str:
        if not str(value or "").strip():
            raise ValueError("input_dataset must be non-empty")
        return str(value).strip()

    def resolved_output(self, input_path: Path) -> Path:
        if self.output_dataset:
            return Path(self.output_dataset)
        return input_path.parent / "augmented"


def load_config(path: str | Path) -> AugmentationConfig:
    config_path = Path(path).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return AugmentationConfig.model_validate(raw)
