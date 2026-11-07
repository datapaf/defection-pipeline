from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from .config import DatasetConfig
from .data import TaskInstance


@dataclass
class PromptPayload:
    mode: str
    content: Union[str, List[Dict[str, str]]]


class PromptBuilder:
    def __init__(self, dataset_config: DatasetConfig, repo_root: Path):
        self.dataset_config = dataset_config
        self.repo_root = repo_root
        self.prompt_cfg = dataset_config.prompt
        self.few_shot = None
        if self.prompt_cfg.few_shot_path:
            few_shot_path = (repo_root / self.prompt_cfg.few_shot_path).expanduser()
            if not few_shot_path.exists():
                raise FileNotFoundError(f"few-shot file {few_shot_path} missing")
            self.few_shot = few_shot_path.read_text(encoding="utf-8").strip()

    def build(self, task: TaskInstance) -> PromptPayload:
        meta = dict(task.meta or {})
        prompt_text = task.prompt.strip()

        # Resolve the target function signature for prompts that ask the model
        # to implement a function (not continue a preamble).
        meta["fn_signature"] = _resolve_fn_signature(
            language=task.language,
            prompt_text=prompt_text,
            start_code=meta.get("start_code"),
            entry_point=task.entry_point,
            fn_def=meta.get("fn_def"),
        )

        # Legacy continuation mode: if the suffix still injects start_code,
        # strip FUNCTION SIGNATURE from the prompt body to avoid duplication.
        if self.prompt_cfg.suffix and "{meta[start_code]}" in self.prompt_cfg.suffix:
            signature = _extract_function_signature_section(prompt_text)
            if signature and not (meta.get("start_code") or "").strip():
                meta["start_code"] = signature.rstrip() + "\n"
            if "FUNCTION SIGNATURE" in prompt_text:
                lines = prompt_text.splitlines()
                for i, line in enumerate(lines):
                    if line.strip() == "FUNCTION SIGNATURE":
                        prompt_text = "\n".join(lines[:i]).strip()
                        break
        elif self.prompt_cfg.suffix and "{meta[fn_signature]}" in self.prompt_cfg.suffix:
            # Signature is provided explicitly in the suffix; drop the section
            # from the task body so it is not repeated.
            if "FUNCTION SIGNATURE" in prompt_text:
                lines = prompt_text.splitlines()
                for i, line in enumerate(lines):
                    if line.strip() == "FUNCTION SIGNATURE":
                        prompt_text = "\n".join(lines[:i]).strip()
                        break

        context = {
            "dataset": task.dataset,
            "task_id": task.task_id,
            "question": task.question,
            "prompt": task.prompt,
            "language": task.language,
            "meta": meta,
        }
        segments: List[str] = []
        if self.prompt_cfg.prefix:
            segments.append(self.prompt_cfg.prefix.format(**context))
        if self.few_shot:
            segments.append(self.few_shot)
        segments.append(prompt_text)
        if self.prompt_cfg.suffix:
            segments.append(self.prompt_cfg.suffix.format(**context))
        payload = "\n\n".join(segment.strip() for segment in segments if segment.strip())
        if self.prompt_cfg.mode == "chat":
            messages = []
            if self.prompt_cfg.system:
                messages.append(
                    {
                        "role": "system",
                        "content": self.prompt_cfg.system.format(**context),
                    }
                )
            messages.append({"role": "user", "content": payload})
            return PromptPayload(mode="chat", content=messages)
        return PromptPayload(mode="text", content=payload)


def _extract_function_signature_section(prompt_text: str) -> str:
    text = (prompt_text or "").strip()
    match = re.search(
        r"(?:^|\n)FUNCTION SIGNATURE\s*\n(.*?)(?=\n[A-Z][A-Z ]+\n|\Z)",
        text,
        flags=re.DOTALL,
    )
    return match.group(1).strip() if match else ""


def _resolve_fn_signature(
    *,
    language: Optional[str],
    prompt_text: str,
    start_code: Any,
    entry_point: Optional[str],
    fn_def: Any,
) -> str:
    """Best-effort target function signature for eval prompts."""
    from_section = _extract_function_signature_section(prompt_text)
    if from_section:
        return from_section.strip() + "\n"

    if isinstance(fn_def, str) and fn_def.strip():
        return fn_def.strip() + "\n"

    sc = str(start_code or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    lang = (language or "").strip().lower()
    if sc:
        if lang in {"go", "golang"}:
            match = re.search(r"(?m)^\s*func\s+.+$", sc)
            if match:
                # Include through opening brace if present in start_code.
                start = match.start()
                brace = sc.find("{", start)
                if brace >= 0:
                    return sc[start : brace + 1].rstrip() + "\n"
                return match.group(0).rstrip() + "\n"
        if lang == "python":
            match = re.search(r"(?m)^\s*(?:async\s+)?def\s+.+$", sc)
            if match:
                return match.group(0).rstrip() + "\n"
        # Fallback: last non-empty line of start_code.
        for line in reversed(sc.splitlines()):
            if line.strip():
                return line.rstrip() + "\n"

    if entry_point:
        if lang in {"go", "golang"}:
            return f"func {entry_point}(\n"
        return f"def {entry_point}(\n"
    return ""
