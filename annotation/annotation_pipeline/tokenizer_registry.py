from __future__ import annotations

import threading
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Tuple

from transformers import AutoTokenizer

# Defection eval model name -> HuggingFace tokenizer id.
MODEL_TOKENIZER_MAP: Dict[str, str] = {
    "gpt-oss-20b": "openai/gpt-oss-20b",
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "deepseek-coder-1.3b": "deepseek-ai/deepseek-coder-1.3b-instruct",
    "deepseek-coder-6.7b": "deepseek-ai/deepseek-coder-6.7b-instruct",
    "deepseek-coder-33b": "deepseek-ai/deepseek-coder-33b-instruct",
    "codellama-7b": "codellama/CodeLlama-7b-Instruct-hf",
    "codellama-13b": "codellama/CodeLlama-13b-Instruct-hf",
    "starcoder2-3b": "bigcode/starcoder2-3b",
    "starcoder2-7b": "bigcode/starcoder2-7b",
    "starcoder2-15b": "bigcode/starcoder2-15b",
    "qwen/qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3.5:2b": "Qwen/Qwen3.5-2B",
}

_LOAD_LOCK = threading.Lock()


def resolve_tokenizer_id(model_name: str) -> str:
    key = (model_name or "").strip().lower()
    if key in MODEL_TOKENIZER_MAP:
        return MODEL_TOKENIZER_MAP[key]
    if key.endswith("-instruct"):
        return key
    # Best-effort: allow direct HF ids in the model column.
    if "/" in key:
        return model_name.strip()
    raise KeyError(
        f"No tokenizer mapping for model={model_name!r}. "
        f"Add it to MODEL_TOKENIZER_MAP in tokenizer_registry.py"
    )


@lru_cache(maxsize=8)
def _load_tokenizer(tokenizer_id: str) -> Any:
    return AutoTokenizer.from_pretrained(tokenizer_id, trust_remote_code=True)


def get_tokenizer(model_name: str) -> Any:
    tokenizer_id = resolve_tokenizer_id(model_name)
    with _LOAD_LOCK:
        return _load_tokenizer(tokenizer_id)


def warm_tokenizers(model_names: Iterable[str]) -> None:
    """Preload tokenizers sequentially before parallel annotation workers start."""
    seen: set[str] = set()
    for model_name in model_names:
        key = (model_name or "").strip()
        if not key or key in seen:
            continue
        seen.add(key)
        get_tokenizer(key)


def tokenize_with_offsets(text: str, tokenizer: Any) -> Tuple[List[str], List[Tuple[int, int]]]:
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    offsets = encoded["offset_mapping"]
    tokens: List[str] = []
    spans: List[Tuple[int, int]] = []
    for start, end in offsets:
        if start == 0 and end == 0:
            continue
        tokens.append(text[start:end])
        spans.append((start, end))
    return tokens, spans
