from __future__ import annotations

from typing import Any, Dict, List, Tuple

from .tokenizer_registry import tokenize_with_offsets


def render_question(row: Dict[str, Any], tokenizer: Any) -> str:
    meta = row.get("meta") or {}
    prompt_spec = meta.get("model_output_prompt") or {}
    mode = str(prompt_spec.get("mode") or "text").strip().lower()
    content = prompt_spec.get("content")
    if mode == "chat":
        messages = content if isinstance(content, list) else []
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    if isinstance(content, str):
        return content
    return str(meta.get("text") or "")


def _count_prompt_tokens(
    offset_mapping: List[Tuple[int, int]],
    question_len: int,
) -> int:
    """Count full-input tokens whose character span lies entirely in the question."""
    count = 0
    for start, end in offset_mapping:
        if start == 0 and end == 0:
            continue  # special token, no text span
        if end <= question_len:
            count += 1
        else:
            break
    return count


def build_full_sequence_fields(
    row: Dict[str, Any],
    tokenizer: Any,
) -> Tuple[str, str, str, List[int], List[str], int]:
    question = render_question(row, tokenizer)
    reply = str(row.get("model_output") or row.get("raw_model_output") or "")
    reply = reply.replace("\r\n", "\n").replace("\r", "\n")
    full_input = question + reply
    bos_token_id = getattr(tokenizer, "bos_token_id", None)

    if bos_token_id is not None:
        encoded = tokenizer(
            full_input,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )
        input_ids = [int(bos_token_id)] + [int(x) for x in encoded["input_ids"]]
        prompt_len = 1 + _count_prompt_tokens(encoded["offset_mapping"], len(question))
    else:
        encoded = tokenizer(full_input, add_special_tokens=True)
        input_ids = [int(x) for x in encoded["input_ids"]]
        prompt_len = len(tokenizer(question, add_special_tokens=True)["input_ids"])

    prompt_tokens, _ = tokenize_with_offsets(question, tokenizer)
    if bos_token_id is not None:
        bos_text = str(getattr(tokenizer, "bos_token", "") or "<bos>")
        prompt_tokens = [bos_text] + prompt_tokens

    return question, reply, full_input, input_ids, prompt_tokens, prompt_len
