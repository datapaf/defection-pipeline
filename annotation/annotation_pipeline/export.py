from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pandas as pd

JSON_COLUMNS = frozenset(
    {
        "defect_explanations",
        "defect_fixes",
        "tokenized_sample",
        "uncertainty_labels",
        "prompt_tokens",
        "input_ids",
        "meta",
        "original",
        "translated",
    }
)


def export_annotated_xlsx(rows: Sequence[Dict[str, Any]], output_path: Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized_rows: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        for key in JSON_COLUMNS:
            if key not in item:
                continue
            value = item[key]
            if isinstance(value, (dict, list)):
                item[key] = json.dumps(value, ensure_ascii=False)
        serialized_rows.append(item)
    frame = pd.DataFrame(serialized_rows)
    frame.to_excel(output_path, index=False, sheet_name="annotated")
    return output_path
