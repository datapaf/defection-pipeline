from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_from_disk


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/runs/dsc_go_v10"
V9_OUTCOMES = ROOT / "artifacts/runs/dsc_go_v9.task_outcomes.jsonl"
OUT_JSON = ROOT / "analysis/dsc_go_v10_full_analysis.json"
OUT_MD = ROOT / "analysis/dsc_go_v10_full_analysis.md"
OUT_MISSING = ROOT / "analysis/dsc_go_v10_missing_tasks.csv"
OUT_FALSE_POSITIVE = ROOT / "analysis/dsc_go_v10_aggregate_pass_differential_fail.csv"


def pct(part: int, whole: int) -> float:
    return round(100 * part / whole, 2) if whole else 0.0


def latest_events(path: Path) -> dict[tuple[str, str, str], dict]:
    result = {}
    if not path.is_file():
        return result
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                item = json.loads(line)
                result[(str(item["dataset"]), str(item["task_id"]), str(item["model"]))] = item
    return result


def failure_category(case: dict) -> str:
    code = str(case.get("reason_code") or "")
    error = str(case.get("error") or "").lower()
    if not code and not error:
        return "SEMANTIC_VALUE_OR_MUTATION_MISMATCH"
    if code == "GO_CASE_PROCESS_ERROR":
        return "CANDIDATE_PROCESS_ERROR"
    if code == "GO_CASE_TIMEOUT":
        return "CANDIDATE_TIMEOUT"
    if code == "GO_CASE_TIMEOUT_CIRCUIT_BREAKER":
        return "CANDIDATE_TIMEOUT_CIRCUIT_BREAKER"
    if code == "GO_DIFFERENTIAL_EXECUTION_ERROR":
        return "CANDIDATE_COMPILE_OR_SIGNATURE_ERROR"
    return code or "CANDIDATE_RUNTIME_ERROR"


def main() -> None:
    rows = [dict(row) for row in load_from_disk(str(RUN))]
    current = latest_events(RUN.with_suffix(".task_outcomes.jsonl"))
    prior = latest_events(V9_OUTCOMES)
    task_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    aggregate = Counter()
    differential = Counter()
    final = Counter()
    cross = Counter()
    by_dataset = Counter()
    duplicates = 0
    main_redeclared = 0

    false_positive_rows = []
    false_positive_categories = Counter()
    false_positive_origins = Counter()
    source_backed = 0
    synthesized_only = 0

    for row in rows:
        key = (str(row["dataset"]), str(row["task_id"]))
        task_rows[key].append(row)
        agg = str(row["model_output_execution_status"])
        diff = str(row["differential_execution_status"])
        fin = str(row["final_correctness_status"])
        aggregate[agg] += 1
        differential[diff] += 1
        final[fin] += 1
        cross[(agg, diff, fin)] += 1
        by_dataset[key[0]] += 1
        duplicates += bool((row.get("solution_identity") or {}).get("is_normalized_duplicate"))
        main_redeclared += any(
            "main redeclared in this block" in str(case.get("error") or "").lower()
            for case in row.get("differential_test_results") or []
        )

        if agg == "pass" and diff == "fail":
            failures = [case for case in row["differential_test_results"] if case.get("status") != "pass"]
            categories = sorted({failure_category(case) for case in failures})
            origins = sorted({str(case.get("origin") or "unknown") for case in failures})
            for category in categories:
                false_positive_categories[category] += 1
            for origin in origins:
                false_positive_origins[origin] += 1
            backed = any(origin in {"original", "evalplus_base", "evalplus_plus"} for origin in origins)
            source_backed += backed
            synthesized_only += not backed
            false_positive_rows.append({
                "idx": row["idx"], "dataset": key[0], "task_id": key[1],
                "categories": "|".join(categories), "failed_origins": "|".join(origins),
                "source_backed_failure": backed,
                "failed_cases": len(failures), "total_cases": len(row["differential_test_results"]),
            })

    profiles = Counter()
    for items in task_rows.values():
        statuses = [str(row["final_correctness_status"]) for row in items]
        profiles[
            "all_pass" if all(x == "pass" for x in statuses)
            else "no_pass" if all(x != "pass" for x in statuses)
            else "mixed"
        ] += 1

    missing_rows = []
    current_statuses = Counter()
    current_reasons = Counter()
    for key, event in sorted(current.items()):
        status = str(event.get("status") or "")
        current_statuses[status] += 1
        if event.get("reason_code"):
            current_reasons[str(event["reason_code"])] += 1
        if (key[0], key[1]) not in task_rows:
            old = prior.get(key, {})
            missing_rows.append({
                "dataset": key[0], "task_id": key[1], "model": key[2],
                "v9_reason_code": old.get("reason_code", ""),
                "v10_status": status, "v10_reason_code": event.get("reason_code", ""),
                "v10_reason": event.get("reason", ""),
            })

    recovered_by_v9_reason = Counter()
    recovered_tasks = []
    v9_missing = {
        key: event for key, event in prior.items()
        if str(event.get("status")) not in {"complete", "checkpoint_complete", "partial_samples"}
    }
    for key, event in v9_missing.items():
        if (key[0], key[1]) in task_rows:
            reason = str(event.get("reason_code") or "UNKNOWN")
            recovered_by_v9_reason[reason] += 1
            recovered_tasks.append(f"{key[0]}/{key[1]}")

    new_rows = [row for row in rows if int(row["idx"]) >= 2255]
    new_final = Counter(str(row["final_correctness_status"]) for row in new_rows)
    new_cross = Counter(
        (str(row["model_output_execution_status"]), str(row["differential_execution_status"]))
        for row in new_rows
    )

    report = {
        "rows": len(rows),
        "expected_rows": 2815,
        "completeness_percent": pct(len(rows), 2815),
        "stored_tasks": len(task_rows),
        "expected_tasks": 563,
        "missing_tasks": len(missing_rows),
        "rows_by_dataset": dict(by_dataset),
        "aggregate_execution": dict(aggregate),
        "differential_execution": dict(differential),
        "final_correctness": dict(final),
        "final_correctness_percent": {key: pct(value, len(rows)) for key, value in final.items()},
        "cross": {" | ".join(key): value for key, value in cross.items()},
        "task_profiles": dict(profiles),
        "normalized_duplicates": duplicates,
        "main_redeclared_rows": main_redeclared,
        "recovery": {
            "v9_missing_tasks": len(v9_missing),
            "recovered_tasks": len(recovered_tasks),
            "recovered_by_v9_reason": dict(recovered_by_v9_reason),
            "recovered_task_ids": sorted(recovered_tasks),
            "new_rows": len(new_rows),
            "new_final": dict(new_final),
            "new_aggregate_vs_differential": {" | ".join(key): value for key, value in new_cross.items()},
        },
        "latest_task_events": dict(current_statuses),
        "latest_missing_reason_codes": dict(current_reasons),
        "aggregate_pass_differential_fail": {
            "rows": len(false_positive_rows),
            "tasks": len({(row["dataset"], row["task_id"]) for row in false_positive_rows}),
            "source_backed_rows": source_backed,
            "synthesized_only_rows": synthesized_only,
            "row_categories": dict(false_positive_categories),
            "row_failed_origins": dict(false_positive_origins),
        },
        "methodology_warnings": ["TRANSLATOR_AND_REVIEWER_USE_SAME_MODEL"],
    }
    OUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for path, values in ((OUT_MISSING, missing_rows), (OUT_FALSE_POSITIVE, false_positive_rows)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(values[0]) if values else [])
            if values:
                writer.writeheader()
                writer.writerows(values)

    md = f"""# Полный анализ dsc_go_v10

## Итог

- Сохранено **{len(rows)} / 2815 строк ({pct(len(rows), 2815)}%)**.
- Представлено **{len(task_rows)} / 563 задач**; отсутствует **{len(missing_rows)}**.
- Итоговые метки: **pass {final['pass']} ({pct(final['pass'], len(rows))}%)**, **fail {final['fail']} ({pct(final['fail'], len(rows))}%)**, **timeout {final['timeout']} ({pct(final['timeout'], len(rows))}%)**.
- `main redeclared`: **{main_redeclared}** строк.
- Токенизационного поля в v10 нет.

## Восстановление

- Из 112 отсутствовавших в v9 задач восстановлено **{len(recovered_tasks)}**.
- Добавлено **{len(new_rows)}** решений: pass **{new_final['pass']}**, fail **{new_final['fail']}**, timeout **{new_final['timeout']}**.
- Осталось **{len(missing_rows)}** задач: `NO_VERIFIED_DIFFERENTIAL_CASES` **{current_reasons['NO_VERIFIED_DIFFERENTIAL_CASES']}**, `TRANSLATION_NOT_APPROVED` **{current_reasons['TRANSLATION_NOT_APPROVED']}**, `UNHANDLED_TASK_ERROR` **{current_reasons['UNHANDLED_TASK_ERROR']}**.

## Ложноположительные обычных Go-тестов

- `aggregate pass → differential fail`: **{len(false_positive_rows)} решений в {len({(row['dataset'], row['task_id']) for row in false_positive_rows})} задачах**.
- Ошибка подтверждается original/EvalPlus-входами у **{source_backed}** решений.
- Только синтетическими mutation/boundary/fuzz-входами — **{synthesized_only}** решений.

Эти строки нельзя автоматически считать ошибками инфраструктуры: differential cases сначала были подтверждены одинаковым поведением Python-эталона и Go-эталона. Для публикации наиболее надёжное отрицательное подмножество — строки с source-backed failure. Синтетические случаи следует хранить с происхождением и при необходимости анализировать отдельно.

## Ограничения

- Translator и reviewer используют одну модель `gpt-oss-120b`, потому что независимая модель недоступна.
- 70 задач по-прежнему отсутствуют; поэтому это качественно более строгий, но не полный датасет.
- `humaneval/95` выявила последний инфраструктурный случай со смешанными ключами словаря; код исправлен, но сама задача ещё не была повторно запущена после исправления.

## Файлы

- JSON: `analysis/dsc_go_v10_full_analysis.json`.
- Отсутствующие задачи: `analysis/dsc_go_v10_missing_tasks.csv`.
- `aggregate pass → differential fail`: `analysis/dsc_go_v10_aggregate_pass_differential_fail.csv`.
"""
    OUT_MD.write_text(md, encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
