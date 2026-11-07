---
pretty_name: Defection GPT-OSS-120B
configs:
- config_name: go-samples
  data_files:
  - split: train
    path: go/samples/train.parquet
- config_name: d-samples
  data_files:
  - split: train
    path: d/samples/train.parquet
- config_name: python-samples
  data_files:
  - split: train
    path: python/samples/train.parquet
- config_name: racket-samples
  data_files:
  - split: train
    path: racket/samples/train.parquet
- config_name: python-annotated
  data_files:
  - split: train
    path: python/annotated/train.parquet
- config_name: racket-annotated
  data_files:
  - split: train
    path: racket/annotated/train.parquet
- config_name: go-annotated
  data_files:
  - split: train
    path: go/annotated/train.parquet
- config_name: d-annotated
  data_files:
  - split: train
    path: d/annotated/train.parquet
---

# Defection GPT-OSS-120B


<!-- task-coverage:start -->
## Task Coverage And Sample Statistics

Every published configuration contains the same **542 source tasks**: 164 HumanEval and 378 MBPP+ v0.2.0 tasks. Full task coverage does not mean successful translation.

| Language | Version | Total Tasks | Collected Tasks | Excluded Tasks | Real Samples | Pass | Fail | Timeout | Pass % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | annotated | 542 | 479 | 63 | 2392 | 1032 | 1354 | 6 | 43.14% |
| D | samples | 542 | 479 | 63 | 2392 | 1032 | 1354 | 6 | 43.14% |
| Go | annotated | 542 | 501 | 41 | 2505 | 1474 | 1030 | 1 | 58.84% |
| Go | samples | 542 | 501 | 41 | 2505 | 1474 | 1030 | 1 | 58.84% |
| Python | annotated | 542 | 542 | 0 | 2710 | 1800 | 903 | 7 | 66.42% |
| Python | samples | 542 | 542 | 0 | 2710 | 1800 | 903 | 7 | 66.42% |
| Racket | annotated | 542 | 514 | 28 | 2570 | 1518 | 1012 | 39 | 59.07% |
| Racket | samples | 542 | 514 | 28 | 2570 | 1518 | 1012 | 39 | 59.07% |

Historical labels retained in `racket/annotated/train.parquet`: `{"unverified": 1}`. These explain any difference between Real Samples and the sum of Pass/Fail/Timeout; task completion does not change their classification.

Historical labels retained in `racket/samples/train.parquet`: `{"unverified": 1}`. These explain any difference between Real Samples and the sum of Pass/Fail/Timeout; task completion does not change their classification.

### Statistics By Source Benchmark

| Language | Version | Benchmark | Total Tasks | Collected Tasks | Excluded Tasks | Real Samples | Pass | Fail | Timeout |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | annotated | humaneval | 164 | 146 | 18 | 730 | 337 | 393 | 0 |
| D | annotated | mbpp | 378 | 333 | 45 | 1662 | 695 | 961 | 6 |
| D | samples | humaneval | 164 | 146 | 18 | 730 | 337 | 393 | 0 |
| D | samples | mbpp | 378 | 333 | 45 | 1662 | 695 | 961 | 6 |
| Go | annotated | humaneval | 164 | 160 | 4 | 800 | 485 | 315 | 0 |
| Go | annotated | mbpp | 378 | 341 | 37 | 1705 | 989 | 715 | 1 |
| Go | samples | humaneval | 164 | 160 | 4 | 800 | 485 | 315 | 0 |
| Go | samples | mbpp | 378 | 341 | 37 | 1705 | 989 | 715 | 1 |
| Python | annotated | humaneval | 164 | 164 | 0 | 820 | 607 | 211 | 2 |
| Python | annotated | mbpp | 378 | 378 | 0 | 1890 | 1193 | 692 | 5 |
| Python | samples | humaneval | 164 | 164 | 0 | 820 | 607 | 211 | 2 |
| Python | samples | mbpp | 378 | 378 | 0 | 1890 | 1193 | 692 | 5 |
| Racket | annotated | humaneval | 164 | 159 | 5 | 795 | 461 | 314 | 20 |
| Racket | annotated | mbpp | 378 | 355 | 23 | 1775 | 1057 | 698 | 19 |
| Racket | samples | humaneval | 164 | 159 | 5 | 795 | 461 | 314 | 20 |
| Racket | samples | mbpp | 378 | 355 | 23 | 1775 | 1057 | 698 | 19 |

### Excluded Task Records

Each task without a real sample has exactly **one** service record, not five fabricated samples. `row_type="excluded_task"` and `excluded_from_evaluation=true` identify it. Model answers, translated references, execution/correctness labels and annotations are null. Its `original` field retains the source Python task when that column exists.

`exclusion_reason` contains a confirmed pipeline reason when a matching run log is available; `exclusion_stage` and `exclusion_evidence` record its stage and provenance. `NO_PUBLISHED_SAMPLES` / stage `unknown` means the exact failure could not be established; it does **not** assert a translation failure. `source_task_key` is the common task identity. `coverage_version=1` identifies this additive metadata layer.

**Evaluation and sample statistics must filter `row_type == "sample"` (equivalently, `excluded_from_evaluation == false`).** Service records are neither pass, fail, timeout nor hallucinations and do not enter denominators. The HF viewer row count includes service records; Real Samples above does not. Partial tasks with real samples are not padded to five rows.

All original sample fields and annotation payloads are unchanged. Annotated configurations repeat the corresponding samples and must not be added to sample totals. Historical audit and annotation-source hashes still describe the unchanged real-sample slice. Earlier narrative sample/task counts refer to real samples and collected tasks, not service records. `task_coverage_manifest.json` records before/after hashes and counts. Existing uncommon historical correctness labels, if any, are retained without reclassification.
<!-- task-coverage:end -->

HumanEval and updated MBPP+ solutions generated by gpt-oss-120b in Go, Racket, Python and D.

Each language has a samples configuration. Python and Racket also have annotated configurations, migrated unchanged from the previous published releases. Go and D annotations are pending correction and validation and are not included.

Translation and candidate preparation use GPT-OSS-120B. Sampling reviewers use GPT-OSS-120B for Go/Python/Racket and Gemma-4-31B-it for D. Annotation producers use GPT-OSS-120B and reviewers use Gemma-4-31B-it. Execution checks use Docker.

The main and gpt-oss-120b branches contain the same migration snapshot. release_manifest.json records the row counts and SHA256 checksums of the data files.

## Go And D Defect Annotations

| Language | Real Samples | Approved | Not Approved | Flawed |
| --- | ---: | ---: | ---: | ---: |
| Go | 2505 | 2396 | 109 | 10 |
| D | 2392 | 2283 | 109 | 1 |

Go and D annotations were produced/reviewed with `gpt-oss-120b` / `google/gemma-4-31B-it`. Explanation generation was disabled; `defect_explanations` is empty. Compatible legacy approvals were reused only after exact-context validation, fresh repair execution for negative samples, and token-label regeneration with the pinned GPT-OSS tokenizer.

Each configuration contains all 542 source tasks, including excluded-task service records. Source code, tests, duplicate flags, original numeric indices and correctness labels are unchanged. `annotation_source_id` is the unique annotation/checkpoint identity: historical `idx` values are not unique.

**Reliable annotation selection: `row_type == "sample"`, `annotation_approved == true`, and `flawed != true`.** Non-approved rows are retained with quality flags. Flawed is a subset of Not Approved. Annotation approval is not a solution pass label; originally passing samples have no defect spans. Model approvals and passing saved repair tests do not prove behavior on every possible input.

The existing Python/Racket annotations and all four original samples files were left unchanged. No console logs, per-attempt audit logs or Excel files are included in this release.
