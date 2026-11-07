---
language:
- en
task_categories:
- text-generation
tags:
- defection
- code
- python
- racket
- go
- d
configs:
- config_name: python-samples
  data_files:
  - split: train
    path: python/samples/train.parquet
- config_name: racket-samples
  data_files:
  - split: train
    path: racket/samples/train.parquet
- config_name: go-samples
  data_files:
  - split: train
    path: go/samples/train.parquet
- config_name: d-samples
  data_files:
  - split: train
    path: d/samples/train.parquet
- config_name: go-annotated
  data_files:
  - split: train
    path: go/annotated/train.parquet
- config_name: d-annotated
  data_files:
  - split: train
    path: d/annotated/train.parquet
- config_name: python-annotated
  data_files:
  - split: train
    path: python/annotated/train.parquet
- config_name: racket-annotated
  data_files:
  - split: train
    path: racket/annotated/train.parquet
---
# Defection: Qwen3.5-27B-FP8

Generator: `Qwen/Qwen3.5-27B-FP8`, served through vLLM. Translation and
sample assembly use `gpt-oss-120b`; review uses `google/gemma-4-31B-it`.
Source benchmarks: 164 HumanEval and 378 MBPP+ v0.2.0 tasks.

Generation was frozen before testing: five samples per task, batches up to 32,
temperature 1.0, top-p 1.0, top-k 20, presence penalty 2.0, max_tokens 5000,
thinking disabled, per-batch seeds starting at 42. Processing used five workers.
Each task's answers used distinct batch seeds. Raw answers, algorithms and test
assertions were not modified by release revalidation. Racket entry-point exports
are added by the execution harness rather than required from the model.

<!-- qwen27-summary:start -->
## Language Dataset Statistics

Every configuration includes all **542 source tasks** (164 HumanEval and 378 MBPP+ v0.2.0). Sample counts and percentages below exclude service records for excluded tasks. Annotated copies are not additional generated samples.

| Language | Total Tasks | Tasks With Samples | Tasks Without Samples | Real Samples | Pass | Fail | Timeout | Hallucinated % | Size (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 542 | 534 | 8 | 2667 | 1616 | 1045 | 6 | 39.41% | 0.93 |
| Go | 542 | 364 | 178 | 1788 | 1128 | 652 | 8 | 36.91% | 1.24 |
| Racket | 542 | 485 | 57 | 2422 | 950 | 1450 | 22 | 60.78% | 1.20 |
| D | 542 | 426 | 116 | 2119 | 776 | 1341 | 2 | 63.38% | 1.03 |

`Hallucinated %` uses the saved `hallucinated` flag: in this release it equals `(fail + timeout) / real samples`. Excluded-task records do not enter the denominator.

## Defect Annotation Statistics

| Language | Total Tasks | Excluded Task Records | Real Samples | Approved | Not Approved | Flawed | Approved % | Size (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 542 | 8 | 2667 | 2563 | 104 | 4 | 96.10% | 2.61 |
| Go | 542 | 178 | 1788 | 1716 | 72 | 1 | 95.97% | 2.85 |
| Racket | 542 | 57 | 2422 | 2269 | 153 | 5 | 93.68% | 3.48 |
| D | 542 | 116 | 2119 | 1997 | 122 | 4 | 94.24% | 2.84 |

`Flawed` is a subset of `Not Approved`, not an additional group. Annotation approval is different from solution correctness. All four annotation configurations omit `defect_explanations`; explanation generation was disabled. For reliable annotations select `row_type == "sample"`, `annotation_approved == true`, and `flawed != true`.

### Status Of Tasks Without Samples

Each missing task is already present as one `row_type="excluded_task"` record with `excluded_from_evaluation=true`. Filter on this row type to see those tasks in the viewer. `exclusion_reason` contains the pipeline reason; `exclusion_stage` identifies the stage. For example, `TRANSLATION_NOT_APPROVED` means translation review failed, while `REQUIRED_CASE_MISMATCH` means required reference tests disagreed. Technical failures are not relabeled as translation failures. `final_correctness_status` is deliberately null on these records, exactly as for the other model releases: they are not failed model answers.
<!-- qwen27-summary:end -->

## Verification

All stored candidates and every distinct reference/test contract were replayed
in isolated, network-disabled containers with the original runtime image and
120-second timeout. Exact stored differential evidence was matched to every
sample. Passing original tests alone does not imply final correctness: final
labels also include the verified additional differential tests. For designated
MBPP functions, the official EvalPlus set-equivalence policy applies to EvalPlus
cases; those negative cohorts were checked afresh against the complete saved
suite and source/reference controls before any score correction. Inputs,
candidate code and expected assertions were not weakened. Individual corrections
carry `oracle_policy_revalidation` evidence.

Racket test helpers that were incorrectly supplied only by the reference module
were relocated into the tests using Racket's reader. Exact helper definitions,
assertion values and candidate code were preserved. Both the unchanged reference
and the candidate were rerun; any promotion additionally required the complete
saved differential suite. `test_harness_revalidation` records these changes.
One Racket task, MBPP/137, was excluded during independent auditing because
its reference adapter could not serialize a non-finite result. Its five raw
answers are retained locally, not labeled as model failures. The release
contains one excluded-task record with reason `REFERENCE_ADAPTER_REPLAY_UNAVAILABLE`.

Only `pass`, `fail` and `timeout` occur on real sample rows. Excluded task
records have null correctness fields and are not evaluated model answers.
Normalized duplicate solutions are retained with their existing flags; they
are not extra accidental copies of rows. Original samples configurations do not contain defect annotations; annotated configurations are published separately.
Per-attempt audit prompts and full execution ledgers are not included in the
Parquet files. Detailed verification remains in local audit artifacts.

<!-- task-coverage:start -->
## Task Coverage And Sample Statistics

Every published configuration contains the same **542 source tasks**: 164 HumanEval and 378 MBPP+ v0.2.0 tasks. Full task coverage does not mean successful translation.

| Language | Version | Total Tasks | Collected Tasks | Excluded Tasks | Real Samples | Pass | Fail | Timeout | Pass % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | annotated | 542 | 426 | 116 | 2119 | 776 | 1341 | 2 | 36.62% |
| D | samples | 542 | 426 | 116 | 2119 | 776 | 1341 | 2 | 36.62% |
| Go | annotated | 542 | 364 | 178 | 1788 | 1128 | 652 | 8 | 63.09% |
| Go | samples | 542 | 364 | 178 | 1788 | 1128 | 652 | 8 | 63.09% |
| Python | annotated | 542 | 534 | 8 | 2667 | 1616 | 1045 | 6 | 60.59% |
| Python | samples | 542 | 534 | 8 | 2667 | 1616 | 1045 | 6 | 60.59% |
| Racket | annotated | 542 | 485 | 57 | 2422 | 950 | 1450 | 22 | 39.22% |
| Racket | samples | 542 | 485 | 57 | 2422 | 950 | 1450 | 22 | 39.22% |

### Statistics By Source Benchmark

| Language | Version | Benchmark | Total Tasks | Collected Tasks | Excluded Tasks | Real Samples | Pass | Fail | Timeout |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | annotated | humaneval | 164 | 126 | 38 | 628 | 216 | 411 | 1 |
| D | annotated | mbpp | 378 | 300 | 78 | 1491 | 560 | 930 | 1 |
| D | samples | humaneval | 164 | 126 | 38 | 628 | 216 | 411 | 1 |
| D | samples | mbpp | 378 | 300 | 78 | 1491 | 560 | 930 | 1 |
| Go | annotated | humaneval | 164 | 152 | 12 | 746 | 483 | 262 | 1 |
| Go | annotated | mbpp | 378 | 212 | 166 | 1042 | 645 | 390 | 7 |
| Go | samples | humaneval | 164 | 152 | 12 | 746 | 483 | 262 | 1 |
| Go | samples | mbpp | 378 | 212 | 166 | 1042 | 645 | 390 | 7 |
| Python | annotated | humaneval | 164 | 163 | 1 | 814 | 568 | 245 | 1 |
| Python | annotated | mbpp | 378 | 371 | 7 | 1853 | 1048 | 800 | 5 |
| Python | samples | humaneval | 164 | 163 | 1 | 814 | 568 | 245 | 1 |
| Python | samples | mbpp | 378 | 371 | 7 | 1853 | 1048 | 800 | 5 |
| Racket | annotated | humaneval | 164 | 156 | 8 | 777 | 296 | 475 | 6 |
| Racket | annotated | mbpp | 378 | 329 | 49 | 1645 | 654 | 975 | 16 |
| Racket | samples | humaneval | 164 | 156 | 8 | 777 | 296 | 475 | 6 |
| Racket | samples | mbpp | 378 | 329 | 49 | 1645 | 654 | 975 | 16 |

### Excluded Task Records

Each task without a real sample has exactly **one** service record, not five fabricated samples. `row_type="excluded_task"` and `excluded_from_evaluation=true` identify it. Model answers, translated references, execution/correctness labels and annotations are null. Its `original` field retains the source Python task when that column exists.

`exclusion_reason` contains a confirmed pipeline reason when a matching run log is available; `exclusion_stage` and `exclusion_evidence` record its stage and provenance. `NO_PUBLISHED_SAMPLES` / stage `unknown` means the exact failure could not be established; it does **not** assert a translation failure. `source_task_key` is the common task identity. `coverage_version=1` identifies this additive metadata layer.

**Evaluation and sample statistics must filter `row_type == "sample"` (equivalently, `excluded_from_evaluation == false`).** Service records are neither pass, fail, timeout nor hallucinations and do not enter denominators. The HF viewer row count includes service records; Real Samples above does not. Partial tasks with real samples are not padded to five rows.

All original sample fields and annotation payloads are unchanged. Annotated configurations repeat the corresponding samples and must not be added to sample totals. Historical audit and annotation-source hashes still describe the unchanged real-sample slice. Earlier narrative sample/task counts refer to real samples and collected tasks, not service records. `task_coverage_manifest.json` records before/after hashes and counts. Existing uncommon historical correctness labels, if any, are retained without reclassification.
<!-- task-coverage:end -->
## Go and D Release Audit

Every stored sample was bound to its exact differential ledger and replayed with
reference controls in the original isolated runtime image. Aggregate-passing negative
samples were rechecked against their saved accepted suites, using the upstream
EvalPlus comparison policy where applicable. Promotions require a complete successful
suite; partial or unavailable rechecks never promote samples. Four D samples and
one Go sample with unavailable full-suite controls were instead confirmed negative
using fresh individual counterexamples: the source and target references agreed,
but the unchanged candidate crashed or mutated inputs incorrectly. No passing label
was assigned from a partial check. Raw model answers, candidate algorithms, test
assertions and source datasets were not rewritten. Technical task failures are
represented by excluded-task records, not invented model answers. Detailed audit
results and recheck limitations are in the language manifests.

## Go Defect Annotations

| Real Samples | Approved | Not Approved | Flawed |
| ---: | ---: | ---: | ---: |
| 1788 | 1716 | 72 | 1 |

Annotations use `gpt-oss-120b` / `google/gemma-4-31B-it` and the pinned Qwen-27B tokenizer. No explanations were generated; the empty `defect_explanations` column is omitted. All source fields and correctness labels are unchanged. All 542 tasks are present, including excluded-task records.

**Reliable annotation selection: `row_type == "sample"`, `annotation_approved == true`, and `flawed != true`.** Non-approved rows are retained with quality flags; Flawed is a subset of Not Approved. Annotation approval is not a solution pass label. Excel files and per-attempt logs are not included.

The optional Excel export failed on an illegal control character after every annotation row had been saved. The complete saved checkpoint was independently validated before this Parquet release.

## D Defect Annotations

| Real Samples | Approved | Not Approved | Flawed |
| ---: | ---: | ---: | ---: |
| 2119 | 1997 | 122 | 4 |

Annotations use `gpt-oss-120b` / `google/gemma-4-31B-it` and the pinned Qwen-27B tokenizer. No explanations were generated; the empty `defect_explanations` column is omitted. All source fields and correctness labels are unchanged. All 542 tasks are present, including excluded-task records.

**Reliable annotation selection: `row_type == "sample"`, `annotation_approved == true`, and `flawed != true`.** Non-approved rows are retained with quality flags; Flawed is a subset of Not Approved. Annotation approval is not a solution pass label. Excel files and per-attempt logs are not included.

## Python Defect Annotations

| Real Samples | Approved | Not Approved | Flawed |
| ---: | ---: | ---: | ---: |
| 2667 | 2563 | 104 | 4 |

Annotations use `gpt-oss-120b` / `google/gemma-4-31B-it` and the pinned Qwen-27B tokenizer. No explanations were generated; the empty `defect_explanations` column is omitted. All source fields and correctness labels are unchanged. All 542 tasks are present, including excluded-task records.

**Reliable annotation selection: `row_type == "sample"`, `annotation_approved == true`, and `flawed != true`.** Non-approved rows are retained with quality flags; Flawed is a subset of Not Approved. Annotation approval is not a solution pass label. Excel files and per-attempt logs are not included.

## Racket Defect Annotations

| Real Samples | Approved | Not Approved | Flawed |
| ---: | ---: | ---: | ---: |
| 2422 | 2269 | 153 | 5 |

Annotations use `gpt-oss-120b` / `google/gemma-4-31B-it` and the pinned Qwen-27B tokenizer. No explanations were generated; the empty `defect_explanations` column is omitted. All source fields and correctness labels are unchanged. All 542 tasks are present, including excluded-task records.

**Reliable annotation selection: `row_type == "sample"`, `annotation_approved == true`, and `flawed != true`.** Non-approved rows are retained with quality flags; Flawed is a subset of Not Approved. Annotation approval is not a solution pass label. Excel files and per-attempt logs are not included.
