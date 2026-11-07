---
language:
- en
task_categories:
- text-generation
tags:
- code
- racket
- defection
- python
- d
- go
configs:
- config_name: racket-samples
  data_files:
  - split: train
    path: racket/samples/train.parquet
- config_name: python-samples
  data_files:
  - split: train
    path: python/samples/train.parquet
- config_name: d-samples
  data_files:
  - split: train
    path: d/samples/train.parquet
- config_name: go-samples
  data_files:
  - split: train
    path: go/samples/train.parquet
- config_name: go-annotated
  data_files:
  - split: train
    path: go/annotated/train.parquet
- config_name: python-annotated
  data_files:
  - split: train
    path: python/annotated/train.parquet
- config_name: racket-annotated
  data_files:
  - split: train
    path: racket/annotated/train.parquet
- config_name: d-annotated
  data_files:
  - split: train
    path: d/annotated/train.parquet
---
# Defection: Qwen3.5-2B


<!-- task-coverage:start -->
## Task Coverage And Sample Statistics

Every published configuration contains the same **542 source tasks**: 164 HumanEval and 378 MBPP+ v0.2.0 tasks. Full task coverage does not mean successful translation.

| Language | Version | Total Tasks | Collected Tasks | Excluded Tasks | Real Samples | Pass | Fail | Timeout | Pass % |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | annotated | 542 | 450 | 92 | 2116 | 38 | 2077 | 1 | 1.80% |
| D | samples | 542 | 450 | 92 | 2116 | 38 | 2077 | 1 | 1.80% |
| Go | annotated | 542 | 362 | 180 | 1602 | 259 | 1330 | 13 | 16.17% |
| Go | samples | 542 | 362 | 180 | 1602 | 259 | 1330 | 13 | 16.17% |
| Python | annotated | 542 | 535 | 7 | 2658 | 603 | 2024 | 31 | 22.69% |
| Python | samples | 542 | 535 | 7 | 2658 | 603 | 2024 | 31 | 22.69% |
| Racket | annotated | 542 | 494 | 48 | 2459 | 64 | 2392 | 3 | 2.60% |
| Racket | samples | 542 | 494 | 48 | 2459 | 64 | 2392 | 3 | 2.60% |

### Statistics By Source Benchmark

| Language | Version | Benchmark | Total Tasks | Collected Tasks | Excluded Tasks | Real Samples | Pass | Fail | Timeout |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D | annotated | humaneval | 164 | 140 | 24 | 663 | 10 | 653 | 0 |
| D | annotated | mbpp | 378 | 310 | 68 | 1453 | 28 | 1424 | 1 |
| D | samples | humaneval | 164 | 140 | 24 | 663 | 10 | 653 | 0 |
| D | samples | mbpp | 378 | 310 | 68 | 1453 | 28 | 1424 | 1 |
| Go | annotated | humaneval | 164 | 151 | 13 | 645 | 76 | 564 | 5 |
| Go | annotated | mbpp | 378 | 211 | 167 | 957 | 183 | 766 | 8 |
| Go | samples | humaneval | 164 | 151 | 13 | 645 | 76 | 564 | 5 |
| Go | samples | mbpp | 378 | 211 | 167 | 957 | 183 | 766 | 8 |
| Python | annotated | humaneval | 164 | 163 | 1 | 801 | 154 | 637 | 10 |
| Python | annotated | mbpp | 378 | 372 | 6 | 1857 | 449 | 1387 | 21 |
| Python | samples | humaneval | 164 | 163 | 1 | 801 | 154 | 637 | 10 |
| Python | samples | mbpp | 378 | 372 | 6 | 1857 | 449 | 1387 | 21 |
| Racket | annotated | humaneval | 164 | 158 | 6 | 784 | 16 | 765 | 3 |
| Racket | annotated | mbpp | 378 | 336 | 42 | 1675 | 48 | 1627 | 0 |
| Racket | samples | humaneval | 164 | 158 | 6 | 784 | 16 | 765 | 3 |
| Racket | samples | mbpp | 378 | 336 | 42 | 1675 | 48 | 1627 | 0 |

### Excluded Task Records

Each task without a real sample has exactly **one** service record, not five fabricated samples. `row_type="excluded_task"` and `excluded_from_evaluation=true` identify it. Model answers, translated references, execution/correctness labels and annotations are null. Its `original` field retains the source Python task when that column exists.

`exclusion_reason` contains a confirmed pipeline reason when a matching run log is available; `exclusion_stage` and `exclusion_evidence` record its stage and provenance. `NO_PUBLISHED_SAMPLES` / stage `unknown` means the exact failure could not be established; it does **not** assert a translation failure. `source_task_key` is the common task identity. `coverage_version=1` identifies this additive metadata layer.

**Evaluation and sample statistics must filter `row_type == "sample"` (equivalently, `excluded_from_evaluation == false`).** Service records are neither pass, fail, timeout nor hallucinations and do not enter denominators. The HF viewer row count includes service records; Real Samples above does not. Partial tasks with real samples are not padded to five rows.

All original sample fields and annotation payloads are unchanged. Annotated configurations repeat the corresponding samples and must not be added to sample totals. Historical audit and annotation-source hashes still describe the unchanged real-sample slice. Earlier narrative sample/task counts refer to real samples and collected tasks, not service records. `task_coverage_manifest.json` records before/after hashes and counts. Existing uncommon historical correctness labels, if any, are retained without reclassification.
<!-- task-coverage:end -->

Generator: `Qwen/Qwen3.5-2B`, served through vLLM. Translation and sample assembly
use `gpt-oss-120b`; review uses `google/gemma-4-31B-it`.

### Native-Type Follow-Up

Racket replay covered 151 tasks / 751 samples
in 3.20 minutes, with no new model calls.
Observed: 14 pass and 737 fail;
newly passing samples: 0. All prior passes in this cohort remained passing.
15 tasks from the Python cohort have no stored Racket rows
and were not regenerated by this replay. One historical Racket timeout
(idx 349, HumanEval/163) reproduced as an assertion failure; the published
Racket file retains its historical label. The table describes published files,
not a silently substituted replay dataset.



## Racket Samples

The `racket-samples` configuration contains 2459 samples across 494 of 542 tasks
(91.1% task coverage): HumanEval 158 tasks / 784 rows, MBPP+ v0.2.0 336 tasks /
1675 rows. There are 483 tasks with five samples and 11 with four samples.
The 48 tasks absent from this release are not counted as successful translations.

Final correctness: **64 pass, 2392 fail, 3 timeout**. Pass fraction: 2.60% of
stored samples, not a score over all 2710 requested generations. Negative and
timeout samples are intentionally retained. This samples configuration is unannotated; see the separate annotated configurations below.

Generation used batches of up to 32 prompts, five samples per task, temperature
1.0, top-p 1.0, top-k 20, presence penalty 2.0, max_tokens 5000, thinking disabled.
Each task's samples used distinct per-batch seeds. Processing used five workers.
Raw generations, assembled candidate code, translated references/tests, execution
feedback, compact correctness summaries and duplicate flags are included. Large
per-attempt audit logs and full per-case execution traces are kept separately.

## Infrastructure Revalidation

The execution harness appends the entry-point `(provide ...)` declaration.
Two additionally verified samples have been corrected without changing algorithms,
raw generations or expected answers:

- `humaneval/66`, idx 619: add only the missing `#lang racket` module preamble;
  unchanged aggregate tests and all 1014 saved differential cases passed.
- `mbpp/293`, idx 1259: relocate the exact standalone `approximate?` helper from
  the reference module into the test harness; aggregate tests and all 126 saved
  differential cases passed. Candidate code is unchanged.

Both canonical references were rerun successfully against every saved oracle
case. `assembly_revalidation` records per-sample evidence and previous status.
Historical sampler reviews describe the pre-revalidation assembly. No new model
answers were requested for these fixes. The original local dataset is preserved.
No fixes or score changes are claimed for the other 98 audited assembly cases.

## Numeric Revalidation (2026-10-26)

Five more samples have passed fresh aggregate and complete saved differential
revalidation, without changing candidate algorithms, raw responses, inputs,
translated aggregate tests or expected answers:

- HumanEval/45, idx 504, 505, 506: finite exact non-integer rationals are converted
  to JSON numbers at the serialization boundary. The original adapter rejected
  correct results such as `15/2`; each candidate and canonical reference passed
  all 1003 saved cases with the corrected adapter.
- MBPP/447, idx 1518, 1521: apply the existing scalar numeric tolerance recursively
  to list/dictionary values. The tolerance remains `1e-9 * max(1, |a|, |b|)`;
  ordering, shape, keys and integer-to-integer equality are unchanged. Each
  candidate and canonical reference passed all 120 saved cases. Original
  aggregate assertions were not relaxed.

`numeric_revalidation` provides compact per-row provenance. The original two
assembly repairs remain included. In 45 other rows only misleading intermediate
aggregate `pass` statuses were corrected to `fail` after replay with `raco test`;
their previous cached command used `racket`, which can exit successfully despite
RackUnit failures. Their final negative/timeout labels did not change.
`execution_status_revalidation` records those corrections. Historical sampler
reviews and run IDs refer to the original collection; revalidation is separate.

The release retains 2459 samples across 494 tasks and 23 normalized duplicates.
It is not defect-annotated. The previous release is preserved in repository
history. No other language or annotated files are changed by this update.

## Python Samples

The `python-samples` configuration contains 2658 samples from
535 of 542 tasks (HumanEval and MBPP+ v0.2.0).
Final labels: 603 pass, 2024 fail,
31 timeout. No unresolved final labels remain.
Generation used the same Qwen batch settings as Racket. Translation and review
used the models named above. The samples are not defect-annotated.

Native-type revalidation selected 822 samples and
obtained definitive results for 798. JSON transport
now preserves tuples, sets and dictionary key types. Recovered samples 832 and
2169 passed all 133 and 112 accepted cases respectively plus aggregate tests.
Original passes 780, 965 and 2341 were rejected by fresh execution. Sample 1332
includes the separately verified test-only math import repair; HumanEval tests
invoke their existing check function. Candidate code and raw answers are unchanged.

The pending-only follow-up resolved 22 failures and one timeout from 24 samples.
The final sample (MBPP/2, idx 1055) was then checked against the official EvalPlus
`MBPP_OUTPUT_SET_EQ_TASKS` policy: outputs are compared as sets, not by incidental
iteration order. This is upstream benchmark semantics, not an invented language-
or sample-specific relaxation. All 111 cases passed with hash seeds 0, 1 and 42,
as did unchanged original Python tests and unchanged translated aggregate tests.
The result is pass; no current final label is unverified. The official policy
source hash, package version and compact evidence are in `oracle_policy_revalidation`.
Historical unresolved observations remain in provenance, not in current labels.
Candidate code, raw responses, inputs and original tests were not changed.
See `python/release_manifest.json`. Large per-case payloads and attempt logs
are not duplicated into the samples file.



## D Samples

The `d-samples` configuration contains 2116 samples across 450 of 542 source tasks
(83.0% task coverage): HumanEval 140 tasks / 663 samples; MBPP+ v0.2.0 310 tasks /
1453 samples. Final correctness: **38 pass, 2077 fail, 1 timeout** (1.80% pass
among stored samples, not a score over all requested generations).

There are 334 tasks with five samples and 116 partial tasks: 102 with four, 11
with three, two with two and one with one. The 92 omitted tasks comprise 40
required-case mismatches and 52 translations not approved. All stored source
rows are retained, including four normalized duplicate rows with their flags.

Generation requested 2710 answers, in batches of up to 32, using the same Qwen
sampling settings as the other languages. All answers were checkpointed; none
were empty. 177 reached the 5000-token generation cap. These were not selectively
regenerated. Translation/review and processing used five workers; tests used the
configured LDC compiler in network-disabled Docker containers. Samples are not
defect-annotated. The original generation and assembled candidate code are both
preserved, together with source tasks, translated references/tests and feedback.

Before publication, all 450 reference controls and all 2116 saved candidates
were replayed with the unchanged compile/test contract and 120-second timeout.
All reference controls passed. The 62 aggregate-passing samples were checked
against the complete saved accepted differential suite, using freshly executed
Python oracles and the saved task-bound D adapters. All 38 existing positives
passed; the other 24 disagreed with Python. No new positive samples were found.
All previous final labels were reproduced. No new model calls were used.

Three reference solutions had been repaired after their initial cache entries;
their frozen task adapters were rebound only with matching task identity and
unchanged tests. The repaired reference had to pass the entire source-oracle
suite again. No adapter or candidate algorithm was edited for this audit.

`release_validation` records compact replay provenance; `d/release_manifest.json`
contains source hashes, counts and audit summaries. Large attempt logs, caches
and full per-case execution ledgers are not included in the samples file.

## Go Samples

The `go-samples` configuration contains **1602 real samples across 362 collected
tasks**, plus 180 excluded task records: 1782 rows and the same full registry
of 542 source tasks. Correctness on real samples: **259 pass, 1330 fail, 13
timeout**. There are 214 full and 148 partial task groups; 56 normalized duplicate
rows retain their flags. HumanEval has 645 real samples; MBPP+ v0.2.0 has 957.

All 2710 Qwen answers were generated and frozen first in batches of up to 32;
41 reached the 5000-token cap. No selective regeneration was used. Processing
used five workers and the fixed frozen-interface/Go-body-provenance policy;
results from earlier faulty processing attempts are not included.

Before release, all 362 reference controls and all 1602 candidates were
replayed with the original Docker/Go test contract and 120-second timeout.
All aggregate statuses reproduced. All 330 aggregate-passing candidates passed
the raw-body provenance guard. The 71 aggregate-passing final negatives were
independently compared with fresh Python oracles on the exact saved accepted
cases: 67 fail, four timeout, no additional positives. No new model calls were
used for these audits. Two frozen-prompt type-scaffolding diagnostics also did
not recover a positive; source candidate code and assertions were not changed.

The 180 excluded tasks comprise 126 translations not approved, 53 required-case
mismatches and one pipeline error (MBPP/124, complex-value JSON serialization).
These task records are not evaluated-model failures and must not enter scores.
Large per-attempt/per-case logs are retained separately. `go/release_manifest.json`
records the audit and source hashes; original sample fields are unchanged.

## Defect Annotations

Each `LANGUAGE-annotated` configuration repeats its corresponding samples configuration, including all 542 source tasks. Source answers, tests and correctness labels are unchanged. These are full annotation releases, not approved-only subsets.

| Language | Real Samples | Approved | Not Approved | Flawed | Recovered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Go | 1602 | 1583 | 19 | 1 | 23 |
| Python | 2658 | 2625 | 33 | 1 | 23 |
| Racket | 2459 | 2411 | 48 | 4 | 69 |
| D | 2116 | 2044 | 72 | 1 | 34 |

`annotation_approved` concerns annotation quality, not solution correctness. Counts include originally passing samples, which have no defect spans. `flawed` is a subset of Not Approved, not an additional group. Recovered counts refer to initially non-approved annotations that passed the rescue checks; original solutions were not promoted to pass.

**For approved annotation training/evaluation, filter `row_type == "sample"` and `annotation_approved == true` and `flawed != true`.** Non-approved rows are retained with explicit flags and must not be treated as reliable defect labels. Excluded task records are not samples and have no annotation approval.

Annotation producer: `gpt-oss-120b`. Reviewer: `google/gemma-4-31B-it`. Qwen generated the original candidate solutions, not the defect annotations. Explanation generation was disabled; `defect_explanations` is empty. No per-attempt audit logs, console logs or Excel files are included.

Validation covered all exported rows: exact source-field preservation, 542-task coverage, unchanged originally approved annotations, tag parsing and token-label consistency. Rescue corrected language-neutral EOF insertion anchors and source-position ordering. Model approvals and passing saved repair tests do not establish correctness on all possible inputs.

Each `LANGUAGE/annotated/release_manifest.json` records checksums, source provenance, annotation quality and tokenizer revision.
