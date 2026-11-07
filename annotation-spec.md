# Defection Annotation Pipeline — Specification


| Field               | Value                                                                            |
| ------------------- | -------------------------------------------------------------------------------- |
| **Package root**    | `/home/georgy/defection-pipeline/`                                             |
| **Entrypoint**      | `run_annotation.py`                                                              |
| **Module path**     | `/home/georgy/defection-pipeline/annotation/`                                  |
| **Reference input** | `artifacts/data/dsc_python` (or any defection HF dataset with the same schema) |


---

## Table of contents

1. [Introduction](#1-introduction)
2. [Terminology](#2-terminology)
3. [Requirements](#3-requirements)
4. [Architecture](#4-architecture)
5. [Data model](#5-data-model)
6. [Configuration](#6-configuration)
7. [Artifacts and persistence](#7-artifacts-and-persistence)
8. [Agent specifications](#8-agent-specifications)
9. [Algorithms](#9-algorithms)

- [Appendix A: Visualizer extension](#appendix-a-visualizer-extension)
- [Appendix B: Implementation notes](#appendix-b-implementation-notes)

---

## 1. Introduction

### 1.1 Purpose

This document specifies the **Defection Annotation Pipeline**: a multi-stage system that annotates defection dataset rows with defect tags, natural-language defect explanations, and per-token uncertainty labels suitable for downstream evaluation and training.

### 1.2 Scope

The pipeline SHALL:

- Live under `/home/georgy/defection-pipeline/annotation/`, invoked via `run_annotation.py`.
- Reuse defection-pipeline config patterns (separate YAML configs), storage utilities, and Docker execution stack.
- Process every selected row in the input HF dataset.
- Distinguish **failing samples** (`hallucinated=true`) from **correct samples** (`hallucinated=false`).
- Run stages 1 → 2 → 3 → 4 for failing samples; run stage 4 only for correct samples.
- Emit an annotated HF dataset, an Excel export, and run logs.

Defect tagging (stage 2) and explanations (stage 3) apply only to failing samples. Correct samples SHALL be emitted with no defect tags and `defect_explanations = {}`.

### 1.3 Pipeline summary

Annotation is a **four-stage pipeline** (Fix → Span → Explanation → Postprocessing):


| Component                   | Count | Role                                                                   |
| --------------------------- | ----- | ---------------------------------------------------------------------- |
| LLM agents                  | 6     | Two producer–reviewer pairs for stages 1–3                             |
| Deterministic postprocessor | 1     | Stage 4 — tokenization and label mapping                               |
| Stage 2 deterministic steps | 2     | Preliminary token-level diff and post-approval span removal/re-indexing |


All six LLM agents SHALL share one `llm` configuration (default model: `gpt-oss-120b`). In stage 2, the **Span producer** is solely the LLM span-filtering agent; preliminary span generation and final tag removal/re-indexing are deterministic pipeline steps outside that agent.

---

## 2. Terminology

### 2.1 Defect

A **defect** is a contiguous substring of code (or an insertion point) that causes the sample to fail execution or any test.


| Kind                        | Description                                                          | Tag type               |
| --------------------------- | -------------------------------------------------------------------- | ---------------------- |
| **Type 1 (incorrect code)** | A present substring that must be rewritten to pass tests             | `<N_RWRT>…</N_RWRT>`   |
| **Type 2 (absent code)**    | A position where code is missing; insert before the anchor character | `<N_INSRT>…</N_INSRT>` |


**Details:**

- **Reveal a defect:** assign a global index and wrap it in the appropriate tag, defining a **defect span** in `model_output` (§2.6).
- **Defect index:** `N` in `<N_RWRT>` / `<N_INSRT>` is the global 0-based index in left-to-right tag order; keys in `defect_explanations`.
- **Span granularity:** each defect tag corresponds to one contiguous span as produced by the deterministic token-level diff (§8.3.1 / §9.1). If the diff yields a single opcode covering what could be read as multiple related issues, that is emitted as one tag with one explanation — spans are never manually split or combined beyond what the diff naturally produces. No agent is responsible for deciding span granularity.
  - Example, diff yields two adjacent opcodes: `return a <0_RWRT>+</0_RWRT><1_RWRT>b</1_RWRT>`
  - Example, diff yields one opcode spanning both: `return a <0_RWRT>+b</0_RWRT>`
- **Fix a defect:** Type 1 — replace the tagged substring (may be with the empty string for a pure deletion); Type 2 — insert missing code before the anchor character.
- **Annotate a failing sample:** reveal all failure-causing defects and provide one explanation per defect tag.

**Examples:**


| Case                        | Preferred annotation   |
| --------------------------- | ---------------------- |
| Wrong operator              | `<0_RWRT>+</0_RWRT>`   |
| Missing `return` before `x` | `<0_INSRT>x</0_INSRT>` |


**EOF insertion:** when code must be appended at end-of-file, wrap the last character with an INSRT tag.

### 2.2 Insertion point

A position between two characters in a string. Index `i` (0-based) means between characters at `i-1` and `i`.

### 2.3 Anchor character

For Type 2 tags, the **anchor character** is the single character wrapped by `<N_INSRT>` — immediately after the insertion point. In `uncertainty_labels`, Type 2 marks the anchor character (or the last token of the whole text), not inserted text.

### 2.4 Defect tags

**Format:** paired tags `<N_TYPE>…</N_TYPE>` where:

- `N` — global 0-based defect index (left-to-right)
- `TYPE` — `RWRT` (Type 1) or `INSRT` (Type 2)

Opening and closing names MUST match (e.g. `<0_RWRT>+</0_RWRT>`, not `<0_RWRT>+</1_RWRT>`).


| Tag                    | Semantics                                                                                                        |
| ---------------------- | ---------------------------------------------------------------------------------------------------------------- |
| `<N_RWRT>…</N_RWRT>`   | Rewrite defect. The tagged substring is replaced with corrected code to fix the sample. A **pure deletion** is a rewrite whose replacement is the empty string (delete the tagged text; no insert). |
| `<N_INSRT>…</N_INSRT>` | Insert-before defect. New code is inserted before the character wrapped in this tag to fix the sample. |


**Invariant:** stripping all defect tags from `annotated_sample` MUST yield `model_output` exactly. Parsing MUST use a proper tag parser (not regex).

### 2.5 Preliminary spans

**Preliminary spans** are defect-tag candidates from stage 2's deterministic token-level diff. The diff MUST use `tokenizer(x, add_special_tokens=False, return_offsets_mapping=True)` — the same call as §9.2 — then apply **§9.4** whitespace-token normalization before Myers-diffing with `difflib.SequenceMatcher` (§8.3.1), so reformatting-only changes do not create spurious preliminary spans and so boundaries align with later `uncertainty_labels`. Temporary indices `<i_RWRT>` / `<i_INSRT>` are assigned in diff order. The Span producer (LLM) selects `spans_to_remove`; after Span reviewer approval, a deterministic step removes those spans and re-indexes survivors as global `<N_RWRT>` / `<N_INSRT>` tags in `annotated_sample`.

### 2.6 Span

A **span** is a contiguous character range `[start, end)` (half-open, 0-based Unicode code points in `model_output`).

### 2.7 Sample types


| Term                 | Definition                                                            | Schema flag          |
| -------------------- | --------------------------------------------------------------------- | -------------------- |
| **Failing sample**   | `model_output` that fails execution or any test                       | `hallucinated=true`  |
| **Correct sample**   | `model_output` that executes and passes all tests                     | `hallucinated=false` |
| **Annotated sample** | `model_output` with defect tags (failing) or unchanged (correct)      | —                    |
| **Fixed sample**     | All defects fixed; no tags. Equals `model_output` for correct samples | —                    |


Defect tags appear ONLY in `annotated_sample`, never in `fixed_sample`.

### 2.8 Defect explanations

One **defect explanation** per defect tag: a single sentence stating the **true core issue** (what is wrong, not how to fix it). If one tag covers a multi-issue span from a single diff opcode (§2.1, **Span granularity**), the explanation covers that whole span. Quality criteria in §3.4.

Stored as `dict[int, str]` keyed by global defect index `0..K-1`. JSON producers MAY use string keys; the pipeline MUST normalize to `int` keys.

### 2.9 Correct annotation

A row annotation is **correct** when the failing-sample artifacts meet §3.2 (fixed sample), §3.3 (span filtering), and §3.4 (defect explanations).

---

## 3. Requirements

### 3.1 Functional requirements


| ID    | Requirement                                                                                                                                                                          |
| ----- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| FR-1  | The pipeline MUST annotate every selected input row.                                                                                                                                 |
| FR-2  | Failing rows MUST pass stages 1–4 in order.                                                                                                                                          |
| FR-3  | Correct rows MUST skip stages 1–3 and run stage 4 only.                                                                                                                              |
| FR-4  | Each stage 1–3 MUST run a producer–reviewer loop bounded by `agent_retries.*_max_retries`.                                                                                           |
| FR-5  | On reviewer approval, stage output MUST be locked and passed to later stages.                                                                                                        |
| FR-6  | Stage 1 MUST execute `fixed_sample` via `ExecutionRunner` after each Fix producer attempt.                                                                                           |
| FR-7  | Stage 2 preliminary spans MUST tokenize with `tokenizer(x, add_special_tokens=False, return_offsets_mapping=True)` (same call as §9.2), apply §9.4 whitespace-token normalization, Myers-diff via `difflib.SequenceMatcher`, then apply deterministic post-approval removal/re-indexing (no LLM). |
| FR-8  | The Span producer (§8.3) MUST be the LLM span-filtering agent only; it MUST output only `spans_to_remove` (no new spans, no `annotated_sample`).                                      |
| FR-9  | Stage 2 mid-loop retries MUST follow §4.3.2: compute §8.3.1 preliminary spans once, reuse them on every Span producer ↔ Span reviewer attempt, and re-run only the LLM filter until approval or `span_max_retries`; the Span reviewer checks only unnecessary-vs-necessary removal (§3.3 / §8.4). |
| FR-10 | Stage 4 MUST produce `tokenized_sample`, `uncertainty_labels`, and full-sequence fields.                                                                                             |
| FR-11 | The pipeline MUST checkpoint after each row (or batch) and support resume.                                                                                                           |
| FR-12 | `--force-rewrite` MUST discard checkpoint state and re-annotate all selected rows.                                                                                                   |
| FR-13 | `annotator_analysis` MUST be the empty string `""` on every output row.                                                                                                              |
| FR-14 | Fix producer (§8.1), Span producer (§8.3.2), and Explanation producer (§8.5) prompts MUST include the quality criteria for their target artifact (§3.2, §3.3+§3.3.1, §3.4). The Span producer prompt MUST inline the §3.3.1 taxonomy tables, not merely cite the section. |
| FR-15 | Fixed-sample caching (§7.3) MUST be enabled by default via `fixed_sample_cache_path` (`artifacts/cache/fixed_samples.json`). Setting the path to `null` MAY disable it. When enabled, the pipeline MUST cache obtained locked `fixed_sample` / `fixed_sample_execution` pairs and MUST reuse cache hits to skip the Stage 1 Fix producer ↔ Fix reviewer loop. |


### 3.2 Fixed sample quality criteria

Criteria for `fixed_sample` produced by the Fix producer. The Fix producer prompt (§8.1) MUST include this section; the Fix reviewer (§8.2) MUST enforce it.


| Criterion                | Pass                                                                                                            | Fail                                                                    |
| ------------------------ | --------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------- |
| **Test success**         | `fixed_sample_execution` reports all tests passed via `ExecutionRunner` (`translated.tests`, `target_language`) | Any test failure, error, or timeout                                     |
| **Relevance**            | Corrects `model_output` to address the failure causes implied by the problem and test feedback                  | Unrelated rewrite, different algorithm, or solution to a different task |


`fixed_sample` MUST NOT contain defect tags. When produced by the Fix producer (§8.1), it MUST be derived from `model_output` only. Retry exhaustion (including `closest_gt` fallback) is defined only in §4.3.1.

### 3.3 Span filtering quality criteria

Criteria for the Span producer's `spans_to_remove` decision over preliminary spans. The Span producer prompt (§8.3.2) MUST include this section **and** the taxonomy in §3.3.1 (inlined into the prompt text, not merely cited by section number). The Span reviewer (§8.4) MUST enforce **only** these criteria.


| Criterion | Pass | Fail |
|---|---|---|
| **Remove unnecessary** | Every preliminary span that is **not** needed to fix the failing sample is listed in `spans_to_remove` | An unnecessary span is retained |
| **Keep necessary** | Every preliminary span that **is** needed to fix the failing sample (marks an actual failure-causing defect relative to `fixed_sample`) is **not** listed in `spans_to_remove` | A necessary span is proposed for removal |

The Span producer MUST NOT add, move, rewrite, or invent spans — only select which existing preliminary indices to drop. Structural tag validity of the final `annotated_sample` (stripping invariant, non-overlap, global re-indexing) is enforced by the deterministic post-approval removal step (§8.3.4), not by the Span reviewer.

Classification guidance for "unnecessary" vs "necessary" is given in §3.3.1.

#### 3.3.1 Span classification taxonomy

**Taxonomy of unnecessary spans (candidates for `spans_to_remove`):**


| Category | Description | Example (failing → fixed) |
|---|---|---|
| Variable/identifier rename | Same semantics, different name | `result` → `output` |
| Formatting/whitespace | Spacing, line breaks, indentation with no semantic change | `a+b` → `a + b` |
| Equivalent literal form | Same value, different representation | `0x10` → `16` |
| Cosmetic operator form | Semantically identical operator rewrite | `not (a == b)` → `a != b` |
| Reordered independent statements | Statements with no data/control dependency between them, reordered | swapped two unrelated `import` lines |
| Redundant/dead code touch | Change to code that doesn't affect test outcome either way | reformatting a comment |

**Taxonomy of necessary spans (must be kept):**


| Category | Description | Example |
|---|---|---|
| Wrong operator/operand | Changes program behavior on some input | `+` → `*` |
| Off-by-one / boundary | Changes which values satisfy a condition | `<` → `<=` |
| Missing statement | Absent code required for correct control/data flow | missing `return` |
| Wrong variable reference | References a different (wrong) variable than intended | `x` → `y` where `y` was needed |
| Control-flow change | Changes branching/looping behavior | added/removed `else` branch |
| Reordered dependent statements | Reordering that *does* change data/control flow, unlike the independent case above | swapping two statements where the second depends on the first's side effect |

**Primary ambiguous case (opposite classifications that look similar):**

| Looks similar | Classification | Why |
|---|---|---|
| Reordered **independent** statements | **Unnecessary** → remove | No data/control dependency; order does not affect tests |
| Reordered **dependent** statements | **Necessary** → keep | Second statement depends on the first's side effect or result; order changes behavior |

Span producer and Span reviewer MUST treat this independent-vs-dependent reorder pair as the primary boundary case when judging spans that only swap statement order.

### 3.4 Defect explanations quality criteria

Criteria for `defect_explanations`. The Explanation producer prompt (§8.5) MUST include this section (structure, per-explanation table, and examples); the Explanation reviewer (§8.6) MUST enforce it.

**Structure:**

- Exactly one non-empty explanation per defect tag in `annotated_sample`.
- Keys MUST be contiguous integers `0..K-1` where `K` is the defect tag count.
- When a single diff opcode (and thus one tag) covers what could be read as multiple related issues, the explanation covers that whole span (§2.1, **Span granularity**).

**Per-explanation quality:**


| Criterion      | Pass                                                                               | Fail                                                                |
| -------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------------------------- |
| **Core issue** | Names the actual mistake (wrong operator, missing statement, wrong variable, etc.) | Vague, off-topic, or unrelated to the defect span                   |
| **Clarity**    | Unambiguous to a developer reading only the explanation                            | Jargon-heavy, ambiguous pronouns, or requires reading `closest_gt`  |
| **Brevity**    | One short sentence; every word earns its place                                     | Multi-sentence, verbose, or repeats code already visible in the tag |


**Examples:**


| Index | Tag                    | Good                                                      | Bad (why)                                     |
| ----- | ---------------------- | --------------------------------------------------------- | --------------------------------------------- |
| `0`   | `<0_RWRT>+</0_RWRT>`   | Uses `+` instead of the required multiplication operator. | "The code is wrong." (vague)                  |
| `0`   | `<0_INSRT>x</0_INSRT>` | Missing `return` statement before `x`.                    | "Should return x…" (includes fix, not defect) |
| `1`   | `<1_RWRT>0</1_RWRT>`   | Compares to `0` instead of checking odd parity.           | Overlong multi-clause sentence                |


Explanations MUST state what is wrong, not how to fix it.

### 3.5 Non-functional requirements


| ID   | Requirement                                                                                               |
| ---- | --------------------------------------------------------------------------------------------------------- |
| NF-1 | Config MUST be YAML validated by `AnnotationPipelineConfig` (`annotation/annotation_pipeline/config.py`). |
| NF-2 | Logs MUST be written to `artifacts/logs/<config-stem>-<timestamp>.txt`.                                   |
| NF-3 | `n_workers` MUST control concurrent row annotation jobs.                                                  |
| NF-4 | Fixed-sample cache MUST default on (`fixed_sample_cache_path`); `null` MAY disable (§7.3).              |


---

## 4. Architecture

### 4.1 Stages


| Stage | Name                   | Agents                                     | Primary outputs                                                                          |
| ----- | ---------------------- | ------------------------------------------ | ---------------------------------------------------------------------------------------- |
| 1     | Fix production         | Fix producer, Fix reviewer                 | `fixed_sample`, `fixed_sample_execution`                                                 |
| 2     | Span production        | Span producer (LLM filter), Span reviewer  | `annotated_sample` (after deterministic post-approval removal)                           |
| 3     | Explanation production | Explanation producer, Explanation reviewer | `defect_explanations`                                                                    |
| 4     | Postprocessing         | *(deterministic)*                          | `tokenized_sample`, `uncertainty_labels`, `question`, `reply`, `full_input`, `input_ids` |


### 4.2 Control flow

```mermaid
flowchart TD
  Start([Input row]) --> Hall{hallucinated?}

  Hall -->|false correct| S4c[Stage 4 Postprocessing]
  S4c --> DoneC([Done: annotated_sample = model_output])

  Hall -->|true failing| FixProd[Stage 1: Fix producer LLM]
  FixProd --> FixExec[Execute fixed_sample]
  FixExec --> FixRev[Fix reviewer]
  FixRev -->|reject and retries left| FixProd
  FixRev -->|approve| LockFix[Lock fixed_sample]
  FixRev -->|exhaust fix_max_retries| GtAvail{closest_gt non-empty?}
  GtAvail -->|yes| GtCopy["fixed_sample = closest_gt\nfixed_sample_execution = closest_gt_execution\nno re-execute §4.3.1"]
  GtCopy --> LockFix
  GtAvail -->|no| AbortS1([Stop: annotation_approved=false\nskip stages 2–3])

  LockFix --> Prelims["Stage 2: §8.3.1 preliminary spans\nonce; cache; no re-diff on retry §4.3.2"]
  Prelims --> SpanProd[Span producer LLM filter only]
  SpanProd --> SpanRev[Span reviewer]
  SpanRev -->|reject and retries left\nreuse cached prelims| SpanProd
  SpanRev -->|approve| Rem[§8.3.4 remove + re-index]
  SpanRev -->|exhaust span_max_retries| RemLast["§8.3.4 with last spans_to_remove\nannotation_approved=false §4.3.1"]
  Rem --> LockAnn[Lock annotated_sample]
  RemLast --> LockAnn

  LockAnn --> ExpProd[Stage 3: Explanation producer]
  ExpProd --> ExpRev[Explanation reviewer]
  ExpRev -->|reject and retries left| ExpProd
  ExpRev -->|approve| S4[Stage 4 Postprocessing]
  ExpRev -->|exhaust explanation_max_retries| S4Last["Stage 4 with last defect_explanations\nannotation_approved=false §4.3.1"]
  S4 --> DoneF([Done])
  S4Last --> DoneF
```

Happy-path edges are the approve → lock → next-stage path. Reject edges are the producer↔reviewer cycles. Stage 1 exhaustion takes the `closest_gt` copy branch (§4.3.1) or aborts stages 2–3. Stage 2 mid-loop retries reuse cached preliminary spans (§4.3.2) — only the LLM filter re-runs.

**Correct-row defaults:** `annotated_sample = model_output`, `fixed_sample = model_output`, `defect_explanations = {}`.

### 4.3 Producer–reviewer protocol (stages 1–3)

1. **Producer** creates or revises the stage artifact.
2. **Reviewer** approves or rejects with `feedback` (concrete improvement suggestions).
3. On rejection, producer retries with feedback until approved or retries exhausted.
4. On approval, artifact is **locked**; pipeline advances.
5. On exhaustion, apply **§4.3.1**.

**Locked inputs:** stage 2 receives approved `fixed_sample`; stage 3 receives approved `fixed_sample` and `annotated_sample`.

#### 4.3.1 Retry exhaustion *(canonical)*

This subsection is the single source of truth for retry-exhaustion behavior. All other sections MUST reference it and MUST NOT restate conflicting rules.

**Common (stages 1–3):** when a stage's `*_max_retries` is reached without reviewer approval, the pipeline MUST store the last producer attempt, set `annotation_approved=false`, and record reviewer feedback on that attempt.

**Stage 1 (`fix_max_retries`):**

1. The Fix producer MUST NOT receive or use `closest_gt` during the producer–reviewer loop.
2. On exhaustion, if `closest_gt` is non-empty on the input row, the pipeline MUST set `fixed_sample = closest_gt` and `fixed_sample_execution = closest_gt_execution` (both copied from the input row). The pipeline MUST NOT re-execute `closest_gt`.
3. That pair is then locked and the pipeline continues to stage 2.
4. If `closest_gt` is empty/unavailable, the pipeline MUST NOT continue to stages 2–3 for the row (last attempt retained; `annotation_approved=false`).

**Stage 2 (`span_max_retries`):** on exhaustion, apply §8.3.4 deterministic removal using the last `spans_to_remove` against the **same** preliminary annotated sample computed at stage entry (§4.3.2), lock that `annotated_sample`, and continue to stage 3 with `annotation_approved=false`.

**Stage 3 (`explanation_max_retries`):** on exhaustion, store the last `defect_explanations` attempt and continue to stage 4 with `annotation_approved=false`.

#### 4.3.2 Stage 2 loop semantics *(canonical)*

This subsection is the single source of truth for Stage 2 **mid-loop** retries (as opposed to exhaustion in §4.3.1). §8.3.3 MUST follow these rules.

**Once per row (before the loop):**

1. With `fixed_sample` locked from stage 1, run §8.3.1 **exactly once** → preliminary annotated sample.
2. Hold that preliminary sample fixed for the entire Stage 2 loop and for any post-loop §8.3.4 removal (approval or exhaustion).

**Each mid-loop attempt (1 .. `span_max_retries`):**

1. Span producer (LLM filter only, §8.3.2) proposes `spans_to_remove` / `span_analysis` over the **cached** preliminary sample.
2. Span reviewer (§8.4) approves or rejects per §3.3 / §3.3.1.
3. On rejection: return `feedback` to the Span producer and **re-run only the LLM filter**. Do **not** recompute §8.3.1. Do **not** run §8.3.4 yet.
4. On approval: exit the loop and run §8.3.4 once.

**MUST NOT on mid-loop retry:** re-tokenize, re-normalize (§9.4), re-diff, or rebuild preliminary tags. Because `fixed_sample` and `model_output` are unchanged, recomputation would be identical; the pipeline MUST reuse the cached preliminary annotated sample for correctness of index stability across attempts (`spans_to_remove` indices refer to that fixed preliminary indexing).

**Flow summary:**

1. **Deterministic preliminary spans** (§8.3.1) — once.
2. **Span producer ↔ Span reviewer loop** — LLM filter only; same preliminary sample every attempt.
3. **Deterministic removal** (§8.3.4) — once, after approval (§4.3) or exhaustion (§4.3.1).

### 4.4 Shared row input

All producers and reviewers receive:


| Field               | Dataset attribute        |
| ------------------- | ------------------------ |
| Problem description | `translated.prompt`      |
| Model solution      | `model_output`           |
| Tests               | `translated.tests`       |
| Execution feedback  | `model_output_execution` |
| Language            | `target_language`        |


Stages 2–3 additionally receive locked artifacts from prior stages (§8).

---

## 5. Data model

### 5.1 Input

Any defection HF dataset on disk with the standard defection row schema. Reference: `artifacts/data/dsc_python`.

### 5.2 Output schema (new columns)

All original input columns MUST be retained. The following columns MUST be added:


| Column                       | Type             | Description                                                        |
| ---------------------------- | ---------------- | ------------------------------------------------------------------ |
| `annotated_sample`           | `string`         | `model_output` with defect tags (unchanged for correct samples)    |
| `fixed_sample`               | `string`         | Corrected code without tags                                        |
| `fixed_sample_execution`     | `string`         | Execution feedback for `fixed_sample`                              |
| `annotator_analysis`         | `string`         | MUST be `""` (empty string) on every row                           |
| `defect_explanations`        | `dict[int, str]` | Global index → one-sentence explanation; `{}` for correct samples  |
| `fix_review_feedback`        | `string`         | Last stage-1 reviewer feedback (empty if first-try approval)       |
| `span_review_feedback`       | `string`         | Last stage-2 reviewer feedback                                     |
| `annotation_review_feedback` | `string`         | Aggregated reviewer feedback across stages 1–3                     |
| `annotation_approved`        | `bool`           | `true` iff all executed stages 1–3 approved                        |
| `flawed`                     | `bool`           | `true` iff the annotation row has a known annotation flaw           |
| `flawed_reason`              | `string`         | Empty for normal rows; explains the annotation flaw when present    |
| `tokenized_sample`           | `list[string]`   | Tokens of `model_output` (untagged)                                |
| `uncertainty_labels`         | `list[int]`      | Per-token labels: `0` none, `1` Type 1 overlap, `2` Type 2 overlap |
| `question`                   | `string`         | Eval-model prompt prefix                                           |
| `reply`                      | `string`         | `raw_model_output`                                                 |
| `full_input`                 | `string`         | `question + reply`                                                 |
| `input_ids`                  | `list[int]`      | Token IDs for `full_input`                                         |


### 5.3 Full-sequence fields

Aligned with `/home/georgy/diff_dsc_dataset`:


| Field        | Derivation                                                                                                                     |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------ |
| `question`   | From `meta.model_output_prompt`: chat mode → `apply_chat_template(..., add_generation_prompt=True)`; text mode → prompt string |
| `reply`      | `model_output` (cleaned model output)                                                                                          |
| `full_input` | `question + reply` (no separator)                                                                                              |
| `input_ids`  | Prepend `bos_token_id` when defined; tokenize with `add_special_tokens=False`                                                  |

`tokenized_sample` / `uncertainty_labels` are tokenized from `model_output` only. `uncertainty_labels` is aligned to `input_ids`: the model-prompt positions are labeled `-100` (masked) and the model-output labels occupy the trailing positions, matching `/home/georgy/diff_dsc_dataset`. `prompt_tokens` lists the prompt token strings (including `bos_token_id` when defined); `prompt_len` counts the prompt tokens in `input_ids`.

### 5.4 Agent JSON contracts

All LLM agents MUST return JSON. Common reviewer shape:

```json
{"approved": true, "feedback": ""}
```

Producer shapes are defined per stage in §8. Producer LLM prompts MUST embed the applicable quality criteria from §3.2–§3.4 (see FR-14).

---

## 6. Configuration

### 6.1 CLI

**Invocation** (from package root):

```bash
python run_annotation.py --config configs/annotation/<name>.yaml
```


| Argument          | Required | Description                                                    |
| ----------------- | -------- | -------------------------------------------------------------- |
| `--config`        | yes      | Path to YAML config; relative paths resolved from package root |
| `--n-workers`     | no       | Concurrent jobs; overrides config `n_workers`                  |
| `--failed-only`   | no       | Annotate only `hallucinated=true` rows; overrides config       |
| `--force-rewrite` | no       | Ignore checkpoint; re-annotate all selected rows               |


### 6.2 YAML configuration

Configs live under `configs/annotation/`, validated by `AnnotationPipelineConfig`. Example: `configs/annotation/dsc_python.yaml`.

#### Required fields


| Field            | Type     | Description            |
| ---------------- | -------- | ---------------------- |
| `input_dataset`  | `string` | Input HF dataset path  |
| `output_dataset` | `string` | Output HF dataset path |


#### Pipeline options


| Field                     | Default                              | Description                             |
| ------------------------- | ------------------------------------ | --------------------------------------- |
| `n_workers`               | `10`                                 | Concurrent annotation jobs              |
| `limit`                   | `null`                               | Max rows (applied before `failed_only`) |
| `failed_only`             | `false`                              | Failing samples only                    |
| `force_rewrite`           | `false`                              | Ignore checkpoint                       |
| `fixed_sample_cache_path` | `artifacts/cache/fixed_samples.json` | Stage-1 fix cache; **enabled by default**; `null` disables (FR-15 / §7.3) |


#### `agent_retries`


| Field                     | Default | Stage                                           |
| ------------------------- | ------- | ----------------------------------------------- |
| `fix_max_retries`         | `10`    | 1 — Fix producer ↔ Fix reviewer                 |
| `span_max_retries`        | `10`    | 2 — Span producer (LLM filter) ↔ Span reviewer  |
| `explanation_max_retries` | `10`    | 3 — Explanation producer ↔ Explanation reviewer |


#### `execution`

Reuses defection `ExecutionRunner`:


| Field               | Default                     |
| ------------------- | --------------------------- |
| `execution_timeout` | `120`                       |
| `workspace`         | `artifacts/workspace`       |
| `backend`           | `docker`                    |
| `image`             | `defection-runner:latest` |
| `memory`            | `1g`                        |
| `cpus`              | `"1"`                       |
| `network`           | `none`                      |


#### `llm`

Shared by all six LLM agents:


| Field                      | Default                         |
| -------------------------- | ------------------------------- |
| `llm_model`                | `gpt-oss-120b`                  |
| `max_tokens`               | `10000`                         |
| `openai.base_url`          | `http://127.0.0.1:8000/v1` |
| `openai.api_key_path`      | `secrets/openai_api_key`        |
| `openai.timeout_seconds`   | `600`                           |
| `openai.reasoning_effort`  | `low`                           |
| `openai.include_reasoning` | `false`                         |


---

## 7. Artifacts and persistence

### 7.1 Outputs per run

1. **Annotated HF dataset** at `output_dataset`.
2. `annotated.xlsx` at `<output_dataset>/annotated.xlsx` — one sheet, one row per item; serialize `defect_explanations`, `tokenized_sample`, `uncertainty_labels`, `prompt_tokens`, `input_ids` as JSON strings.
3. **Run log** at `artifacts/logs/<config-stem>-<timestamp>.txt`.

### 7.2 Checkpointing

- If output dataset exists, rows with a non-empty `annotated_sample` MUST be skipped.
- `--force-rewrite` or `force_rewrite: true` MUST re-annotate all selected rows.
- Checkpoint MUST occur after each row (or batch).

### 7.3 Fixed-sample cache

Fixed-sample caching is **optional but enabled by default**. Config default `fixed_sample_cache_path` is `artifacts/cache/fixed_samples.json`. Setting the path to `null` disables the cache.

When enabled, the pipeline MUST cache obtained fixed samples so Stage 1 work is not repeated on resume or re-runs of the same row. When disabled, Stage 1 always runs the Fix producer ↔ Fix reviewer loop (subject to §4.3.1).

**Obtain / store.** After Stage 1 locks a passing `fixed_sample` — Fix reviewer approval **or** `closest_gt` fallback with execution status `pass` (§4.3.1) — the pipeline MUST write an entry containing at least `fixed_sample`, `fixed_sample_execution`, `execution_status`, and `fix_review_feedback`. Non-passing locks MUST NOT be stored.

**Key.** Entries MUST be keyed by row identity: `dataset`, `task_id`, `model`, `target_language`, and `model_output` (so a changed failing sample does not reuse another fix).

**Load / reuse.** Before entering the Fix producer ↔ Fix reviewer loop, the pipeline MUST look up the cache. On a hit, it MUST skip the Fix producer and Fix reviewer, re-execute the cached `fixed_sample` via `ExecutionRunner`, and lock that pair for later stages. If re-execution does not pass, the pipeline MUST invalidate (delete) the entry and run Stage 1 normally.

**Scope.** The fixed-sample cache is independent of the annotated-dataset checkpoint (§7.2). `--force-rewrite` discards checkpoint skip for rows but MUST NOT by itself clear the fixed-sample cache; operators clear or point `fixed_sample_cache_path` elsewhere when a cold Stage 1 is required.

---

## 8. Agent specifications

### 8.1 Stage 1 — Fix producer

**Purpose:** produce a passing `fixed_sample` for a failing row.

**Input:** shared row input (§4.4). The Fix producer MUST NOT receive or use `closest_gt` (see §4.3.1).

**Prompt:** MUST include §3.2 (Fixed sample quality criteria) and instruct the model to produce a `fixed_sample` that satisfies every criterion. On retry, MUST also include reviewer `feedback` and the previous attempt.

**Procedure:**

1. If `fixed_sample_cache_path` is set, attempt a cache lookup per §7.3; on a valid hit, lock the cached pair and skip steps 2–4.
2. Derive `fixed_sample` from `model_output` and execution/test feedback only.
3. Execute via Docker runner → `fixed_sample_execution`.
4. Emit output for Fix reviewer.

On retry: incorporate reviewer `feedback` and previous attempt.

**After lock:** when the cache is enabled, persist the obtained passing `fixed_sample` / `fixed_sample_execution` per §7.3 (FR-15).

**Retry exhaustion:** see §4.3.1 (stage 1).

**Output JSON:**

```json
{"producer_analysis": "...", "fixed_sample": "..."}
```

### 8.2 Stage 1 — Fix reviewer

**Purpose:** validate `fixed_sample` against §3.2 before span production.

**Checks:**

1. `fixed_sample_execution` indicates all tests pass — else reject with suggestions.
2. Fix is a reasonable correction of `model_output`, not an unrelated rewrite — else reject.

**Output JSON:**

```json
{"approved": true, "feedback": ""}
```

On rejection, `feedback` MUST list concrete edit suggestions.

**Retry exhaustion / `closest_gt`:** see §4.3.1. The Fix reviewer does not apply the fallback; the pipeline does after the loop ends.

### 8.3 Stage 2 — Span production

Stage 2 has three parts. The **Span producer** is defined as the LLM filtering agent only (§8.3.2). Deterministic steps bookend the producer–reviewer loop.

#### 8.3.1 Preliminary spans *(deterministic pipeline step, not an agent)*

Runs **once** when entering Stage 2 after `fixed_sample` is locked (§4.3.2). The result is cached for the entire producer–reviewer loop and for §8.3.4.

1. Tokenize both samples with the row's model tokenizer using the **same call as §9.2**:
   ```python
   tokenizer(x, add_special_tokens=False, return_offsets_mapping=True)
   ```
   where `x` is `model_output` or `fixed_sample`. Diff MUST run on this tokenizer — otherwise preliminary span boundaries in stage 2 will not align with `uncertainty_labels` token boundaries in stage 4.
2. **Normalize whitespace-only tokens** on each side before diffing by applying **§9.4**. Without this, reformatting-only edits (extra spaces, indentation) produce spurious preliminary spans that needlessly burden the Span producer ↔ Span reviewer loop.
3. Compute a **Myers diff** over the two **normalized token sequences** from §9.4 using Python's built-in `difflib.SequenceMatcher` (e.g. `SequenceMatcher(a=failing_norm, b=fixed_norm).get_opcodes()`). Do not use a character-level or custom edit-distance implementation for this step. Map opcode ranges back to original token indices via the §9.4 index map, then to character spans via `return_offsets_mapping` from step 1. Opcodes that touch **only** whitespace placeholders MUST NOT emit preliminary tags (§9.4).
4. Map `SequenceMatcher` opcodes onto the failing sample:
   - **`replace`** (removal + insertion) → preliminary `<i_RWRT>…</i_RWRT>` over the removed failing tokens (replacement = inserted fixed tokens).
   - **`delete`** (pure deletion) → preliminary `<i_RWRT>…</i_RWRT>` over the deleted failing tokens, treated as a rewrite whose **fix is the empty string** (no `<i_INSRT>` tag).
   - **`insert`** (insertion only) → preliminary `<i_INSRT>…</i_INSRT>` on the anchor character (§2.3).
   - **`equal`** → no tag.
5. Assign temporary indices `i` in left-to-right diff order → **preliminary annotated sample**.

#### 8.3.2 Span producer *(LLM span filtering agent only)*

**Purpose:** propose which preliminary spans to drop. This agent is the Span producer; it does not generate preliminary spans and does not emit `annotated_sample`.

**Input:** shared row input + locked `fixed_sample`, `fixed_sample_execution` + preliminary annotated sample from §8.3.1.

**Prompt:** MUST **inline** (not merely cite) §3.3 pass/fail criteria **and** the full §3.3.1 taxonomy tables (unnecessary, necessary, and the independent-vs-dependent reorder ambiguous case). Instruct the model to output `spans_to_remove` such that every unnecessary span is listed and no necessary span is listed, using that taxonomy. The model MUST NOT add, move, rewrite, or invent tags — only list existing preliminary indices to drop. On retry, MUST include Span reviewer `feedback` and the previous `spans_to_remove` / `span_analysis`.

**LLM input:**


| Field                          | Source                          |
| ------------------------------ | ------------------------------- |
| Problem description            | `translated.prompt`             |
| Tests                          | `translated.tests`              |
| Annotated sample (preliminary) | §8.3.1 output                   |
| Failing sample execution       | `model_output_execution`        |
| Fixed sample                   | locked `fixed_sample`           |
| Fixed sample execution         | locked `fixed_sample_execution` |


**LLM task:** for each preliminary span, decide whether it is **necessary** to fix the sample (keep) or **unnecessary** (remove). Output only the indices to remove.

**LLM output JSON:**

```json
{
  "span_analysis": "Per-span assessment…",
  "spans_to_remove": [1, 3]
}
```

The Span producer MUST NOT output `annotated_sample` or suggest new spans.

#### 8.3.3 Span producer ↔ Span reviewer loop

Governed by **§4.3.2** (mid-loop) and **§4.3.1** (exhaustion). Summary:

1. Enter the loop with the preliminary annotated sample already computed **once** by §8.3.1 and cached.
2. Span producer (§8.3.2) emits `spans_to_remove` / `span_analysis`.
3. Span reviewer (§8.4) evaluates against §3.3 / §3.3.1.
4. On rejection: feed `feedback` back to the Span producer and re-run **only** the LLM filter. Preliminary spans (§8.3.1) MUST **not** be recomputed; indices in `spans_to_remove` remain relative to the cached preliminary sample.
5. On approval: run §8.3.4 once, then advance.
6. On `span_max_retries` exhaustion: apply §4.3.1 (stage 2) — §8.3.4 with the last `spans_to_remove` on the same cached preliminary sample.

#### 8.3.4 Span removal and re-indexing *(deterministic pipeline step, after loop exit)*

Runs once after the §8.3.3 loop exits — on reviewer approval, or on exhaustion per §4.3.1 — against the **cached** §8.3.1 preliminary sample. Uses the approved `spans_to_remove`, or the last attempt's `spans_to_remove` on exhaustion.

1. Remove every preliminary span whose index appears in that `spans_to_remove` from the cached §8.3.1 preliminary annotated sample (strip matching `<i_RWRT>` / `<i_INSRT>` tag pairs; restore untagged text).
2. Re-index surviving preliminary spans as global `<N_RWRT>` / `<N_INSRT>` tags in left-to-right order → `annotated_sample`.
3. Validate tag structure against §2.1, §2.4, §2.6.
4. Lock `annotated_sample` for stage 3.

**Stage 2 record fields** (assembled after §8.3.4):

```json
{
  "producer_analysis": "<span_analysis from Span producer>",
  "spans_removed": [1, 3],
  "annotated_sample": "..."
}
```

`annotated_sample` MUST be produced only by §8.3.4, not by the Span producer LLM.

### 8.4 Stage 2 — Span reviewer

**Purpose:** review the Span producer's filter decision only. The Span reviewer interacts with the Span producer (LLM filter) in a loop until approval or `span_max_retries`, per §4.3.2 / §4.3.1.

**Scope:** MUST check **only** the following against §3.3 / §3.3.1:

1. **Remove unnecessary** — every preliminary span that is not needed to fix the sample is listed in `spans_to_remove` (taxonomy: unnecessary table in §3.3.1).
2. **Keep necessary** — no span that is needed to fix the sample is listed in `spans_to_remove` (taxonomy: necessary table in §3.3.1).

When spans only reorder statements, apply the **independent-vs-dependent** ambiguous-case rule in §3.3.1.

The Span reviewer MUST NOT re-check tag stripping, re-indexing, or other structural markup properties of `annotated_sample` (those belong to §8.3.4).

**Prompt:** the Span reviewer prompt SHOULD inline §3.3 and §3.3.1 (same taxonomy as the Span producer) so judgments use the same classification guidance.

**Input:** preliminary annotated sample, locked `fixed_sample` / `fixed_sample_execution`, Span producer `span_analysis` and `spans_to_remove`.

**Output JSON:** `{"approved": bool, "feedback": string}` — on rejection, `feedback` MUST state which spans were wrongly kept or wrongly removed (citing taxonomy categories where helpful) so the Span producer can revise `spans_to_remove` on the next attempt.

### 8.5 Stage 3 — Explanation producer

**Purpose:** one explanation per defect tag.

**Input:** shared row input + locked `fixed_sample`, `annotated_sample`, `fixed_sample_execution`.

**Prompt:** MUST include §3.4 (Defect explanations quality criteria) — structure rules, per-explanation table, and examples — and instruct the model to produce `defect_explanations` that satisfy every criterion. On retry, MUST also include Explanation reviewer `feedback` (including per-defect edit suggestions) and the previous attempt.

**Procedure:**

1. Parse defect tags; confirm global indices.
2. Write one explanation per index → `defect_explanations`.
3. Emit for Explanation reviewer.

**Output JSON:**

```json
{"producer_analysis": "...", "defect_explanations": {"0": "...", "1": "..."}}
```

### 8.6 Stage 3 — Explanation reviewer

**Purpose:** validate explanation completeness and quality (§3.4).

**Checks:**

1. Structure: one non-empty sentence per tag, keys `0..K-1`, no extras.
2. Quality: core issue, clarity, brevity for every defect.
3. On failure: per-defect edit suggestions in `feedback`.

**Output JSON:** `{"approved": bool, "feedback": string}`.

### 8.7 Stage 4 — Postprocessor

**Purpose:** deterministic tokenization, uncertainty labeling, full-sequence fields, persistence.

**Procedure:**

1. Parse defect spans (§9.1).
2. Tokenize `model_output` → `tokenized_sample` + token spans (§9.2).
3. Assign `uncertainty_labels` (§9.3).
4. Build `question`, `reply`, `full_input`, `input_ids` (§5.3).
5. Compose output row with `annotator_analysis = ""`; checkpoint; export HF dataset and `annotated.xlsx` when complete.

---

## 9. Algorithms

### 9.1 Defect span parsing

**Precondition:** consistent line endings in `model_output` and `annotated_sample`.

Scan `annotated_sample` left-to-right with a tag parser. Maintain cursor `pos` into `model_output` (starts at `0`) and expected index `g` (starts at `0`).


| Tag                                  | Action                                                | Defect span               |
| ------------------------------------ | ----------------------------------------------------- | ------------------------- |
| `<N_RWRT>inner</N_RWRT>`             | Assert `N == g`; `g++`; advance `pos` by `len(inner)` | `[pos, pos + len(inner))` |
| `<N_INSRT>c</N_INSRT>` (`len(c)==1`) | Assert `N == g`; `g++`; advance `pos` by 1            | `[pos, pos + 1)`          |
| `<N_INSRT></N_INSRT>` (EOF)          | Assert `N == g`; `g++`                                | `[len, len)` zero-width   |
| Plain text `t`                       | Advance `pos` by `len(t)`                             | —                         |


Tag pattern: `<N>_(RWRT|INSRT)`. Indices MUST be ascending `0, 1, 2, …`.

**Post-parse assertions:**

- `pos == len(model_output)`
- Non-tag segments concatenate to `model_output`
- Tags well-formed, non-nested
- Defect-span invariants (§2.6)
- `g` matches `len(defect_explanations)`

On failure: raise validation error; do not emit labels.

### 9.2 Token span derivation

```python
tokenizer(model_output, add_special_tokens=False, return_offsets_mapping=True)
```

This is the same tokenizer call Stage 2 MUST use for the Myers token-sequence diff (§8.3.1), so defect spans and `uncertainty_labels` share aligned token boundaries. Stage 2 additionally applies §9.4 before `SequenceMatcher`; Stage 4 does **not** collapse whitespace when building `tokenized_sample` / `uncertainty_labels`.

- Drop spurious `(0, 0)` offsets unless they map to real positions.
- `tokenized_sample[i]` SHOULD equal `model_output[ts:te]` for token span `[ts, te)`.
- Error if a character is uncovered by token spans and overlaps a defect span.

### 9.3 Uncertainty label assignment

For each token `i` with span `[ts, te)`:

1. Find defect spans `[ds, de)` with `ts < de` and `ds < te`.
2. No overlap → label `0`.
3. Any Type 1 overlap → label `1` (wins ties).
4. Else any Type 2 overlap → label `2`.
5. Else → `0`.

**EOF zero-width Type 2:** set `uncertainty_labels[-1] = 2` when tokens non-empty.

**Validation:**

- `len(tokenized_sample) == len(uncertainty_labels)`
- Correct samples: all labels `0`
- Coverage: every non-zero-width defect span overlaps a token with matching label
- EOF coverage: last token labeled `2` for zero-width EOF Type 2

**Example:**

```
model_output:         "return x + y"
annotated_sample:     "return x <0_RWRT>+</0_RWRT> y"
defect_explanations:  {0: "Uses `+` instead of the required multiplication operator."}
Type 1 span:          [9, 10)  → "+"

tokenized (illustrative): ["return", "Ġx", "Ġ+", "Ġy"]
token spans:              [0,6),  [6,8), [8,10), [10,12)
uncertainty_labels:         0,      0,     1,      0
```

Tokenizer loading: use registry mapping for row `model` (e.g. `deepseek-coder-1.3b`).

### 9.4 Whitespace-token normalization (Stage 2 diff)

Canonical algorithm for §8.3.1 step 2. Applied independently to the failing-sample and fixed-sample tokenizations from:

```python
enc = tokenizer(x, add_special_tokens=False, return_offsets_mapping=True)
# enc.input_ids, enc.offset_mapping  — same call as §9.2
```

#### Definitions

Let `source` be the string `x` (`model_output` or `fixed_sample`).

A token `i` with offset `(ts, te)` is **whitespace-only** iff:

```text
te > ts  AND  source[ts:te] != ""  AND  all characters in source[ts:te] satisfy Unicode whitespace
```

In Python: `te > ts and source[ts:te].isspace()` (`str.isspace()` covers space, tab, newline, CR, and other Unicode `Z*` / line/paragraph separators). Do **not** classify by tokenizer display strings alone (e.g. `Ġ`); always use the offset-mapped substring of `source`.

Drop tokens with empty or spurious offsets `(0, 0)` that do not correspond to a real span in `source` (same rule as §9.2) before normalization.

Let `WS` be a fixed sentinel value used on **both** sides of the diff (e.g. the string `"\0WS"`). Any two whitespace runs MUST compare equal under `SequenceMatcher` via this shared sentinel.

#### Algorithm

```text
Input:
  source          : str
  offsets[0..n)   : list of (ts, te)   # from return_offsets_mapping
Output:
  norm[0..m)      : sequence for SequenceMatcher
  orig_range[0..m): each entry (lo, hi) is a half-open range of original token indices
                    that were collapsed into this norm entry

function is_ws(i):
  (ts, te) = offsets[i]
  return te > ts and source[ts:te].isspace()

function surface(i):
  (ts, te) = offsets[i]
  return source[ts:te]   # exact source slice; used for non-ws equality

norm ← []
orig_range ← []
i ← 0
while i < n:
  if is_ws(i):
    j ← i + 1
    while j < n and is_ws(j):
      j ← j + 1
    # Collapse consecutive whitespace-only tokens [i, j) into one placeholder.
    append WS to norm
    append (i, j) to orig_range
    i ← j
  else:
    append surface(i) to norm
    append (i, i + 1) to orig_range
    i ← i + 1
return norm, orig_range
```

#### Diff and tag emission rules

1. Run `SequenceMatcher(a=failing_norm, b=fixed_norm).get_opcodes()`.
2. For each opcode `(tag, i1, i2, j1, j2)` over **normalized** indices:
   - Expand to original token ranges via `orig_range` on each side (union of `[lo, hi)` for `k ∈ [i1, i2)` / `[j1, j2)`).
   - Let `content_a` be true iff some original failing token in that range is **not** whitespace-only; likewise `content_b` for the fixed side.
   - If `not content_a and not content_b`: **skip** (whitespace-only / reformatting) — emit **no** preliminary tag.
   - Otherwise map to tags per §8.3.1 step 4, using character spans from the **original** `offset_mapping` of non-whitespace failing tokens (and anchors for inserts). Whitespace-only reformatting MUST NOT emit preliminary defect tags.
3. Character offsets for tagging `model_output` MUST come from the original (pre-collapse) offset mapping. Normalization affects only the sequences fed to `SequenceMatcher`.

#### Example

```text
source A: "a+b"     tokens/offsets → ["a","+","b"]
source B: "a + b"   tokens/offsets → ["a"," ","+"," ","b"]  (spaces may be their own tokens)

After §9.4:
  norm A: ["a", "+", "b"]
  norm B: ["a", WS, "+", WS, "b"]

SequenceMatcher may still see insert of WS around "+"; those opcodes have
content_a=false and content_b=false on the WS-only sides → no preliminary tags.
Content tokens "a","+","b" remain equal → no spurious RWRT/INSRT from spacing alone.
```

---

## Appendix A: Visualizer extension

The defection visualizer SHOULD support `*-annotated` datasets:

**Additional columns:** `annotated_sample`, `fixed_sample`, `fixed_sample_execution`, `annotator_analysis`, `defect_explanations`, `fix_review_feedback`, `span_review_feedback`, `annotation_review_feedback`, `question`, `reply`, `full_input`.

**Uncertainty labels panel** (when `tokenized_sample` / `tokenized_full_sample` and `uncertainty_labels` present):

- Render each token as a rounded rectangle.
- Reduce horizontal gap between subword-continuation tokens of the same source span.
- Colors: `-100` (prompt) muted gray, `0` white, `1` yellow, `2` cyan, `3` red.

Modify: `visualize.py`, `src/defection/visualizer.html`.

---

## Appendix B: Implementation notes

Non-normative guidance for implementers:

- **Framework:** CrewAI for agent definitions; orchestration via custom Python workflow with direct LLM calls and JSON outputs — not `Crew`/`Task`/`kickoff()`.
- **Config validation:** mirror `defection_agents/config.py` Pydantic style in `annotation/annotation_pipeline/config.py`.
- **Execution:** reuse `ExecutionRunner` and `defection-runner:latest` Docker image.
- **Parallelism:** up to `n_workers` rows annotated concurrently (LLM, execution, postprocessing).
- **Producer prompts:** embed §3.2 / §3.3+§3.3.1 / §3.4 criteria in Fix producer, Span producer (LLM filter), and Explanation producer prompts respectively (FR-14). For the Span producer, **inline** the §3.3.1 taxonomy tables into the prompt text.
- **Stage 2 agents:** Span producer = LLM filter only; Span reviewer evaluates only necessary vs. unnecessary removals (using §3.3.1, especially the independent-vs-dependent reorder case). Mid-loop retries: §4.3.2 (reuse preliminary spans; re-run LLM only). Exhaustion: §4.3.1.
- **Feedback aggregation:** `annotation_review_feedback` SHOULD concatenate stage reviewer messages.

