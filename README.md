# Defection Multi-Agent Pipeline

Self-contained reproduction of the Defection data-collection pipeline as a
**CrewAI** multi-agent system.

## Validated Go dataset

The frozen `dsc_go_v11` release is published separately on Hugging Face:
[`DatapafOrg/dsc_go_validated_v11`](https://huggingface.co/datasets/DatapafOrg/dsc_go_validated_v11).
It contains 2,465 solutions for 493 HumanEval/MBPP tasks: 804 positive rows,
1,650 failing rows, and 11 timeout rows. Seventy source tasks were deliberately
excluded because Python↔Go equivalence could not be verified (62 tasks) or the
translation was not approved (8 tasks).

```python
from datasets import load_dataset

dataset = load_dataset("DatapafOrg/dsc_go_validated_v11", split="train")
```

The default Hugging Face revision is the compact release (about 34 MB to
download). The original 2 GB per-case audit remains available as revision
`full-audit-v11`:

```python
full_audit = load_dataset(
    "DatapafOrg/dsc_go_validated_v11",
    split="train",
    revision="full-audit-v11",
)
```

## Conda environment

```bash
conda activate agentic-defection
```

If the environment does not exist yet:

```bash
conda create -n agentic-defection python=3.11 -y
conda activate agentic-defection
pip install -r requirements.txt
pip install -e .
```

Or:

```bash
conda env create -f environment.yml
conda activate agentic-defection
pip install -e .
```

## Agents

| Agent | Model | Role |
|---|---|---|
| Translator | gpt-oss-120B (`openai.base_url`) | Translate prompt, solution, and tests |
| Translation reviewer | gpt-oss-120B | Visual sanity and Docker test pass for solution |
| Sampler | evaluated LLM via Ollama | Request hallucinated candidates |
| Sampling reviewer | gpt-oss-120B | Visual sanity and Docker test fail for candidate |
| Dataset composer | gpt-oss-120B | Build HF dataset rows |
| Dataset reviewer | gpt-oss-120B | Schema and entry validation |

## Workflow

1. **Translate and review loop** until the translation reviewer approves (max `agent_retries.translation_max_retries`, default **5**).
2. **Sample collection loop** gathers `k_samples` model outputs per task (default **10**), storing both passing and failing executions as separate Defection rows. Up to `n_workers` full sample jobs run in parallel (each job does generation, Sampler postprocessing, execution, and sampling review). **Every storeable sample** (passing or failing) must be approved by the sampling reviewer before it is kept. If the reviewer rejects an invalid Sampler transform, the same raw output is re-transformed and re-reviewed until the reviewer accepts or rejects for a non-Sampler reason. If `hallucinations_only` is enabled, passing samples are skipped and the loop keeps trying until it either collects enough accepted failing samples or hits `agent_retries.sampling_max_retries`.
3. **Compose and review** the HuggingFace dataset.

`closest_gt` comes only from **translated** original solutions.

Sampler assembly is agent-only and language-neutral. The orchestrator does not
rewrite candidates, remove language-specific functions, or apply hand-written
repair rules. A separate reviewer decides whether the Sampler stayed within its
allowed role, while execution records whether the resulting candidate works.

Every Python/Go-verified differential case is executed for every candidate,
even when the candidate already failed the translated aggregate tests. Per-case
results distinguish wrong values/errors from timeouts, and a panic in one Go
call is isolated so later cases still run.

Go differential cases run in separate processes with their own configurable
timeout (`differential_testing.case_timeout_seconds`). The audit also compares
arguments after each Python and Go call, so an unexpected in-place mutation is
reported as `input_mutation_mismatch` even when the return value is correct.

There is no deterministic language-specific fallback: if the Sampler agent is
unavailable, the attempt fails and its raw output/error remains in the audit
ledger. Partial `k_samples` publication is explicitly controlled by
`allow_partial_samples` and is enabled in the supplied Go configs.

## Run

Build the shared Docker runner from the repo root:

```bash
docker build -t defection-runner:latest .
```

Then:

```bash
conda activate agentic-defection
python run_sampling.py --config configs/sampling/dsc_python.yaml
# Force fresh translations (bypass cache reads):
python run_sampling.py --config configs/sampling/dsc_python.yaml --enforce_translation
# Override the number of stored samples per task:
python run_sampling.py --config configs/sampling/dsc_python.yaml --k-samples 20
# Store only hallucinated (non-passing) samples:
python run_sampling.py --config configs/sampling/dsc_python.yaml --hallucinations-only
# Embed detailed audit logs in dataset rows:
python run_sampling.py --config configs/sampling/dsc_python.yaml --save_audit_logs
```

`configs/sampling/dsc_go.yaml` has no dataset `limit` and therefore processes every
available HumanEval and MBPP task. `configs/sampling/test_go.yaml` keeps `limit: 1` for a
two-task smoke test.

### LiveCodeBench (functional)

LiveCodeBench functional (LeetCode) tasks ship without reference solutions, so
they are prepared once with gpt-oss-120B: a task is kept only when its
generated Python reference passes all public and private LiveCodeBench tests
in the Docker runner. `class Solution` methods become top-level functions.

```bash
python scripts/prepare_livecodebench.py --release release_v6   # writes artifacts/datasets/livecodebench_functional_release_v6.jsonl
python run_sampling.py --config configs/sampling/dsc_lcb_go.yaml
```

Preparation is resumable; tasks without a passing reference are logged to
`*.rejected.jsonl` and skipped on later runs (delete that file to retry them).

Pipeline outputs are written under `artifacts/` by default. The whole
`artifacts/` directory is ignored by git, so generated datasets, caches,
workspaces, logs, reports, and sidecar ledgers are not pushed to the repository.

API key resolution: `OPENAI_API_KEY` or `secrets/openai_api_key` under the
repo root (any key is accepted by the local gpt-oss endpoint).

Configured internal model endpoints:

- DeepSeek Coder 1.3B via Ollama: `http://127.0.0.1:11434`
  (`deepseek-coder:1.3b`).
- gpt-oss-120B via the OpenAI-compatible API:
  `http://127.0.0.1:8000/v1` (`gpt-oss-120b`).

## Output schema

Matches the current Defection HF schema, plus per-sample execution flags:

- `idx`, `run_id`, `model`, `dataset`, `task_id`
- `meta` (official Defection keys and `meta.translation` with filled user-message
  strings for `prompt_instructions`, `solution_instructions`, `test_instructions`)
- `solution_identity` (exact/normalized hashes and duplicate linkage)
- `go_ast_analysis` (standard-library `go/parser` structural comparison)
- `model_output`, `raw_model_output`, `closest_gt`
- `model_output_execution`, `model_output_execution_status`
- `closest_gt_execution`, `closest_gt_execution_status`
- `all_tries_correct` (bool; `true` when the stored sample itself passed tests)
- `hallucinated` (bool; `true` when the stored sample did not pass tests)
- `source_language`, `target_language`
- `original` / `translated` (each with `prompt`, `solution`, `tests`)
- `test_translation_audit` contains hashes of both test versions, source/target
  case facts, literal-coverage diagnostics, deterministic hard-gate results,
  and the reviewer's explicit original-to-translated case mapping
- `sampler_transformation_analysis` stores language-neutral hashes and the full
  textual diff from `raw_model_output` to the agent-produced `model_output`.
  It is an audit record, not a hand-written transformation gate.
- `candidate_policy_analysis` records that candidate policy is delegated to the
  agents; it contains no language-specific rejection rules.
- `differential_execution_status` and compact `differential_summary` report the
  candidate outcome, case counts, failure origins, reason codes, and error kinds.
  Full per-case payloads are kept outside the row-oriented release so the same
  test definitions are not duplicated for every sampled solution.
- `final_correctness_status` is `pass` only when both the translated original
  tests and the differential suite pass; `all_tries_correct` follows this final
  status rather than the original tests alone.
- `translation_review_feedback` (final approving note from the translation
  reviewer; empty when translation is skipped or unavailable from cache)
- `sampling_review_feedback` (final approving note from the sampling
  reviewer for every stored sample)

### Optional row-level audit logs

By default, row-level audit payloads that can make the dataset several GB larger
are compacted before saving. Run with `--save_audit_logs` to embed the detailed
audit payloads directly into every dataset row.

When `--save_audit_logs` is **not** set, these attributes keep only compact
validation summaries:

- `meta.translation`: `audit_saved: false` plus a message telling readers to
  rerun with `--save_audit_logs` for submitted translation prompts.
- `test_translation_audit`: `audit_saved`, `audit_version`, `mode`,
  `approved_by_static_gates`, `errors`, and `warnings`.
- `sampler_transformation_analysis`: `audit_saved`, `approved`, `mode`, and
  `reason_code`.
- `candidate_policy_analysis`: `audit_saved`, `approved`, `mode`, and
  `reason_code`.

When `--save_audit_logs` is set, those same attributes contain the full audit
objects:

- `meta.translation.system`: system prompt used for translation.
- `meta.translation.prompt_instructions`: filled prompt-translation user
  message submitted to the translator.
- `meta.translation.solution_instructions`: filled reference-solution
  translation user message submitted to the translator.
- `meta.translation.test_instructions`: filled test-translation user message
  submitted to the translator.
- `test_translation_audit.audit_version`: deterministic audit schema version.
- `test_translation_audit.original_tests_sha256` and
  `test_translation_audit.translated_tests_sha256`: hashes of source and target
  tests.
- `test_translation_audit.original_facts` and
  `test_translation_audit.translated_facts`: extracted source/target test-case
  facts used by static checks.
- `test_translation_audit.literal_coverage`: coverage diagnostics for literal
  values preserved from source tests.
- `test_translation_audit.errors` and `test_translation_audit.warnings`:
  deterministic static-gate diagnostics.
- `test_translation_audit.approved_by_static_gates`: whether deterministic test
  translation gates passed.
- `test_translation_audit.semantic_review`: reviewer verdict, feedback, and
  original-to-translated case mapping.
- `sampler_transformation_analysis`: hashes and the full textual diff from
  `raw_model_output` to `model_output`, plus the Sampler policy verdict.
- `candidate_policy_analysis`: agent-only candidate-policy verdict explaining
  whether candidate postprocessing stayed within the allowed role.

## Run provenance and strict resume

Each output dataset has five sibling sidecars:

- `<output>.run_manifest.json` stores the effective redacted configuration,
  code/config fingerprints, and `run_id`.
- `<output>.task_outcomes.jsonl` records complete, partial, skipped, failed,
  and checkpoint-skipped tasks, including structured reason codes.
- `<output>.sample_attempts.jsonl` records every transformed/reviewed sampling
  attempt, including discarded attempts, raw output, execution status, review
  decision, and structured reason code.
- `<output>.translation_attempts.jsonl` records every rejected and approved
  translation attempt, its execution result, translated artifacts, static test
  audit, semantic case mapping, feedback, and reason code.
- `<output>.test_cases.jsonl` stores every original, boundary, mutation, and
  fixed-seed fuzz input separately, including Python-oracle output, Go-reference
  output, and whether the behavior matched. Only matching cases are used to
  classify candidates.

Resume is strict: an existing output without a manifest, or an output whose
configuration/code fingerprint differs from the current run, is rejected. Use
a new `output_dataset` path instead of mixing experiments. Dataset schema
validation is a hard gate, and invalid new rows are rejected before checkpoint
storage.
