from __future__ import annotations


def fix_sample_quality_criteria() -> str:
    return """## Fixed sample quality criteria

| Criterion | Pass | Fail |
| --- | --- | --- |
| Test success | fixed_sample_execution reports all tests passed | Any test failure, error, or timeout |
| Relevance | Corrects model_output to address failure causes implied by the problem and test feedback | Unrelated rewrite, different algorithm, or solution to a different task |

fixed_sample MUST NOT contain defect tags. It MUST be derived from model_output only.
Do not rewrite the solution from scratch when smaller localized repairs would suffice.

If final_correctness_status is fail or timeout, passing only the basic execution feedback is
not enough: the repair must address the differential/final failure evidence. Do not approve
an unchanged or merely cosmetic fixed_sample for a final-failing row."""


def span_filtering_quality_criteria() -> str:
    return """## Span filtering quality criteria

Your job is to remove **only syntactic-difference spans** from the preliminary annotated sample.

A **syntactic-difference span** is a preliminary tag whose model_output text differs from the
corresponding fixed_sample text only by formatting or equivalent surface syntax. These spans MUST
be listed in spans_to_remove.

A **semantic defect span** changes program behavior, fixes a failing test, or inserts/deletes
substantive code. These spans MUST NOT be listed in spans_to_remove.

You MUST NOT add, move, rewrite, or invent spans — only select which existing preliminary indices to drop.

### Syntactic-difference spans (MUST remove)

| Category | Description | Example (model → fixed) |
| --- | --- | --- |
| Whitespace / line breaks | Spacing, indentation, or newline-only differences | `a+b` → `a + b`; newline before `elif` when fixed adds code on same line |
| Operator spacing | Same operators with different surrounding spaces | `n//2` → `n // 2`; `3*n` → `3 * n` |
| Identifier rename | Different local names with the same binding role | comprehension `n` → `x` when both are loop variables |
| Equivalent literal form | Same value, different representation | `0x10` → `16` |
| Cosmetic operator form | Semantically identical operator rewrite | `not (a == b)` → `a != b` |

Do NOT treat public API changes as cosmetic. Function names, exported identifiers, arity,
required parameter names used by callers, return shape, and required top-level definitions
are semantic when tests or the task interface depend on them.

### Semantic defect spans (MUST keep)

| Category | Description | Example |
| --- | --- | --- |
| Wrong operator/operand | Changes program behavior on some input | `+` → `*` |
| Off-by-one / boundary | Changes which values satisfy a condition | `<` → `<=` |
| Missing statement / insertion | Absent code required for correct control/data flow | `return sequence` → `return sequence + [1]` |
| Wrong variable reference | References a different variable than intended | using outer `n` instead of loop variable |
| Control-flow change | Changes branching/looping behavior | added/removed `else` branch |
| Logic repair | Any change required to make tests pass beyond formatting | replacing wrong algorithm step |
| Public API / signature repair | Fixes the callable interface expected by tests | wrong function name, missing parameter, wrong exported identifier |

When unsure, keep the span. Only remove spans that are clearly syntactic differences relative to fixed_sample.
For final-failing rows, if removing a span would leave no defect spans, that is only valid when
model_output and fixed_sample are behaviorally equivalent and the final failure evidence is
known to be unrelated to the code difference."""


def defect_explanation_quality_criteria() -> str:
    return """## Defect explanations quality criteria

Structure:
- Use the List of defects in the prompt as the authoritative defect inventory.
- Write exactly one non-empty explanation per defect listed there.
- Keys MUST be contiguous integers 0..K-1 matching the defect indices in that list.
- When one tag covers multiple related issues from a single diff opcode, the explanation covers that whole span.

Per-explanation quality:

| Criterion | Pass | Fail |
| --- | --- | --- |
| Core issue | Names the actual mistake (wrong operator, missing statement, wrong variable, etc.) | Vague, off-topic, or unrelated to the defect span |
| Clarity | Unambiguous to a developer reading only the explanation | Jargon-heavy, ambiguous pronouns, or requires reading closest_gt |
| Brevity | One short sentence; every word earns its place | Multi-sentence, verbose, or repeats code already visible in the tag |

Examples:

| Index | Tag | Good | Bad (why) |
| --- | --- | --- | --- |
| 0 | <0_RWRT>+</0_RWRT> | Uses `+` instead of the required multiplication operator. | "The code is wrong." (vague) |
| 0 | <0_INSRT>x</0_INSRT> | Missing `return` statement before `x`. | "Should return x…" (includes fix, not defect) |
| 1 | <1_RWRT>0</1_RWRT> | Compares to `0` instead of checking odd parity. | Overlong multi-clause sentence |

Explanations MUST state what is wrong, not how to fix it."""


def code_cleaning_quality_criteria(*, field_name: str) -> str:
    return f"""## Code cleaning quality criteria ({field_name})

Remove **only** non-executable noise from {field_name}:

| Allowed to remove | Examples |
| --- | --- |
| Comments | `# ...`, `// ...`, block comments |
| Docstrings | Module/class/function docstrings, including doctest-style examples embedded in docstrings |
| Demo blocks | `if __name__ == "__main__":` demo harnesses, example usage blocks, sample I/O prints |

| MUST NOT remove or alter | Examples |
| --- | --- |
| Executable statements | assignments, returns, control flow, function bodies |
| Imports required for the solution | `import`, `from ... import` |
| Test-relevant logic | anything that changes runtime behavior on the task tests |

The cleaned {field_name} MUST preserve the program behavior of the input on all task tests.
Do not reformat, rename variables, or repair defects while cleaning."""
