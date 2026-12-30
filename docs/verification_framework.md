# Verification Framework

LIS verification is a documented, repeatable engineering surface. It does not
change inference semantics, add decode policy, introduce new model families, or
expand precision behavior. The CPU reference path remains the correctness
baseline; optimized and precision-aware paths must either match it under the
documented policy or report a documented unsupported result.

## Verification Layers

| Layer | Entry Point | Purpose | Routine |
|---|---|---|---|
| Kernel verification | `make verify-kernels` | Compare backend kernel outputs against the reference behavior at focused shapes. The initial implementation reuses `srcs/libs/test_cpu_avx`, but the entry point is intentionally backend-neutral so future non-SIMD kernel checks can live under the same target. | Yes |
| Independent golden | `srcs/libs/test_golden` | Compare every prefill and decode logit of a tiny two-layer Llama (F32, F16, BF16) and Qwen3 (BF16) models with values from `tests/golden/generate_golden.py`, which shares no code with LIS. Covers both CPU backends, one and three threads, and eps `1e-6`, `1e-5`, and `1.0`. Also checks that prefill computes logits once and leaves the same KV cache as decoding the same tokens, with separate and tied output weights. | Yes, through `make test` |
| Driver internals | `srcs/libs/test_driver_internals` | Compare token selection and top-k with a direct implementation on random inputs, change files while they are fingerprinted, and check the performance formulas with fixed times. | Yes, through `make test` |
| Build transitions | `make verify-build-transitions` | Rebuild temporary copies across SIMD, flag, and revision changes and confirm that the binary and its provenance sidecar match the requested settings. | Yes, through `make test` |
| CLI regression | `make verify-cli` | Reuse the existing bounded CLI integration tests, including diagnostics and end-to-end validation fixtures. | Yes |
| LIS Verify differential gate | `make verify-diff` | Run the strict source-bound backend workflow over an explicitly supplied local golden-compatible model. Reference fallback cannot satisfy the optimized gate. | Public-model nightly/release |
| Token parity | `make verify-token-parity` | Run a fixed Llama-family prompt through the reference path and the default dispatch path, then compare the exact generated token ID sequence. The harness writes a verification snapshot JSON that embeds both core run reports. Requires the documented local model artifacts. | Model-backed routine |
| Performance smoke | `make verify-perf-smoke` | Exercise the existing perf parser on a tiny default-dispatch run and write CSV/Markdown plus a bounded benchmark snapshot JSON reusing the core run-report contract. This is protocol verification, not a benchmark expansion. | Optional |

`make verify` runs the no-model routine checks: `verify-kernels` and
`verify-cli`. Model-backed parity and perf smoke checks are separate because
they require local HuggingFace artifacts and can be slow on the scalar reference
path.

## Result Classes

Verification results must be classified with one of these meanings:

| Result Class | Meaning |
|---|---|
| `pass` | The check completed and satisfied the documented comparison policy. |
| `documented_unsupported` | The requested artifact, backend, or runtime path is outside the current LIS support envelope. This is not a regression. |
| `numeric_regression` | A kernel or numeric comparison exceeded the active tolerance policy. |
| `token_parity_regression` | A selected fixed-prompt case produced a different generated token ID sequence between the reference path and the path under test. |
| `benchmark_protocol_regression` | A performance/profiling check failed to emit or parse the expected protocol lines, or a documented regression threshold failed in later authorized work. |
| `harness_configuration_error` | The verification command could not run because of missing files, missing binaries, malformed arguments, or other harness setup problems. |

Unsupported scope and harness configuration errors must not be reported as
generic correctness failures. The output should make it clear whether to fix
LIS behavior, install/provide artifacts, or skip an unsupported path.

## Numeric Policy

For `lis-verify`, a selected-token difference gives `REGRESSION`. When tokens
match, runs on the same backend must agree exactly on the ordered top-five
candidate IDs and raw scores for `PASS`. A difference gives `INCONCLUSIVE`
(exit 3) for review. Across backends, `PASS` covers the observed selected
tokens only and the report says that scores were not compared. Neither
result proves equivalence of full logits or internal tensors.

Kernel-level comparisons use the active kernel suite's documented tolerance.
The current initial kernel-verification implementation is the reference-vs-AVX
suite:

- absolute tolerance: `1e-6`
- relative tolerance: `1e-4`
- reduction-noise cap: up to 2% of outputs may exceed the pointwise gate for
  lane-parallel reduction shapes where the difference is documented as valid
  IEEE-754 rounding-order drift

Future kernel checks may add tighter or different tolerances only when the
kernel contract justifies them and the policy is documented next to the check.
Exact token parity supersedes acceptable numeric noise: if a tolerated numeric
diff changes greedy token selection in a selected parity case, the result is a
token-parity regression and the kernel/path must be investigated.

## Tokenizer Reference IDs

`make verify-tokenizer-ids` compares LIS token IDs with IDs recorded from the
HuggingFace `tokenizers` library. It needs a Llama 3 and a Qwen3
`tokenizer.json`; the recorded inputs are synthetic. See
[the tokenizer scope](hf_tokenizer_compat.md#reference-ids).

## Independent Golden

Backend comparisons cannot detect a mistake that both backends share. The
golden suite can, because its expected values come from a separate
standard-library Python implementation of the published Llama and Qwen3
definitions.

- A value matches when `abs(a - b) <= 1e-6 + 1e-4 * max(abs(a), abs(b))`.
  There is no allowance for a share of mismatching values.
- The header also holds the results of deliberately wrong models: each norm
  site ignoring eps, a wrong KV-head mapping, swapped RoPE positions, a missing
  causal mask, KV storage that rounds to nearest, and missing Q/K norms. The suite fails if LIS matches one of them.
- `make verify-golden-source` recomputes the values and compares them with the
  committed header. Never regenerate the header to make a failing LIS test
  pass; change it only when the model definition or the calculator is wrong.
- This is a definition-level check on a tiny synthetic model. It is not a claim
  of parity with HuggingFace output on real models.

| Fixture property | Value |
|---|---|
| Models | Two layers, vocabulary 11. Llama in F32, F16, and BF16; Qwen3 in BF16 with projection widths that differ from `hidden_size` |
| Weights | Integer formulas in `weight`, repeated in `test_golden.c`. No model file is involved |
| Input | Six token IDs per model: four prefilled, two decoded one at a time |
| Generator | `tests/golden/generate_golden.py`, Python standard library only (made with Python 3.12) |
| Arithmetic | Double precision with exactly rounded sums, over the whole sequence at once |
| Storage step | F16 and BF16 keys and values round toward zero, and small F16 values become zero, as in `docs/precision_policy.md` |
| Tolerance | The same formula for all dtypes; no dtype has a wider limit |
| Usage rights | Synthetic data written for this repository, under its license |
| Fixture | `tests/golden/golden_data.h` |

The generator refuses a fixture in which any stored key or value lies so close
to a rounding step that normal FP32 error could change the stored value.

## Token-Parity Case

The initial bounded token-parity fixture lives in
`tests/verification/run_token_parity.py` and is exposed through
`make verify-token-parity`.

Defaults:

- `make verify-token-parity` requires `VERIFY_MODEL`. Set:
  `VERIFY_MODEL=/path/to/plain-rope-llama`
- config: `VERIFY_CONFIG=/path/to/config.json` (defaults to
  `$(VERIFY_MODEL)/config.json` when `VERIFY_MODEL` is set)
- tokenizer: `VERIFY_HF_TOKENIZER=/path/to/tokenizer.json` (defaults to
  `$(VERIFY_MODEL)/tokenizer.json` when `VERIFY_MODEL` is set)
- prompt: `"Write one short sentence about the sea."`
- context: `128`
- batch: `1`
- generate: `8`
- threads: `1`

`make verify` is the routine no-model gate. Model-backed parity and perf smoke
checks are optional local/manual gates because they require local HuggingFace
artifacts and can be slow on the scalar reference path.

The harness runs two paths:

1. reference path: `LIS_SIMD=0`
2. candidate path: default dispatch with `LIS_SIMD` unset

Both runs request `--report-json` and compare the emitted
`report.selected_token_ids` arrays for exact equality. The harness reads the
observed backend from `manifest.backend.name` in each run report and writes a
verification snapshot JSON that embeds both run reports. If the candidate path
resolves to `reference`, the result is `documented_unsupported` for
optimized-backend parity on that host rather than a false optimized-path pass.

## Backend And Path Observability

Verification still uses existing LIS stderr conventions where appropriate. The
CLI already emits:

```text
lis: simd backend=reference|avx2|avx512
```

when `--diagnostics` or `--perf` is enabled. Verification does not add a logging or
telemetry subsystem. Verification and benchmark snapshots also carry
the resolved backend in the embedded core run report, so backend/path
observability no longer depends only on parsing stderr.

## Entry Point Details

```sh
make verify
make verify-kernels
make verify-cli
make verify-diff VERIFY_MODEL=/path/to/frozen-golden-model
make verify-token-parity
make verify-qwen3-sanity
make verify-perf-smoke
```

`verify-perf-smoke` runs a tiny default-dispatch perf matrix cell and writes
scratch artifacts under `tests/verification/`, including
`perf_smoke.csv`, `perf_smoke.md`, and `perf_smoke.json`. It exists to verify
protocol and backend/path capture, not to establish performance claims.

## Extension Discipline

Precision-aware runtime checks and Qwen3 Dense support must reuse this
classification and entry-point discipline. Those areas may add cases under the
existing layers, but they should not redefine the core result classes,
observability rules, or fixture-vs-deferred-work separation established here.

For precision policy specifically, `make verify` remains the routine no-model gate,
`make verify-kernels` is the routine precision-aware numeric/kernel gate, and
`make verify-token-parity` is a stronger, slower, model-backed release validation
gate. Precision unsupported scope, such as mixed per-tensor dtype artifacts, is
reported as `documented_unsupported`; numeric drift and token changes map to
`numeric_regression` and `token_parity_regression` respectively.

For Qwen3 Dense support, `make verify` remains the routine no-model gate. `make
verify-qwen3-sanity` is a stronger, slower, model-backed release validation gate
for the documented Qwen3 Dense path. It requires `VERIFY_QWEN3_MODEL`; set:
`VERIFY_QWEN3_MODEL=/path/to/qwen3-dense`.
It uses direct token IDs, records the artifact/family path, writes a verification
snapshot JSON reusing the core run report, and requires bounded Qwen3-specific
checkpoint evidence without adding chat-template/Jinja scope.

## Framework Non-Goals

- The verification framework does not own precision semantics or
  Qwen3 model-family semantics; those areas plug model-backed cases into the
  existing result-class and entry-point discipline.
- No new serving/API surface.
- No decode-policy, sampling, prompt-template, tokenizer, loader, KV-cache, or
  inference-semantic changes from verification entry points themselves.
- No broad prompt-quality evaluation suite.
- No telemetry platform or new benchmark framework.

The approved design contract for differential verification is documented in
`docs/differential_verification.md`. Passes 0–4 are implemented as bounded
diagnostic library and artifact surfaces. The customer-facing LIS Verify
contract is frozen in `docs/lis_verify_contract.md`. Its M1 installable CLI,
unified report model/production, state-machine orchestration spine, private
workspace/ledger, deterministic renderers, and bounded execution primitives are
implemented. The M2 seeded `demo` adapter exercises Pass 0–4 through the unified
report. M3 adds source-bound real backend/runtime adapters and the forced-prefix
reproduction channel. M4 adds `verify-diff`, a pinned SmolLM2-135M manifest,
model-free pull-request evidence upload, and a scheduled/release public-model
acceptance workflow.
