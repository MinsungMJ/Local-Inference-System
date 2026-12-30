# LIS Verify Golden Workflows

- Milestone: Pass 5 M4
- Status: Implemented
- Golden manifest: `lis.public_model_golden/v1`
- Expected public-model result: `PASS` under strict policy

M4 provides two repeatable gates. Pull requests run the offline, model-free
seeded demonstration and require the expected `REGRESSION`/exit 4 result. A
separate scheduled, manual, or release workflow runs a real scalar-versus-
optimized backend comparison over a pinned public model and requires
`PASS`/exit 0.

## Public model identity

The repository stores no model weights. The packaged canonical manifest names
[`HuggingFaceTB/SmolLM2-135M`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M),
whose upstream model page declares Apache-2.0, at immutable revision:

```text
28e66ca6931668447a3bac213f23d990ad3b0e2b
```

Required material is exactly:

| File | Bytes | SHA-256 |
|---|---:|---|
| `config.json` | 704 | `1d556eab73b69c7f11f64c557a2f9c6f440bd4c6b89bb2584a6b498c92603843` |
| `model.safetensors` | 269,060,552 | `80521b40281d6ce74e35c9282c22539e75aa0ac8578892b2a59955ef78d55da1` |

The configuration is `LlamaForCausalLM`, model type `llama`, uniform BF16,
plain RoPE, one merged safetensors file, tied embeddings, and an 8192-token
maximum context. The gate uses `plain_rope_llama_direct_token_v2`, with 32
direct token IDs from 17 through 48 in ascending order, context 128, batch one,
eight generated tokens, and one runtime thread. The input identity is
`sha256:6163b90b5e861450e190a5a800ec0dd9b394c64436bbbf9bda33cd0edefccfaf`.
No tokenizer download or chat template is involved. A full run now computes
39 positions (0 through 38) instead of 8. LIS feeds only the first seven
generated tokens back into the model. The scalar backend takes several times
longer on large models.

The model-readiness run validated this material against LIS revision
`b9a779221ea3f3696e17b27f29e3b5c3c050215c`, version `0.2.0a1`, and production
source identity
`sha256:7d6ac0be7753ffd91839269d3ec7b755782a39cb0e227955d8db4e7d2cfa0006`.
The packaged manifest identity is
`sha256:ff6cfa37db471c66600e1913f25899607ff2103fed8c1f0fea80b9334fc5c064`.

## Explicit local preparation

Acquisition is always a visible operator or CI step. Neither `lis-verify` nor
`make verify-diff` accesses the network.

```bash
MODEL_DIR=/path/to/frozen-smollm2-135m
mkdir -p "$MODEL_DIR"

curl --fail --location \
  --output "$MODEL_DIR/config.json" \
  https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/28e66ca6931668447a3bac213f23d990ad3b0e2b/config.json

curl --fail --location \
  --output "$MODEL_DIR/model.safetensors" \
  https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/28e66ca6931668447a3bac213f23d990ad3b0e2b/model.safetensors

PYTHONPATH=tools python -m lis_verify.golden --model "$MODEL_DIR"
```

The validator rejects mutable URLs in the manifest, unknown fields,
noncanonical JSON, unsafe paths, symlinks, owner mismatch, wrong size or hash,
and configuration drift. Missing material fails clearly; it is never resolved
through a private fallback path.

## Run the strict gate

```bash
make verify-diff \
  VERIFY_MODEL="$MODEL_DIR" \
  VERIFY_DIFF_OUT_DIR=.lis/verify \
  VERIFY_STAGE_TIMEOUT_SECONDS=600
```

The reference side must resolve to the scalar `reference` backend. This v1
manifest requires the candidate to resolve to AVX2. If the host lacks that path,
the canonical semantic verdict remains `UNSUPPORTED`, while strict policy exits
6. Identical reference and candidate backend identities can never pass.

`PASS` means both paths selected the same eight token IDs for this input.
Both decode traces must be valid. The report explicitly states that scores
were not compared because the backends differ. A pass cannot establish equal
scores, tensor equality, numeric confirmation, or whole-runtime equivalence.
For a `runtime` comparison on the same backend, a pass also requires exact
agreement on all five candidate IDs and raw scores in order at every step.
With equal selected tokens, any such difference gives `INCONCLUSIVE` (exit 3).

## CI evidence and limits

Both workflows freeze a private acceptance manifest after proving the tracked
source clean. That authority binds the source revision/tree, dependency input,
and workflow/Make command files. Each LIS Verify report is marked
`verification_acceptance`; a debug-classified report cannot satisfy the CI
consumer.

The consumer validates the canonical report, its deterministic Markdown
projection, the append-only ledger, verdict/exit policy, cleanup, and artifact
identities. The golden path additionally checks exact model/config/input
identities and distinct backend identities. It writes a bounded Actions step
summary and uploads the report, summary, ledger, and acceptance manifest.

Each piece of evidence proves a different thing, so none replaces another:

| Evidence | Made | Proves | Does not prove |
|---|---|---|---|
| Acceptance manifest | Before the build | The commit had no tracked changes. Records the commit, production source, `pyproject.toml`, `tools/requirements.txt`, and the workflow and Makefile. | Which binary, model, or settings ran |
| Build sidecar `<binary>.lis-build.json` | By the build | Which source, compiler, flags, and SIMD setting the builder recorded for exactly these binary bytes. A changed binary, or a sidecar left from an older one, is rejected. | That the compiler is trustworthy. A sidecar is a record, not a signature. |
| Report, summary, and ledger | By the run | Which source, binary, model, config, input, and backend each side used, and the verdict and cleanup result. In an acceptance run the candidate's sidecar must name the source in the acceptance manifest, or the run stops. | In an ordinary run, that the source was a clean commit |
| `ci_gate.py` | After the run | The files above are private and unchanged in form, agree with each other and with the observed exit code, and the source still matches the acceptance manifest. For the public model it also checks the model, config, input, and backend identities. | Anything about inputs that it does not receive |

The gate checks the commit and source again, but only compares the dependency and
command digests of the manifest in form. It relies on the clean commit for those
files, and they are recorded for later inspection.

The PR job is limited to 15 minutes. The public-model job is limited to 30
minutes, requires at least 2 GiB free disk before acquisition, bounds each
download to its exact manifest size and time window, uses one inference thread,
sets a 600-second stage timeout, and retains uploaded evidence for 30 days.
Model acquisition has no silent retry.

## Baseline updates

A baseline change is never automatic. A reviewed change must update the
canonical manifest and the immutable URLs in the public-model workflow, then
re-run material validation, focused adversarial tests, the full test suite, and
a clean one-shot golden acceptance. The diff must explain the license,
revision, file hashes and sizes, configuration boundary, expected semantic
result, and newly validated LIS identity. Updating only an expected verdict or
weakening the optimized-backend condition is prohibited.
