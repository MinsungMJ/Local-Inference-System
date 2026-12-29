from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

from lis_verify.execution import ExecutionResult
from lis_verify.orchestrator import AcceptanceManifest, CommandRequest
from lis_verify.product_contract import CustomerVerdict, StageState
from lis_verify.real import run_real
from lis_verify.real_execution import RealExecutionError
from lis_verify.real_pipeline import _validate_acceptance_candidate
from lis_verify.provenance import sidecar_path
from tools.tests.real_execution_test_support import (
    SeededMismatchExecutor,
    write_dense_llama,
    write_fake_binary,
    write_tiny_llama,
)


ROOT = Path(__file__).resolve().parents[2]
BINARY = ROOT / "srcs" / "libs" / "lis"
STAGE_CONTRACT = json.loads(
    (
        ROOT
        / "tools"
        / "test_fixtures"
        / "lis_verify_contract"
        / "stage_state_transitions_v1.json"
    ).read_text(encoding="utf-8")
)
CROSS_BACKEND_NOT_APPLICABLE = STAGE_CONTRACT["cross_backend_mismatch_not_applicable"]
FIRST_TOKEN_NOT_APPLICABLE = STAGE_CONTRACT["first_token_mismatch_not_applicable"]


class TimeoutExecutor:
    def __init__(self):
        self.calls = 0

    def run(self, argv, **kwargs):
        self.calls += 1
        return ExecutionResult("timeout", -15, b"", b"", timed_out=True)


class InterruptedExecutor:
    def __init__(self):
        self.calls = 0

    def run(self, argv, **kwargs):
        self.calls += 1
        return ExecutionResult(
            "interrupted",
            -15,
            b"",
            b"",
            interrupted_signal="SIGTERM",
        )


class BinaryTamperExecutor(SeededMismatchExecutor):
    def run(self, argv, **kwargs):
        result = super().run(argv, **kwargs)
        if self.calls == 1:
            binary = Path(argv[0])
            binary.write_bytes(binary.read_bytes() + b"tampered")
        return result


class RecaptureBoundaryDriftExecutor(SeededMismatchExecutor):
    def run(self, argv, **kwargs):
        result = super().run(argv, **kwargs)
        if self.calls == 6:
            report_path = Path(argv[argv.index("--report-json") + 1])
            raw = json.loads(report_path.read_text(encoding="utf-8"))
            raw["report"]["selected_token_ids"] = [0, 1, 0, 1, 0, 1, 2, 0]
            report_path.write_text(
                json.dumps(raw, separators=(",", ":"), sort_keys=True),
                encoding="utf-8",
            )
        return result


class ReusedArtifactSetExecutor(SeededMismatchExecutor):
    def __init__(self):
        super().__init__()
        self.first_artifact_set = None

    def run(self, argv, **kwargs):
        result = super().run(argv, **kwargs)
        report_path = Path(argv[argv.index("--report-json") + 1])
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        if self.first_artifact_set is None:
            self.first_artifact_set = raw["artifact_set_id"]
        elif self.calls == 2:
            raw["artifact_set_id"] = self.first_artifact_set
            report_path.write_text(
                json.dumps(raw, separators=(",", ":"), sort_keys=True),
                encoding="utf-8",
            )
        return result


class StepZeroMismatchExecutor(SeededMismatchExecutor):
    def __init__(self):
        super().__init__()
        self.forced_binding_calls = 0

    def run(self, argv, **kwargs):
        if "--forced-prefix-binding-json" in argv:
            self.forced_binding_calls += 1
        result = super().run(argv, **kwargs)
        report_path = Path(argv[argv.index("--report-json") + 1])
        raw = json.loads(report_path.read_text(encoding="utf-8"))
        candidate = "candidate" in Path(argv[0]).name
        selected = [1 if candidate else 0, 1, 2, 0, 1, 2, 0, 1]
        raw["report"]["selected_token_ids"] = selected
        raw["report"]["selected_token_count"] = len(selected)
        report_path.write_text(
            json.dumps(raw, separators=(",", ":"), sort_keys=True),
            encoding="utf-8",
        )
        return result


def built_binary_available() -> bool:
    return BINARY.is_file() and sidecar_path(BINARY).is_file()


class TestRealAdapter(unittest.TestCase):
    def test_missing_model_produces_canonical_unsupported_report(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = run_real(
                CommandRequest(
                    mode="backend",
                    model=root / "missing-model",
                    output_root=root / "verify",
                    require_supported=True,
                )
            )
        self.assertEqual(result.report.verdict, CustomerVerdict.UNSUPPORTED)
        self.assertEqual(result.exit_code, 6)
        self.assertEqual(result.report.stages[0].state, StageState.FAILED)

    @unittest.skipUnless(built_binary_available(), "built LIS binary required")
    def test_actual_backend_equal_path_is_report_first_and_private(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model")
            result = run_real(
                CommandRequest(
                    mode="backend",
                    model=model,
                    output_root=root / "verify",
                )
            )
            self.assertIn(
                result.report.verdict,
                {CustomerVerdict.PASS, CustomerVerdict.UNSUPPORTED},
            )
            self.assertEqual(result.report_path.stat().st_mode & 0o777, 0o600)
            self.assertFalse((result.report_path.parent / "runtime").exists())
            raw = result.report.to_json_bytes()
            self.assertNotIn(os.fsencode(model), raw)
            if result.report.verdict == CustomerVerdict.PASS:
                self.assertEqual(result.report.to_dict()["token_comparison"]["status"], "equal")
                self.assertTrue(
                    all(
                        stage.state == StageState.NOT_APPLICABLE
                        for stage in result.report.stages[5:10]
                    )
                )

    @unittest.skipUnless(built_binary_available(), "built LIS binary required")
    def test_timeout_is_inconclusive_and_is_not_retried(self):
        fake = TimeoutExecutor()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model")
            result = run_real(
                CommandRequest(
                    mode="backend",
                    model=model,
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self.assertEqual(fake.calls, 1)
        self.assertEqual(result.report.verdict, CustomerVerdict.INCONCLUSIVE)
        self.assertEqual(result.exit_code, 3)
        self.assertEqual(
            result.report.stages[1].state,
            StageState.FAILED,
        )

    @unittest.skipUnless(built_binary_available(), "built LIS binary required")
    def test_handled_signal_preserves_exit_code_and_is_not_retried(self):
        fake = InterruptedExecutor()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model")
            result = run_real(
                CommandRequest(
                    mode="backend",
                    model=model,
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self.assertEqual(fake.calls, 1)
        self.assertEqual(result.report.verdict, CustomerVerdict.INCONCLUSIVE)
        self.assertEqual(result.exit_code, 143)

    @unittest.skipUnless(built_binary_available(), "built LIS binary required")
    def test_backend_reference_fallback_cannot_be_reported_as_pass(self):
        fake = SeededMismatchExecutor()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model")
            result = run_real(
                CommandRequest(
                    mode="backend",
                    model=model,
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self.assertEqual(fake.calls, 2)
        self.assertEqual(result.report.verdict, CustomerVerdict.UNSUPPORTED)
        self.assertEqual(result.report.stages[2].state, StageState.FAILED)

    @unittest.skipUnless(built_binary_available(), "built LIS binary required")
    def test_runtime_rejects_one_binary_masquerading_as_two_roles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model")
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=model,
                    reference_bin=BINARY,
                    candidate_bin=BINARY,
                    output_root=root / "verify",
                    require_supported=True,
                )
            )
        self.assertEqual(result.report.verdict, CustomerVerdict.UNSUPPORTED)
        self.assertEqual(result.exit_code, 6)

    def test_missing_provenance_is_inconclusive(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model")
            reference = write_fake_binary(root / "reference-lis", "reference")
            candidate = write_fake_binary(root / "candidate-lis", "candidate")
            sidecar_path(candidate).unlink()
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=model,
                    reference_bin=reference,
                    candidate_bin=candidate,
                    output_root=root / "verify",
                ),
                executor=SeededMismatchExecutor(),
            )
        self.assertEqual(result.report.verdict, CustomerVerdict.INCONCLUSIVE)
        self.assertEqual(result.exit_code, 3)
        self.assertEqual(result.report.stages[0].state, StageState.FAILED)

    def test_malformed_provenance_is_an_integrity_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model")
            reference = write_fake_binary(root / "reference-lis", "reference")
            candidate = write_fake_binary(root / "candidate-lis", "candidate")
            sidecar_path(candidate).write_bytes(b"{}")
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=model,
                    reference_bin=reference,
                    candidate_bin=candidate,
                    output_root=root / "verify",
                ),
                executor=SeededMismatchExecutor(),
            )
        self.assertEqual(result.report.verdict, CustomerVerdict.HARNESS_ERROR)
        self.assertEqual(result.exit_code, 2)

    def test_reused_artifact_set_fails_closed(self):
        fake = ReusedArtifactSetExecutor()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model", layers=12)
            reference = write_fake_binary(root / "reference-lis", "reference")
            candidate = write_fake_binary(root / "candidate-lis", "candidate")
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=model,
                    reference_bin=reference,
                    candidate_bin=candidate,
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self.assertEqual(fake.calls, 2)
        self.assertEqual(result.report.verdict, CustomerVerdict.HARNESS_ERROR)
        self.assertEqual(result.report.stages[2].state, StageState.FAILED)
        self.assertIn(
            "reused an artifact set",
            " ".join(result.report.to_dict()["warnings"]),
        )

    def test_runtime_mismatch_runs_forced_prefix_and_pass3a_through_pass4(self):
        fake = SeededMismatchExecutor()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model", layers=12)
            reference = write_fake_binary(root / "reference-lis", "reference")
            candidate = write_fake_binary(root / "candidate-lis", "candidate")
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=model,
                    reference_bin=reference,
                    candidate_bin=candidate,
                    output_root=root / "verify",
                ),
                executor=fake,
            )
            self.assertFalse((result.report_path.parent / "runtime").exists())
        self.assertEqual(fake.calls, 8)
        self.assertEqual(result.report.verdict, CustomerVerdict.REGRESSION)
        self.assertEqual(result.exit_code, 4)
        self.assertTrue(
            all(stage.state == StageState.EXECUTED for stage in result.report.stages)
        )
        raw = result.report.to_dict()
        self.assertEqual(raw["token_comparison"]["first_mismatch"]["generated_token_step"], 2)
        self.assertEqual(raw["localization"]["layer_suspect_interval"], "(0, 4]")
        self.assertEqual(
            raw["localization"]["intra_layer_suspect_interval"],
            "(rope_key_output, attention_scores]",
        )

    def _assert_regression_without_layer(self, fake, result):
        """A proven token mismatch, reproduced, with no layer named."""
        self.assertEqual(fake.calls, 4)
        self.assertEqual(fake.intra_calls, 0)
        self.assertEqual(result.report.verdict, CustomerVerdict.REGRESSION)
        self.assertEqual(result.exit_code, 4)
        raw = result.report.to_dict()
        self.assertEqual(raw["reason_codes"], ["selected_token_mismatch"])
        self.assertEqual(
            raw["token_comparison"]["first_mismatch"],
            {
                "generated_token_step": 2,
                "reference_token_id": 0,
                "candidate_token_id": 1,
            },
        )
        states = {stage["name"]: stage for stage in raw["stages"]}
        self.assertEqual(
            states["pass2_prefix_policy_reproduction"]["state"], "executed"
        )
        for name in CROSS_BACKEND_NOT_APPLICABLE:
            self.assertEqual(states[name]["state"], "not_applicable", name)
            self.assertIn("different backends", states[name]["reason"])
        self.assertEqual(
            raw["localization"],
            {"layer_suspect_interval": None, "intra_layer_suspect_interval": None},
        )
        self.assertEqual(raw["coverage"]["common_layers"], [])
        self.assertEqual(raw["evidence"]["ceiling"], "token_localization_only")
        self.assertIn("reference and avx2", " ".join(raw["warnings"]))

    @unittest.skipUnless(built_binary_available(), "built LIS binary required")
    def test_backend_mismatch_keeps_the_regression_and_names_no_layer(self):
        fake = SeededMismatchExecutor(candidate_backend="avx2", by_environment=True)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = run_real(
                CommandRequest(
                    mode="backend",
                    model=write_tiny_llama(root / "model", layers=12),
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self._assert_regression_without_layer(fake, result)

    def test_runtime_mismatch_across_backends_names_no_layer(self):
        """The run reports decide, not the command name."""
        fake = SeededMismatchExecutor(candidate_backend="avx2")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=write_tiny_llama(root / "model", layers=12),
                    reference_bin=write_fake_binary(root / "reference-lis", "reference"),
                    candidate_bin=write_fake_binary(root / "candidate-lis", "candidate"),
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self._assert_regression_without_layer(fake, result)

    def test_runtime_mismatch_on_one_optimized_backend_is_still_localized(self):
        fake = SeededMismatchExecutor(
            reference_backend="avx2", candidate_backend="avx2"
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=write_tiny_llama(root / "model", layers=12),
                    reference_bin=write_fake_binary(root / "reference-lis", "reference"),
                    candidate_bin=write_fake_binary(root / "candidate-lis", "candidate"),
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self.assertEqual(fake.calls, 8)
        self.assertEqual(
            result.report.to_dict()["localization"]["layer_suspect_interval"],
            "(0, 4]",
        )

    @unittest.skipUnless(built_binary_available(), "built LIS binary required")
    def test_correct_backends_agree_on_tokens_but_not_on_layer_digests(self):
        """Why a digest mismatch between backends does not locate a fault."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_dense_llama(root / "model")
            (root / "tokens.txt").write_text("1 5 3\n", encoding="ascii")
            observed = []
            for environment in ({"LIS_SIMD": "0"}, {}):
                report_path = root / f"report-{len(observed)}.json"
                trace_path = root / f"trace-{len(observed)}.json"
                subprocess.run(
                    [
                        BINARY, "--model", model, "--config", model / "config.json",
                        "--tokens", root / "tokens.txt", "--context", "32",
                        "--batch", "1", "--generate", "8", "--threads", "1",
                        "--layer-checkpoints", "1",
                        "--layer-trace-json", trace_path,
                        "--report-json", report_path,
                    ],
                    env={"PATH": os.defpath, **environment},
                    capture_output=True,
                    check=True,
                    timeout=60,
                )
                report = json.loads(report_path.read_text(encoding="utf-8"))
                trace = json.loads(trace_path.read_text(encoding="utf-8"))
                observed.append(
                    (
                        report["manifest"]["backend"]["name"],
                        report["report"]["selected_token_ids"],
                        {
                            entry["layer_index"]: entry["digest"]["value"]
                            for entry in trace["layer_trace"]
                            if "digest" in entry
                        },
                    )
                )
        (reference, reference_tokens, reference_digests) = observed[0]
        (optimized, optimized_tokens, optimized_digests) = observed[1]
        self.assertEqual(reference, "reference")
        if optimized == "reference":
            self.skipTest("this build or CPU has no optimized backend")
        self.assertEqual(reference_tokens, optimized_tokens)
        self.assertEqual(set(reference_digests), {0, 1, 2})
        self.assertEqual(set(optimized_digests), {0, 1, 2})
        for layer, digest in reference_digests.items():
            self.assertNotEqual(digest, optimized_digests[layer], layer)

    def test_step_zero_mismatch_uses_independent_reruns_without_forced_prefix(self):
        fake = StepZeroMismatchExecutor()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model", layers=12)
            reference = write_fake_binary(root / "reference-lis", "reference")
            candidate = write_fake_binary(root / "candidate-lis", "candidate")
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=model,
                    reference_bin=reference,
                    candidate_bin=candidate,
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self.assertEqual(fake.calls, 8)
        self.assertEqual(fake.forced_binding_calls, 0)
        self.assertEqual(result.report.verdict, CustomerVerdict.REGRESSION)
        self.assertEqual(
            result.report.to_dict()["token_comparison"]["first_mismatch"][
                "generated_token_step"
            ],
            0,
        )
        self.assertEqual(
            [
                stage.name
                for stage in result.report.stages
                if stage.state == StageState.NOT_APPLICABLE
            ],
            FIRST_TOKEN_NOT_APPLICABLE,
        )
        localization = result.report.to_dict()["localization"]
        self.assertEqual(localization["layer_suspect_interval"], "(0, 4]")
        self.assertIsNone(localization["intra_layer_suspect_interval"])

    def test_binary_change_during_execution_fails_closed(self):
        fake = BinaryTamperExecutor()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model", layers=12)
            reference = write_fake_binary(root / "reference-lis", "reference")
            candidate = write_fake_binary(root / "candidate-lis", "candidate")
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=model,
                    reference_bin=reference,
                    candidate_bin=candidate,
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self.assertEqual(fake.calls, 1)
        self.assertEqual(result.report.verdict, CustomerVerdict.HARNESS_ERROR)
        self.assertEqual(result.report.stages[1].state, StageState.FAILED)

    def test_recapture_boundary_drift_retains_regression_and_blocks_pass3b(self):
        fake = RecaptureBoundaryDriftExecutor()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model = write_tiny_llama(root / "model", layers=12)
            reference = write_fake_binary(root / "reference-lis", "reference")
            candidate = write_fake_binary(root / "candidate-lis", "candidate")
            result = run_real(
                CommandRequest(
                    mode="runtime",
                    model=model,
                    reference_bin=reference,
                    candidate_bin=candidate,
                    output_root=root / "verify",
                ),
                executor=fake,
            )
        self.assertEqual(result.report.verdict, CustomerVerdict.REGRESSION)
        self.assertEqual(
            result.report.stages[7].state,
            StageState.FAILED,
        )
        self.assertEqual(
            result.report.stages[8].state,
            StageState.BLOCKED,
        )


class TestAcceptanceSourceBinding(unittest.TestCase):
    def test_same_revision_does_not_excuse_a_different_source(self):
        digest = "sha256:" + "1" * 64
        manifest = AcceptanceManifest(
            source_revision="a" * 40,
            source_tree_sha256=digest,
            dependency_sha256="sha256:" + "2" * 64,
            commands_sha256="sha256:" + "3" * 64,
            clean_state_observed=True,
        )
        context = SimpleNamespace(
            request=SimpleNamespace(acceptance_manifest=manifest)
        )

        def candidate(**changes):
            provenance = {
                "revision": "a" * 40, "source_sha256": digest, "dirty": False,
            }
            provenance.update(changes)
            return SimpleNamespace(provenance=SimpleNamespace(**provenance))

        _validate_acceptance_candidate(context, candidate())
        for changes in (
            {"source_sha256": "sha256:" + "4" * 64},
            {"revision": "b" * 40},
            {"revision": None},
            {"dirty": True},
            {"dirty": None},
        ):
            with self.subTest(**changes), self.assertRaisesRegex(
                RealExecutionError, "does not bind"
            ):
                _validate_acceptance_candidate(context, candidate(**changes))


if __name__ == "__main__":
    unittest.main()
