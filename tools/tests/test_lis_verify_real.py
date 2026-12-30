from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from lis_verify import real_pipeline
from lis_verify.execution import ExecutionResult
from lis_verify.orchestrator import AcceptanceManifest, CommandRequest
from lis_verify.product_contract import CustomerVerdict, StageState
from lis_verify.real import run_real
from lis_verify.real_execution import MAX_DECODE_TRACE_BYTES, RealExecutionError
from lis_verify.real_pipeline import _validate_acceptance_candidate
from lis_verify.provenance import sidecar_path
from lis_verify.report_artifact import load_report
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
        return super().run(argv, **kwargs)

    @staticmethod
    def _selected_tokens(candidate, forced):
        return [1 if candidate else 0, 1, 2, 0, 1, 2, 0, 1]


class EditedTraceExecutor(SeededMismatchExecutor):
    def __init__(self, edit, backend, *, role="candidate"):
        super().__init__(candidate_backend=backend)
        self.edit = edit
        self.role = role
        self.traces = []

    def run(self, argv, **kwargs):
        result = super().run(argv, **kwargs)
        if "--trace-json" in argv:
            path = Path(self._option(argv, "--trace-json"))
            if self.role in Path(argv[0]).name:
                self.edit(path)
            self.traces.append(path)
        return result


class EqualTokensExecutor(EditedTraceExecutor):
    @staticmethod
    def _selected_tokens(candidate, forced):
        return [0, 1, 0, 2, 0, 1, 2, 0]


class TestScoreComparison(unittest.TestCase):
    def compare(
        self, edit, *, backend="reference", role="candidate",
        mismatch=False, debug_retain=False,
    ):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        executor = EditedTraceExecutor if mismatch else EqualTokensExecutor
        fake = executor(edit, backend, role=role)
        result = run_real(
            CommandRequest(
                mode="runtime",
                model=write_tiny_llama(root / "model", layers=12 if mismatch else 1),
                reference_bin=write_fake_binary(root / "reference-lis", "reference"),
                candidate_bin=write_fake_binary(root / "candidate-lis", "candidate"),
                output_root=root / "verify",
                debug_retain=debug_retain,
            ),
            executor=fake,
        )
        self.assertEqual(len(fake.traces), 2)
        self.assertEqual(load_report(result.report_path), result.report)
        runtime = result.report_path.parent / "runtime"
        if debug_retain:
            self.assertTrue(runtime.is_dir())
            self.assertTrue(result.report.cleanup.retained_debug)
            for trace in fake.traces:
                self.assertFalse(trace.exists())
        else:
            self.assertFalse(runtime.exists())
        return result

    def test_debug_retention_removes_both_decode_traces(self):
        result = self.compare(self.change_scores, debug_retain=True)
        self.assertEqual(result.report.verdict, CustomerVerdict.INCONCLUSIVE)

    def test_pass1_recording_error_still_publishes_equal_tokens(self):
        finish = real_pipeline._finish_executed

        def fail_pass1(context, result, tier):
            if context.state_machine.active_stage == "pass1_token_localization":
                raise OSError("cannot record Pass 1")
            return finish(context, result, tier)

        with patch.object(real_pipeline, "_finish_executed", fail_pass1):
            result = self.compare(lambda path: None)
        self.assertEqual(result.report.verdict, CustomerVerdict.HARNESS_ERROR)
        self.assertEqual(result.exit_code, 2)
        self.assertEqual(result.report.stages[4].state, StageState.FAILED)
        raw = result.report.to_dict()
        self.assertEqual(raw["token_comparison"]["status"], "equal")
        self.assertEqual(raw["reason_codes"], ["malformed_artifact"])

    def test_bad_trace_preserves_mismatch_and_localization(self):
        for role, edit in (
            ("reference", lambda path: path.unlink()),
            ("candidate", lambda path: path.write_bytes(b"{")),
        ):
            with self.subTest(role=role):
                result = self.compare(edit, role=role, mismatch=True)
                self.assertEqual(result.report.verdict, CustomerVerdict.REGRESSION)
                self.assertEqual(result.exit_code, 4)
                raw = result.report.to_dict()
                self.assertIn(role, " ".join(raw["warnings"]))
                self.assertEqual(
                    raw["token_comparison"]["first_mismatch"]["generated_token_step"], 2
                )
                self.assertEqual(raw["localization"]["layer_suspect_interval"], "(0, 4]")
                self.assertEqual(
                    raw["localization"]["intra_layer_suspect_interval"],
                    "(rope_key_output, attention_scores]",
                )

    def test_missing_reference_trace_with_equal_tokens_names_the_run(self):
        result = self.compare(lambda path: path.unlink(), role="reference")
        self.assertEqual(result.report.verdict, CustomerVerdict.HARNESS_ERROR)
        self.assertEqual(result.exit_code, 2)
        raw = result.report.to_dict()
        self.assertEqual(raw["token_comparison"]["status"], "equal")
        warning = " ".join(raw["warnings"])
        self.assertIn("reference", warning)
        self.assertIn("non-finite score", warning)

    def test_missing_malformed_or_unsafe_trace_fails_closed(self):
        def symlink(path):
            target = path.rename(path.with_suffix(".original"))
            path.symlink_to(target)

        def fifo(path):
            path.unlink()
            os.mkfifo(path, 0o600)

        def directory(path):
            path.unlink()
            path.mkdir()

        for name, edit in (
            ("missing", lambda path: path.unlink()),
            ("malformed", lambda path: path.write_bytes(b"{")),
            ("public", lambda path: path.chmod(0o644)),
            ("symlink", symlink),
            ("FIFO", fifo),
            ("directory", directory),
            ("oversized", lambda path: path.write_bytes(
                path.read_bytes().ljust(MAX_DECODE_TRACE_BYTES + 1)
            )),
            ("duplicate key", lambda path: path.write_bytes(
                b'{"schema":"lis.execution_artifact/v1",' + path.read_bytes()[1:]
            )),
        ):
            with self.subTest(name=name):
                result = self.compare(edit)
                self.assertEqual(result.report.verdict, CustomerVerdict.HARNESS_ERROR)
                self.assertEqual(result.exit_code, 2)
                raw = result.report.to_dict()
                self.assertEqual(raw["token_comparison"]["status"], "equal")
                self.assertEqual(result.report.stages[2].evidence_tier, "run_report")
                self.assertEqual(result.report.stages[4].state, StageState.EXECUTED)
                self.assertIn("candidate", " ".join(raw["warnings"]))
                self.assertIn("non-finite score", " ".join(raw["warnings"]))

    def test_invalid_trace_cannot_pass_even_across_backends(self):
        for name, change in (
            ("another run", lambda t, s: t.update(artifact_set_id="aset1:" + "1" * 32)),
            ("wrong binary", lambda t, s: t["manifest"]["binary"]["fingerprint"].update(
                hex="0" * 16
            )),
            ("wrong kind", lambda t, s: t.update(kind="layer_trace")),
            ("short trace", lambda t, s: t["decode_trace"].pop()),
            ("wrong step", lambda t, s: s.update(step=3)),
            ("wrong token", lambda t, s: s.update(selected_token_id=2)),
            ("unexpected stop", lambda t, s: s.update(stop_reason="decode_limit")),
            ("missing field", lambda t, s: s.pop("decision_class")),
            ("missing candidate", lambda t, s: s["topk"].pop()),
            ("duplicate candidate", lambda t, s: s["topk"][-1].update(token_id=53)),
            ("boolean ID", lambda t, s: s["topk"][-1].update(token_id=True)),
            ("boolean score", lambda t, s: s["topk"][-1].update(raw_score=True)),
            ("NaN", lambda t, s: s["topk"][-1].update(raw_score=float("nan"))),
            ("infinite", lambda t, s: s["topk"][-1].update(adjusted_score=float("inf"))),
            ("overflow", lambda t, s: s.update(decision_margin="overflow")),
        ):
            def edit(path):
                trace = json.loads(path.read_bytes())
                change(trace, trace["decode_trace"][0])
                path.write_text(json.dumps(trace).replace('"overflow"', "1e999"))

            with self.subTest(name=name):
                result = self.compare(edit, backend="avx2")
                self.assertEqual(result.report.verdict, CustomerVerdict.HARNESS_ERROR)
                self.assertEqual(result.exit_code, 2)
                self.assertIn("decode trace", " ".join(result.report.to_dict()["warnings"]))
                self.assertIn("candidate", result.terminal_summary)
                self.assertIn("non-finite score", result.terminal_summary)

    @staticmethod
    def change_scores(path):
        trace = json.loads(path.read_bytes())
        trace["decode_trace"][6]["topk"][4]["raw_score"] = 1.00000012
        trace["decode_trace"][7]["topk"][4]["token_id"] = 62
        path.write_text(json.dumps(trace))

    def test_changed_adjusted_score_alone_does_not_change_the_verdict(self):
        def edit(path):
            trace = json.loads(path.read_bytes())
            trace["decode_trace"][4]["topk"][-1]["adjusted_score"] = 0.75
            path.write_text(json.dumps(trace))

        result = self.compare(edit)
        self.assertEqual(result.report.verdict, CustomerVerdict.PASS)
        self.assertIn("top5_scores_equal", result.report.to_dict()["reason_codes"])

    def test_first_score_change_is_exact_and_private(self):
        result = self.compare(self.change_scores)
        raw = result.report.to_dict()
        self.assertEqual(result.report.verdict, CustomerVerdict.INCONCLUSIVE)
        self.assertEqual(result.exit_code, 3)
        self.assertEqual(raw["token_comparison"]["status"], "equal")
        self.assertIn("top5_scores_differ", raw["reason_codes"])
        self.assertEqual(raw["next_action"]["code"], "review_arithmetic_change")
        self.assertEqual(raw["numeric_confirmation"]["status"], "not_performed")
        self.assertTrue(all(
            stage.state == StageState.NOT_APPLICABLE for stage in result.report.stages[5:10]
        ))
        outputs = [
            result.terminal_summary,
            result.summary_path.read_text(),
            result.report_path.read_text(),
        ]
        for output in outputs:
            self.assertIn("generated step 6", output)
        outputs.append((result.report_path.parent / "attempt.jsonl").read_text())
        for output in outputs:
            self.assertNotRegex(output, r"1\.00000012|\b62\b|raw_score|topk|token_id")

    def test_last_step_candidate_order_matters_even_with_equal_raw_scores(self):
        def edit(path):
            trace = json.loads(path.read_bytes())
            entries = trace["decode_trace"][-1]["topk"]
            entries[-2]["token_id"], entries[-1]["token_id"] = (
                entries[-1]["token_id"], entries[-2]["token_id"]
            )
            path.write_text(json.dumps(trace))

        result = self.compare(edit)
        self.assertEqual(result.report.verdict, CustomerVerdict.INCONCLUSIVE)
        self.assertIn("generated step 7", result.terminal_summary)

    def test_runtime_equal_tokens_across_backends_explicitly_skips_scores(self):
        result = self.compare(self.change_scores, backend="avx2")
        self.assertEqual(result.report.verdict, CustomerVerdict.PASS)
        self.assertEqual(result.exit_code, 0)
        raw = result.report.to_dict()
        self.assertIn("scores_not_compared_different_backends", raw["reason_codes"])
        self.assertEqual(raw["coverage"]["scope"], "selected_tokens")
        for text in (
            result.terminal_summary,
            result.summary_path.read_text(),
            " ".join(raw["warnings"]),
        ):
            self.assertIn("Scores were not compared", text)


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
                self.assertIn("Scores were not compared", result.terminal_summary)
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
