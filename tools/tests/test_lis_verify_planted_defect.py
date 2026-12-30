"""Run lis-verify on real LIS builds, one of which has a planted defect.

The other real-pipeline tests replace the LIS binary with a fake executor, so
they cannot notice when the verifier and the C program disagree. These tests
build LIS from private copies and check the verdict and localization.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from lis_verify.model_profile import DIRECT_TOKEN_IDS
from lis_verify.orchestrator import CommandRequest
from lis_verify.product_contract import CustomerVerdict, StageState
from lis_verify.real import run_real
from tools.tests.real_execution_test_support import write_dense_llama


ROOT = Path(__file__).resolve().parents[2]
LAYER_COUNT = 12
# Captured layers of a 12-layer model: 0, 1, 2, 3, 4, 6, 9, 11.
DEFECT_LAYER = 6
DEFECT_ANCHOR = """\
        lis_llama_observe_vector(&observer,
                                 LIS_INTRA_LAYER_STAGE_MLP_DOWN_PROJECTION,
"""
DEFECT = """\
        if (layer == {layer}U && position + 1U > {first_position}U) {{
            for (index = 0; index < cfg->hidden_size; ++index) {{
                scratch->mlp_out[index] *= {factor};
            }}
        }}
"""
BUILD_VARIABLES = {
    "MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES", "GNUMAKEFLAGS",
    "CC", "CPPFLAGS", "CFLAGS", "LDFLAGS", "LDLIBS", "SIMD",
}


def build_lis(
    tree: Path,
    *,
    defect_from_position: int | None = None,
    factor: str = "-8.0f",
    cflags: str | None = None,
) -> Path:
    """Build LIS in ``tree``, optionally with the defect, and return its path."""
    ignore = shutil.ignore_patterns("libs", "__pycache__")
    shutil.copytree(ROOT / "srcs", tree / "srcs", ignore=ignore)
    shutil.copytree(
        ROOT / "tools" / "lis_verify", tree / "tools" / "lis_verify", ignore=ignore
    )
    shutil.copy2(ROOT / "Makefile", tree / "Makefile")
    if defect_from_position is not None:
        source = tree / "srcs" / "runtime" / "llama.c"
        text = source.read_text(encoding="utf-8")
        if text.count(DEFECT_ANCHOR) != 1:
            raise AssertionError("llama.c changed: update DEFECT_ANCHOR")
        defect = DEFECT.format(
            layer=DEFECT_LAYER, first_position=defect_from_position, factor=factor
        )
        source.write_text(
            text.replace(DEFECT_ANCHOR, defect + DEFECT_ANCHOR), encoding="utf-8"
        )
    environment = {
        key: value
        for key, value in os.environ.items()
        if key not in BUILD_VARIABLES and not key.startswith("GIT_")
    }
    command = ["make", "-j", "3", "build"]
    if cflags is not None:
        command.append(f"CFLAGS={cflags}")
    result = subprocess.run(
        command,
        cwd=tree,
        env={**environment, "PYTHONDONTWRITEBYTECODE": "1"},
        text=True,
        capture_output=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"LIS build failed:\n{result.stderr[-2000:]}")
    return tree / "srcs" / "libs" / "lis"


@unittest.skipUnless(
    shutil.which("make") and shutil.which("cc"), "needs make and a C compiler"
)
class PlantedDefectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.model = write_dense_llama(cls.root / "model", layers=LAYER_COUNT)
        cls.reference = build_lis(cls.root / "reference")

    def compare(self, name: str, **build_options):
        candidate = build_lis(self.root / name, **build_options)
        return run_real(
            CommandRequest(
                mode="runtime",
                model=self.model,
                reference_bin=self.reference,
                candidate_bin=candidate,
                output_root=self.root / f"{name}-verify",
            )
        ).report

    def test_small_defect_changes_scores_but_no_token(self) -> None:
        report = self.compare("small", defect_from_position=0, factor="1.00001f")
        raw = report.to_dict()

        self.assertEqual(report.verdict, CustomerVerdict.INCONCLUSIVE)
        self.assertEqual(report.exit_code, 3)
        self.assertEqual(raw["token_comparison"]["status"], "equal")
        self.assertIn("top5_scores_differ", raw["reason_codes"])
        self.assertIn("generated step 0", " ".join(raw["warnings"]))
        self.assertEqual(raw["numeric_confirmation"]["status"], "not_performed")

    def test_defect_after_position_24_is_observed(self) -> None:
        report = self.compare("late", defect_from_position=25)
        self.assertEqual(report.verdict, CustomerVerdict.REGRESSION)

    def test_nan_in_middle_layer_preserves_regression_and_layer(self) -> None:
        report = self.compare("nan", defect_from_position=0, factor="NAN")
        raw = report.to_dict()

        self.assertEqual(report.verdict, CustomerVerdict.REGRESSION)
        self.assertEqual(report.exit_code, 4)
        self.assertEqual(raw["token_comparison"]["status"], "mismatch")
        self.assertEqual(raw["localization"]["layer_suspect_interval"], "(4, 6]")
        self.assertIn("candidate", " ".join(raw["warnings"]))

    def test_unchanged_source_with_different_optimization_passes(self) -> None:
        report = self.compare(
            "optimized", cflags="-std=c11 -Wall -Wextra -Wpedantic -O3 -funroll-loops"
        )
        self.assertEqual(report.verdict, CustomerVerdict.PASS)
        self.assertIn("top5_scores_equal", report.to_dict()["reason_codes"])

    def test_defect_during_decode_is_located(self) -> None:
        # The last prompt position selects generated step zero.
        report = self.compare("decode", defect_from_position=len(DIRECT_TOKEN_IDS) - 1 + 3)
        raw = report.to_dict()

        self.assertEqual(report.verdict, CustomerVerdict.REGRESSION)
        self.assertGreaterEqual(
            raw["token_comparison"]["first_mismatch"]["generated_token_step"], 3
        )
        self.assertEqual(
            {stage.name: stage.state for stage in report.stages
             if stage.state != StageState.EXECUTED},
            {},
        )
        self.assertEqual(raw["localization"]["layer_suspect_interval"], "(4, 6]")
        self.assertEqual(
            raw["localization"]["intra_layer_suspect_interval"],
            "(mlp_gated_activation, mlp_down_projection]",
        )

    def test_defect_in_the_first_token_is_located(self) -> None:
        # Prefill selects the first token. Intra-layer capture is decode-only.
        report = self.compare("prefill", defect_from_position=0)
        raw = report.to_dict()

        self.assertEqual(report.verdict, CustomerVerdict.REGRESSION)
        self.assertEqual(
            raw["token_comparison"]["first_mismatch"]["generated_token_step"], 0
        )
        self.assertEqual(
            {stage.name: stage.state for stage in report.stages
             if stage.state != StageState.EXECUTED},
            {"pass4_intra_layer_localization": StageState.NOT_APPLICABLE},
        )
        self.assertEqual(raw["localization"]["layer_suspect_interval"], "(4, 6]")
        self.assertIsNone(raw["localization"]["intra_layer_suspect_interval"])


if __name__ == "__main__":
    unittest.main()
