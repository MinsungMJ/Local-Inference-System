"""The perf-cost additions must not disturb readers of the older format."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

from lis_inspect.parse_json import load_artifact
from lis_inspect.parse_stderr import parse_stderr_text


REPO_ROOT = Path(__file__).resolve().parents[2]
FIXTURES = REPO_ROOT / "tools/test_fixtures"
COST_LINES = (
    "lis: perf-cost tag=t name=token_select ns=1500000 ms=1.500 count=5\n"
    "lis: perf-cost tag=t name=topk_scan ns=0 ms=0.000 count=0\n"
    "lis: perf-cost tag=t name=identity ns=7000000 ms=7.000 count=4 bytes=99\n"
)


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        name, REPO_ROOT / "tests/perf" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PerfCostCompatibilityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.old_stderr = (FIXTURES / "qwen3_1p7b_run.stderr").read_text(
            encoding="utf-8")

    def test_inspect_ignores_cost_lines(self) -> None:
        self.assertEqual(parse_stderr_text(self.old_stderr),
                         parse_stderr_text(self.old_stderr + COST_LINES))

    def test_inspect_accepts_costs_in_the_report(self) -> None:
        report = json.loads(
            (FIXTURES / "qwen3_1p7b_run.json").read_text(encoding="utf-8"))
        report["report"].setdefault("perf", {})["costs"] = {
            "token_select": {"ns": 1, "ms": 0.0, "count": 1}
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            path.write_text(json.dumps(report), encoding="utf-8")
            self.assertEqual(
                load_artifact(path).report["perf"]["costs"],
                report["report"]["perf"]["costs"])

    def test_sweep_harness_ignores_cost_lines(self) -> None:
        harness = load_script("run_perf_matrix")
        metrics = harness.parse_perf_output(self.old_stderr)
        self.assertIsNotNone(metrics)
        self.assertEqual(
            metrics, harness.parse_perf_output(self.old_stderr + COST_LINES))

    def test_comparison_reads_both_formats(self) -> None:
        compare = load_script("compare_binaries")
        old = compare.parse_times(self.old_stderr)
        new = compare.parse_times(self.old_stderr + COST_LINES)
        self.assertNotIn("cost.identity", old)
        self.assertEqual(new["cost.token_select"], 1.5)
        self.assertEqual(new["identity_bytes"], 99)
        self.assertEqual(old, {k: new[k] for k in old})
        with self.assertRaises(RuntimeError):
            compare.parse_times(COST_LINES)

    def test_comparison_verdict_needs_separate_ranges(self) -> None:
        compare = load_script("compare_binaries")
        base = {"min": 10.0, "max": 12.0}
        self.assertEqual(compare.verdict(base, {"min": 8.0, "max": 9.9}),
                         "lower")
        self.assertEqual(compare.verdict(base, {"min": 12.1, "max": 13.0}),
                         "higher")
        self.assertEqual(compare.verdict(base, {"min": 9.0, "max": 10.0}),
                         "within noise")

    def test_comparison_ignores_only_run_specific_fields(self) -> None:
        compare = load_script("compare_binaries")
        first = {
            "artifact_set_id": "a", "manifest": {"binary": 1, "model": 2},
            "report": {"perf": 3, "emitted_token_ids": [4]},
        }
        second = json.loads(json.dumps(first))
        second.update(artifact_set_id="b")
        second["manifest"]["binary"] = 9
        second["report"]["perf"] = 9
        self.assertEqual(compare.comparable(first), compare.comparable(second))
        second["report"]["emitted_token_ids"] = [5]
        self.assertNotEqual(compare.comparable(first),
                            compare.comparable(second))


if __name__ == "__main__":
    unittest.main()
