#!/usr/bin/env python3
"""Compare the speed, memory use, and output of two or more LIS binaries.

Each case gets one discarded warm-up run per binary, then rounds in which every
binary runs once. The order is reversed every round, so slow drift of the
machine affects all binaries equally.

wall_ms is measured here, from process start to exit. residual_ms is the part
of it that LIS does not report in a perf-stage or perf-cost line. Binaries that
predate perf-cost lines have no costs, so their residual_ms includes them.

Exits with 1 if the binaries do not produce the same output.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
PROMPTS_DIR = REPO_ROOT / "tests/perf/prompts"
KEY_VALUE_RE = re.compile(r"(\w+)=([^\s]+)")

# --artifacts value -> output options
ARTIFACTS = {
    "none": (),
    "report": ("--report-json",),
    "all": ("--report-json", "--trace-json", "--layer-trace-json"),
}


def parse_times(stderr_text: str) -> dict[str, float]:
    """Return {"stage.<name>": ms, "cost.<name>": ms, "ttft_ms": ..., ...}."""
    times: dict[str, float] = {}
    for line in stderr_text.splitlines():
        fields = dict(KEY_VALUE_RE.findall(line))
        if line.startswith("lis: perf-stage "):
            times["stage." + fields["name"]] = int(fields["ns"]) / 1e6
        elif line.startswith("lis: perf-cost "):
            times["cost." + fields["name"]] = int(fields["ns"]) / 1e6
            if "bytes" in fields:
                times["identity_files"] = int(fields["count"])
                times["identity_bytes"] = int(fields["bytes"])
        elif line.startswith("lis: perf-summary "):
            for name in ("ttft_ms", "itl_ms", "tps_steady",
                         "prompt_tokens", "generated_tokens"):
                times[name] = float(fields[name])
    if "ttft_ms" not in times:
        raise RuntimeError("LIS printed no perf-summary line")
    return times


def comparable(artifact: dict) -> dict:
    """Drop what differs between any two runs or builds."""
    artifact = json.loads(json.dumps(artifact))
    artifact.pop("artifact_set_id", None)
    artifact["manifest"].pop("binary", None)
    if isinstance(artifact.get("report"), dict):
        artifact["report"].pop("perf", None)
    return artifact


def run_once(binary: Path, args: argparse.Namespace, prompt: str,
             generate: int, threads: int, artifacts: str) -> tuple[dict, list]:
    with tempfile.TemporaryDirectory() as tmp:
        command = [
            str(binary), "--model", args.model,
            "--config", str(Path(args.model) / "config.json"),
            "--hf-tokenizer", str(Path(args.model) / "tokenizer.json"),
            "--prompt", prompt, "--context", str(args.context),
            "--batch", "1", "--generate", str(generate),
            "--threads", str(threads), "--perf",
        ]
        paths = []
        for option in ARTIFACTS[artifacts]:
            paths.append(Path(tmp) / (option.strip("-") + ".json"))
            command += [option, str(paths[-1])]
        if artifacts == "all":
            command += ["--layer-checkpoints", "0"]
        with open(Path(tmp) / "out", "w+b") as out, \
                open(Path(tmp) / "err", "w+b") as err:
            start = time.monotonic_ns()
            process = subprocess.Popen(command, stdout=out, stderr=err)
            _, wait_status, usage = os.wait4(process.pid, 0)
            wall_ms = (time.monotonic_ns() - start) / 1e6
            process.returncode = os.waitstatus_to_exitcode(wait_status)
            out.seek(0)
            err.seek(0)
            stdout = out.read()
            stderr = err.read().decode("utf-8", errors="replace")
        if process.returncode != 0:
            raise RuntimeError(
                f"{binary} exited {process.returncode}:\n{stderr[-2000:]}")
        sample = parse_times(stderr)
        reported = sum(value for name, value in sample.items()
                       if name.startswith(("stage.", "cost.")))
        sample["wall_ms"] = wall_ms
        sample["residual_ms"] = wall_ms - reported
        sample["max_rss_mib"] = usage.ru_maxrss / 1024
        output = [stdout] + [comparable(json.loads(path.read_text("utf-8")))
                             for path in paths]
        return sample, output


def summarize(samples: list[dict]) -> dict[str, dict]:
    return {
        name: {
            "median": statistics.median(s[name] for s in samples),
            "min": min(s[name] for s in samples),
            "max": max(s[name] for s in samples),
            "samples": [s[name] for s in samples],
        }
        for name in samples[0]
    }


def verdict(base: dict, other: dict) -> str:
    """Call a change real only when the two ranges do not overlap."""
    if other["max"] < base["min"]:
        return "lower"
    if other["min"] > base["max"]:
        return "higher"
    return "within noise"


def print_case(name: str, results: dict[str, dict]) -> None:
    labels = list(results)
    base = results[labels[0]]
    print(f"\n{name}")
    metrics = ["wall_ms", "ttft_ms", "itl_ms", "stage.prefill",
               "cost.token_select", "cost.identity", "residual_ms",
               "max_rss_mib"]
    for metric in metrics:
        for label in labels:
            value = results[label].get(metric)
            if value is None:
                continue
            line = (f"  {metric:18} {label:12} {value['median']:12.3f} "
                    f"[{value['min']:.3f}, {value['max']:.3f}]")
            if label != labels[0] and metric in base:
                old = base[metric]["median"]
                percent = (value["median"] / old - 1) * 100 if old else 0.0
                line += f" {percent:+7.1f}% {verdict(base[metric], value)}"
            print(line)


def binary_argument(text: str) -> tuple[str, Path]:
    label, separator, path = text.partition("=")
    if not separator or not label or not Path(path).is_file():
        raise argparse.ArgumentTypeError(f"expected NAME=EXISTING_FILE: {text}")
    return label, Path(path)


def case_argument(text: str) -> tuple[str, int]:
    prompt, separator, generate = text.partition(":")
    if not separator or not generate.isdigit() or \
            not (PROMPTS_DIR / f"{prompt}.txt").is_file():
        raise argparse.ArgumentTypeError(f"expected PROMPT:TOKENS: {text}")
    return prompt, int(generate)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bin", action="append", required=True,
                        type=binary_argument, metavar="NAME=PATH",
                        help="repeat; the first one is the baseline")
    parser.add_argument("--model", required=True,
                        help="HuggingFace model directory")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--cases", nargs="+", type=case_argument,
                        default=[("short", 1), ("long", 1), ("short", 64),
                                 ("short", 256)],
                        metavar="PROMPT:TOKENS",
                        help="prompt file name and tokens to generate")
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 8])
    parser.add_argument("--artifacts", nargs="+", choices=ARTIFACTS,
                        default=["none"])
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    binaries = dict(args.bin)
    if len(binaries) < 2 or len(binaries) != len(args.bin) or args.runs < 1:
        parser.error("need two or more differently named --bin and --runs >= 1")

    cases = []
    same_output = True
    for prompt_name, generate in args.cases:
        prompt = (PROMPTS_DIR / f"{prompt_name}.txt").read_text("utf-8").strip()
        for threads in args.threads:
            for artifacts in args.artifacts:
                name = (f"{prompt_name}:{generate} threads={threads} "
                        f"artifacts={artifacts}")
                samples: dict[str, list[dict]] = {b: [] for b in binaries}
                expected = None
                for round_index in range(args.runs + 1):
                    order = list(binaries)
                    if round_index % 2:
                        order.reverse()
                    for label in order:
                        sample, output = run_once(
                            binaries[label], args, prompt, generate, threads,
                            artifacts)
                        if expected is None:
                            expected = output
                        elif output != expected:
                            print(f"OUTPUT DIFFERS: {name} {label}",
                                  file=sys.stderr)
                            same_output = False
                        if round_index > 0:
                            samples[label].append(sample)
                results = {b: summarize(s) for b, s in samples.items()}
                print_case(name, results)
                sys.stdout.flush()
                cases.append({"case": name, "results": results})
    print(f"\nsame output: {'yes' if same_output else 'NO'}")
    if args.out_json is not None:
        args.out_json.write_text(
            json.dumps({"runs": args.runs, "same_output": same_output,
                        "cases": cases}, indent=2) + "\n", encoding="utf-8")
    return 0 if same_output else 1


if __name__ == "__main__":
    sys.exit(main())
