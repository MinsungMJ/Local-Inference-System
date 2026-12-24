#!/usr/bin/env python3
"""Check that incremental builds always match the requested configuration.

Every case runs in a temporary copy of the build inputs, so neither the
caller's checkout nor its build outputs are touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
AVX_SYMBOL = "lis_matvec_avx2_fma"
MAKE_VARIABLES = (
    "MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES", "GNUMAKEFLAGS",
    "CC", "CPPFLAGS", "CFLAGS", "LDFLAGS", "LDLIBS", "SIMD", "LIS_SIMD",
)


class CheckFailure(RuntimeError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailure(message)


def clean_environment() -> dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in MAKE_VARIABLES and not key.startswith("GIT_")
    }
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        GIT_CONFIG_GLOBAL=os.devnull,
        GIT_CONFIG_SYSTEM=os.devnull,
        GIT_AUTHOR_NAME="lis", GIT_AUTHOR_EMAIL="lis@example.invalid",
        GIT_COMMITTER_NAME="lis", GIT_COMMITTER_EMAIL="lis@example.invalid",
    )
    return env


def run(args: list[str], cwd: Path, *, extra_env: dict[str, str] | None = None,
        check: bool = True) -> subprocess.CompletedProcess[str]:
    env = clean_environment()
    env.update(extra_env or {})
    result = subprocess.run(
        args, cwd=cwd, env=env, text=True, capture_output=True,
        timeout=300, check=False,
    )
    if check and result.returncode != 0:
        raise CheckFailure(
            f"{' '.join(args)} failed ({result.returncode}):\n"
            f"{result.stdout[-2000:]}{result.stderr[-2000:]}"
        )
    return result


class Tree:
    """One private copy of the files the build reads."""

    def __init__(self, root: Path) -> None:
        self.root = root
        ignore = shutil.ignore_patterns("libs", "__pycache__")
        shutil.copytree(ROOT / "srcs", root / "srcs", ignore=ignore)
        shutil.copytree(ROOT / "tests", root / "tests", ignore=ignore)
        shutil.copytree(ROOT / "tools" / "lis_verify",
                        root / "tools" / "lis_verify", ignore=ignore)
        shutil.copy2(ROOT / "Makefile", root / "Makefile")
        self.binary = root / "srcs" / "libs" / "lis"
        self.sidecar = root / "srcs" / "libs" / "lis.lis-build.json"

    def make(self, *args: str, check: bool = True) -> str:
        result = run(["make", "-j", "3", *args], self.root, check=check)
        if not check:
            require(result.returncode != 0, "a broken build unexpectedly passed")
        return result.stdout

    def sha(self) -> str:
        return hashlib.sha256(self.binary.read_bytes()).hexdigest()

    def record(self) -> dict:
        return json.loads(self.sidecar.read_text(encoding="utf-8"))

    def objects(self) -> dict[str, int]:
        base = self.root / "srcs" / "libs"
        return {
            path.relative_to(base).as_posix(): path.stat().st_mtime_ns
            for path in base.rglob("*.o")
        }

    def require_bound(self, label: str) -> None:
        require(self.record()["binary"]["sha256"] == "sha256:" + self.sha(),
                f"{label}: the sidecar does not describe the binary")


def has_avx_instructions(binary: Path) -> bool:
    text = run(["objdump", "-d", "--no-show-raw-insn", str(binary)],
               binary.parent).stdout
    return any(register in text for register in ("%ymm", "%zmm", "vzeroupper"))


def write_model(directory: Path) -> list[str]:
    sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "tests")]
    from real_execution_test_support import write_tiny_llama

    write_tiny_llama(directory / "model")
    (directory / "tokens.txt").write_text("0\n", encoding="utf-8")
    return [
        "--model", str(directory / "model"),
        "--config", str(directory / "model" / "config.json"),
        "--tokens", str(directory / "tokens.txt"),
        "--context", "8", "--batch", "1", "--generate", "1", "--diagnostics",
    ]


def backend_name(tree: Tree, model_args: list[str]) -> str:
    result = run([str(tree.binary), *model_args], tree.root)
    for line in result.stderr.splitlines():
        if line.startswith("lis: simd backend="):
            return line.split("=", 1)[1].split()[0]
    raise CheckFailure("the run did not report its SIMD backend")


def check_configuration(tree: Tree, simd: str, label: str, expected_sha: str,
                        model_args: list[str]) -> None:
    symbols = run(["nm", str(tree.binary)], tree.root).stdout
    backend = backend_name(tree, model_args)
    tree.require_bound(label)
    require(tree.record()["build"]["simd"] == simd,
            f"{label}: the sidecar records the wrong SIMD mode")
    if simd == "off":
        require(AVX_SYMBOL not in symbols, f"{label}: AVX kernels are linked")
        require(not has_avx_instructions(tree.binary),
                f"{label}: AVX instructions are present")
        require(backend == "reference", f"{label}: ran backend {backend}")
    else:
        require(AVX_SYMBOL in symbols, f"{label}: AVX kernels are missing")
    require(tree.sha() == expected_sha,
            f"{label}: the binary differs from a clean SIMD={simd} build")


def check_transitions(tree: Tree, clean: dict[str, str],
                      model_args: list[str]) -> None:
    for simd in ("on", "off", "on", "off"):
        tree.make(f"SIMD={simd}", "build")
        check_configuration(tree, simd, f"switch to {simd}", clean[simd],
                            model_args)


def check_test_binaries(tree: Tree) -> None:
    target = "srcs/libs/test_cpu_avx"
    for simd, linked in (("on", True), ("off", False), ("on", True)):
        tree.make(f"SIMD={simd}", target)
        symbols = run(["nm", target], tree.root).stdout
        require((AVX_SYMBOL in symbols) == linked,
                f"test binary does not match SIMD={simd}")


def check_repeat_and_flags(tree: Tree, clean: dict[str, str]) -> None:
    tree.make("build")
    objects, sha = tree.objects(), tree.sha()
    sidecar_time = tree.sidecar.stat().st_mtime_ns

    tree.make("build")
    require(tree.objects() == objects, "an unchanged build recompiled objects")
    require(tree.sidecar.stat().st_mtime_ns == sidecar_time,
            "an unchanged build rewrote its sidecar")

    tree.make("build", "LDFLAGS=-Wl,--build-id=none")
    require(tree.objects() == objects, "a link flag change recompiled objects")
    require(tree.sha() != sha, "a link flag change did not relink")
    require(tree.record()["build"]["ldflags"] == "-Wl,--build-id=none",
            "the sidecar kept the previous link flags")
    tree.require_bound("link flag change")

    flags = "-std=c11 -Wall -Wextra -Wpedantic -Werror -O1"
    tree.make("build", f"CFLAGS={flags}")
    changed = tree.objects()
    stale = [
        name for name in objects
        if name.startswith("obj/srcs/") and changed[name] == objects[name]
    ]
    require(not stale, f"a compile flag change left stale objects: {stale}")
    require(tree.record()["build"]["cflags"] == flags,
            "the sidecar kept the previous compile flags")
    tree.require_bound("compile flag change")

    tree.make("build")
    require(tree.sha() == clean["on"], "restored flags gave a different binary")


def check_sidecar_only_update(tree: Tree, clean: dict[str, str],
                              model_args: list[str]) -> None:
    generator = tree.root / "tools" / "lis_verify" / "provenance.py"
    tree.make("SIMD=on", "build")
    objects, before = tree.objects(), tree.sidecar.stat().st_mtime_ns

    os.utime(generator)
    tree.make("SIMD=on", "build")
    require(tree.objects() == objects, "a generator change recompiled objects")
    require(tree.sidecar.stat().st_mtime_ns != before,
            "a generator change did not refresh the sidecar")

    # The dangerous combination: only the sidecar looks out of date while the
    # requested SIMD mode also differs from the existing binary.
    os.utime(generator)
    tree.make("SIMD=off", "build")
    check_configuration(tree, "off", "generator and SIMD change", clean["off"],
                        model_args)


def check_failed_build(tree: Tree) -> None:
    source = tree.root / "srcs" / "core" / "status.c"
    original = source.read_text(encoding="utf-8")

    tree.make("SIMD=on", "build")
    before = tree.record()
    source.write_text(original + "\n#error intentional failure\n",
                      encoding="utf-8")
    try:
        tree.make("SIMD=on", "build", check=False)
        if tree.binary.exists() and tree.sidecar.exists():
            tree.require_bound("failed build")
            require(tree.record()["source"] == before["source"],
                    "a failed build relabelled the previous binary")
    finally:
        source.write_text(original, encoding="utf-8")
    tree.make("SIMD=on", "build")
    tree.require_bound("rebuild after failure")


def check_revision_change(tree: Tree) -> None:
    if shutil.which("git") is None:
        print("build transitions: git is unavailable; revision case skipped")
        return
    (tree.root / ".gitignore").write_text("srcs/libs/\n", encoding="utf-8")
    run(["git", "init", "-q"], tree.root)
    run(["git", "add", "-A"], tree.root)
    run(["git", "commit", "-q", "-m", "first"], tree.root)
    tree.make("build")
    first, objects = tree.record()["source"]["revision"], tree.objects()
    run(["git", "commit", "-q", "--allow-empty", "-m", "second"], tree.root)
    tree.make("build")
    head = run(["git", "rev-parse", "HEAD"], tree.root).stdout.strip()
    require(first != head and tree.record()["source"]["revision"] == head,
            "a new revision did not refresh the sidecar")
    require(tree.objects() == objects, "a new revision recompiled objects")
    tree.require_bound("revision change")


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    for tool in ("make", "nm", "objdump"):
        require(shutil.which(tool) is not None, f"{tool} is required")

    with tempfile.TemporaryDirectory(prefix="lis-build-") as name:
        base = Path(name)
        model_args = write_model(base)
        clean = {}
        for simd in ("on", "off"):
            tree = Tree(base / f"clean-{simd}")
            tree.make(f"SIMD={simd}", "build")
            clean[simd] = tree.sha()
            check_configuration(tree, simd, f"clean {simd}", clean[simd],
                                model_args)
        tree = Tree(base / "work")
        cases = (
            ("SIMD switches", lambda: check_transitions(tree, clean, model_args)),
            ("test binaries", lambda: check_test_binaries(tree)),
            ("repeat and flags", lambda: check_repeat_and_flags(tree, clean)),
            ("sidecar-only update",
             lambda: check_sidecar_only_update(tree, clean, model_args)),
            ("failed build", lambda: check_failed_build(tree)),
            ("revision change", lambda: check_revision_change(tree)),
        )
        failures = []
        for label, case in cases:
            try:
                case()
            except CheckFailure as exc:
                failures.append(f"{label}: {exc}")
        for failure in failures:
            print(f"build transition failure: {failure}", file=sys.stderr)
        if failures:
            return 1
    print("build transition checks passed")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except CheckFailure as exc:
        print(f"build transition failure: {exc}", file=sys.stderr)
        raise SystemExit(1)
