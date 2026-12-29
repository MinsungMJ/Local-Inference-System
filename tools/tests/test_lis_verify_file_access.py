"""Every LIS Verify reader and writer must reject the same unsafe files."""

import os
from pathlib import Path
import stat
import tempfile
import unittest
from unittest import mock

from lis_verify import (
    acceptance,
    ci_gate,
    demo_worker,
    golden,
    ledger,
    model_profile,
    provenance,
    real_execution,
    report_artifact,
)
from lis_verify.product_contract import (
    CANONICAL_STAGES,
    MAX_LEDGER_EVENT_BYTES,
    MAX_REPORT_BYTES,
    MAX_SUMMARY_BYTES,
    WorkflowClassification,
)


# reader, largest accepted size, accepts another owner, requires mode 0600,
# notices a change while reading, error type
READERS = {
    "provenance": (
        lambda path: provenance._read_bounded(path, 64),
        64, False, False, True, provenance.ProvenanceError,
    ),
    "runtime output": (
        lambda path: real_execution._read_runtime_output(path, 64),
        64, False, False, True, real_execution.RealExecutionError,
    ),
    "model input": (
        lambda path: model_profile._read_regular(path, 64),
        64, False, False, True, model_profile.ModelProfileError,
    ),
    "golden manifest": (
        lambda path: golden._reader_for_path(path)(""),
        golden.MAX_MANIFEST_BYTES, True, False, True, golden.GoldenManifestError,
    ),
    "acceptance manifest": (
        acceptance._read_private,
        acceptance.MAX_BYTES, False, True, True,
        acceptance.AcceptanceManifestError,
    ),
    "summary": (
        ci_gate._read_summary,
        MAX_SUMMARY_BYTES, False, True, True, ci_gate.CIGateError,
    ),
    "ledger": (
        ledger.load_ledger,
        MAX_LEDGER_EVENT_BYTES * (2 * len(CANONICAL_STAGES) + 3),
        False, True, False, ledger.LedgerError,
    ),
    "report": (
        report_artifact.load_report,
        MAX_REPORT_BYTES, False, True, False,
        report_artifact.ArtifactPublicationError,
    ),
    "hash": (
        provenance.hash_regular_file,
        None, False, False, True, provenance.ProvenanceError,
    ),
}


class FileAccessTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        # The temporary directory itself may be reached through a symlink.
        self.root = Path(directory.name).resolve()
        self.path = self.root / "input"
        self.write(b"x")

    def write(self, data, mode=0o600):
        self.path.write_bytes(data)
        self.path.chmod(mode)

    def rejected(self, name, reader, error):
        with self.assertRaises(error) as caught:
            reader(self.path)
        # The text must come from the file check, not from parsing the content.
        self.assertRegex(
            str(caught.exception),
            "open|unavailable|missing|regular|private|own|chang|bound|oversized",
            name,
        )

    def accepted_as_file(self, reader, error):
        """The file checks pass; the one-byte content may still be refused."""
        try:
            reader(self.path)
        except (error, ValueError) as exc:
            self.assertNotRegex(str(exc), "open|private|owne|chang|bound|oversized")

    def test_missing_symlink_and_directory_are_rejected(self):
        for name, (reader, _, _, _, _, error) in READERS.items():
            with self.subTest(reader=name):
                self.path.unlink()
                self.rejected(name, reader, error)
                target = self.root / "target"
                target.write_bytes(b"x")
                target.chmod(0o600)
                self.path.symlink_to(target)
                if name == "golden manifest":
                    with self.assertRaisesRegex(error, "symlinks"):
                        reader(self.path)
                else:
                    self.rejected(name, reader, error)
                self.path.unlink()
                self.path.mkdir()
                self.rejected(name, reader, error)
                self.path.rmdir()
                self.write(b"x")

    def test_owner_policy(self):
        other = os.getuid() + 1
        for name, (reader, _, any_owner, _, _, error) in READERS.items():
            with self.subTest(reader=name), mock.patch("os.getuid", return_value=other):
                if any_owner:
                    self.accepted_as_file(reader, error)
                else:
                    self.rejected(name, reader, error)

    def test_mode_policy(self):
        for name, (reader, _, _, private, _, error) in READERS.items():
            for mode in (0o644, 0o640, 0o700, 0o400):
                with self.subTest(reader=name, mode=oct(mode)):
                    self.write(b"x", mode)
                    if private:
                        self.rejected(name, reader, error)
                    else:
                        self.accepted_as_file(reader, error)
                    self.path.chmod(0o600)

    def test_size_policy(self):
        for name, (reader, maximum, _, _, _, error) in READERS.items():
            if maximum is None:
                continue
            with self.subTest(reader=name):
                self.write(b"x" * maximum)
                self.accepted_as_file(reader, error)
                self.write(b"x" * (maximum + 1))
                self.rejected(name, reader, error)
                self.write(b"x")

    def test_change_while_reading_policy(self):
        original = os.read
        path = self.path

        def growing(fd, count):
            data = original(fd, count)
            with open(path, "ab") as stream:
                stream.write(b"y")
            return data[:1]

        for name, (reader, _, _, _, stable, error) in READERS.items():
            with self.subTest(reader=name):
                self.write(b"x")
                calls = []

                def once(fd, count):
                    calls.append(fd)
                    return growing(fd, count) if len(calls) == 1 else b""

                with mock.patch("os.read", side_effect=once):
                    if stable:
                        self.rejected(name, reader, error)
                    else:
                        self.accepted_as_file(reader, error)

    def test_descriptors_are_closed(self):
        def open_descriptors():
            return set(os.listdir("/proc/self/fd"))

        if not Path("/proc/self/fd").is_dir():
            self.skipTest("requires /proc")
        before = open_descriptors()
        self.path.chmod(0o644)
        for reader, _, _, _, _, error in READERS.values():
            for owner in (os.getuid(), os.getuid() + 1):
                with mock.patch("os.getuid", return_value=owner):
                    try:
                        reader(self.path)
                    except (error, ValueError):
                        pass
        self.assertEqual(open_descriptors(), before)

    def test_symlinked_parent_is_rejected_by_path_checks(self):
        real = self.root / "real"
        real.mkdir()
        (real / "input").write_bytes(b"x")
        (real / "input").chmod(0o700)
        link = self.root / "link"
        link.symlink_to(real)
        checks = (
            (
                lambda path: real_execution._no_symlink_regular(path, executable=True),
                real_execution.RealExecutionError,
            ),
            (golden._no_symlink_path, golden.GoldenManifestError),
            (
                model_profile._validate_no_symlink_components,
                model_profile.ModelProfileError,
            ),
        )
        for check, error in checks:
            with self.subTest(error=error.__name__):
                self.assertEqual(check(real / "input"), real / "input")
                with self.assertRaisesRegex(error, "symlink"):
                    check(link / "input")
                with self.assertRaisesRegex(error, "missing|unavailable"):
                    check(real / "absent")
        with self.assertRaisesRegex(ci_gate.CIGateError, "symlink"):
            ci_gate._resolve_attempt(link)
        with self.assertRaisesRegex(ci_gate.CIGateError, "unavailable"):
            ci_gate._resolve_attempt(self.root / "absent")

    def test_writers_create_private_files_and_never_overwrite(self):
        self.root.chmod(0o700)

        def open_ledger(path):
            ledger.AppendOnlyLedger(
                path,
                attempt_id="lisa1:" + "0" * 32,
                workflow=WorkflowClassification.DEVELOPMENT_DEBUGGING,
            ).abort()

        writers = {
            "runtime input": lambda path: real_execution._write_private(path, b"x"),
            "demo worker": lambda path: demo_worker._write_private(path, b"x"),
            "ledger": open_ledger,
        }
        for name, writer in writers.items():
            for mask in (0o077, 0o002, 0):
                with self.subTest(writer=name, umask=oct(mask)):
                    path = self.root / f"{name}-{mask}"
                    previous = os.umask(mask)
                    try:
                        writer(path)
                    finally:
                        os.umask(previous)
                    self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
                    content = path.read_bytes()
                    with self.assertRaises((RuntimeError, OSError)):
                        writer(path)
                    self.assertEqual(path.read_bytes(), content)
                    link = self.root / f"{name}-{mask}-link"
                    link.symlink_to(self.root / "absent")
                    with self.assertRaises((RuntimeError, OSError)):
                        writer(link)
                    self.assertFalse((self.root / "absent").exists())


if __name__ == "__main__":
    unittest.main()
