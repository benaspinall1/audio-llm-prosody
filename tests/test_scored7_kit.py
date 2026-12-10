"""kits/updated-top10-baselines-v1: the Sol kit rebuilds byte-for-byte from git and its own tests pass."""

import hashlib
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

KIT_HOME = Path(__file__).resolve().parents[1] / "kits" / "updated-top10-baselines-v1"
spec = importlib.util.spec_from_file_location("materialize_kit", KIT_HOME / "materialize_kit.py")
materialize_kit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(materialize_kit)

KIT_ADDED = {"README.md", "smoke_ids_eval.txt", "src/tests/test_padded_kit.py", "src/padded_kit/run.py",
             "src/padded_kit/calibrate.py", "src/padded_kit/configs/hcrc_native_seven_v1.json", "sol/submit.sh"}


def _pinned_commit_available():
    if not shutil.which("git"):
        return False
    result = subprocess.run(["git", "-C", str(KIT_HOME), "cat-file", "-e", "d8becb4e^{commit}"],
                            capture_output=True)
    return result.returncode == 0


@unittest.skipUnless(_pinned_commit_available(), "needs git and commit d8becb4e (not a shallow clone)")
class Scored7KitTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.files, cls.summary = materialize_kit.build(KIT_HOME)

    def test_rebuild_matches_manifest(self):
        self.assertEqual(self.summary["code_commit"], "d8becb4ea829b997a3585744babf50609d3a7c5b")
        self.assertEqual((self.summary["manifest_files"], self.summary["from_git"], self.summary["from_kit_dir"]),
                         (595, 577, 18))
        manifest = materialize_kit.read_manifest(KIT_HOME / "kit" / "MANIFEST.sha256")
        for name, digest in manifest.items():
            self.assertEqual(hashlib.sha256(self.files[name]).hexdigest(), digest, name)
        self.assertLessEqual(KIT_ADDED, set(manifest))

    def test_tracked_kit_dir_holds_only_kit_added_files(self):
        local = set(materialize_kit.local_files()) - set(materialize_kit.PROVENANCE)
        self.assertEqual(len(local), 18)
        self.assertTrue(all(n.startswith(("sol/", "src/padded_kit/")) or n in KIT_ADDED for n in local), local)

    def test_no_audio_or_machine_paths(self):
        self.assertFalse([n for n in self.files if n.endswith((".wav", ".flac", ".tar.gz", ".jsonl"))])
        pattern = re.compile(rb"[A-Za-z]:[\\/]Users|/home/[a-z]|/scratch/(?!\\?\$\{?USER)")
        for name in materialize_kit.local_files():
            self.assertIsNone(pattern.search(self.files[name]), name)

    def test_tampered_kit_file_is_rejected(self):
        original = materialize_kit.local_files

        def tampered():
            files = original()
            files["src/padded_kit/calibrate.py"] += b"\n"
            return files

        materialize_kit.local_files = tampered
        try:
            with self.assertRaises(materialize_kit.KitError):
                materialize_kit.build(KIT_HOME)
        finally:
            materialize_kit.local_files = original

    def test_archive_is_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = materialize_kit.write_archive(self.files, Path(tmp) / "a.tar.gz")
            second = materialize_kit.write_archive(self.files, Path(tmp) / "b.tar.gz")
            self.assertEqual(first, second)
            check = materialize_kit.compare_archive(self.files, Path(tmp) / "a.tar.gz")
            self.assertEqual((check["members"], check["differing"], check["only_in_archive"]), (597, [], []))

    def test_materialized_kit_runs_its_own_tests(self):
        with tempfile.TemporaryDirectory() as tmp:
            code = materialize_kit.main(["--out", tmp])
            self.assertEqual(code, 0)
            kit = Path(tmp) / materialize_kit.ROOT
            self.assertEqual(sum(1 for p in kit.rglob("*") if p.is_file()), 597)
            if os.name == "posix":
                self.assertTrue(os.access(kit / "sol" / "submit.sh", os.X_OK))
            env = {k: v for k, v in os.environ.items() if k != "PADDED_KIT_DATA_ROOT"}
            result = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                                    cwd=kit / "src", env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            self.assertRegex(result.stderr, r"Ran \d+ tests")


if __name__ == "__main__":
    unittest.main()
