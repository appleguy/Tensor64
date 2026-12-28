"""Release selection across submission, live saves and dependency changes."""
import io
import subprocess
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

from workflow import checkpoint_release as release


BASE = "1" * 40
READER = "2" * 40
NEW = "3" * 40
TIP = "4" * 40
ENGINE = "a" * 64
VARLEN = "b" * 64


def trainer(mark, *, recipe="fixed", varlen=VARLEN, hook=True):
    fields = {k: 1 for k in release.CONTRACT}
    fields.update(ENGINE=ENGINE, VARLEN=varlen, RECIPE=recipe, version=mark)
    if hook:
        fields.update(check="T1_CHECK_RELEASE")
    return "".join(f"{k} = {v!r}\n" for k, v in fields.items()).encode()


class Releases(unittest.TestCase):
    def setUp(self):
        self.sources = {BASE: trainer("base"), READER: trainer("reader"), NEW: trainer("next")}
        self.history = [NEW, READER]
        self.deps = {}

    def git(self, command, *args):
        if command == "rev-parse":
            self.assertEqual(args[-1], "refs/remotes/origin/main^{commit}")
            return TIP.encode()
        if command == "merge-base":
            self.assertEqual(args, ("--is-ancestor", BASE, TIP))
            return b""
        if command == "rev-list":
            self.assertIn(BASE + ".." + TIP, args)
            self.assertEqual(args[-1], release.TRAINER)
            return "\n".join(self.history).encode()
        self.assertEqual(command, "show")
        rev, path = args[0].split(":")
        if path == release.TRAINER:
            return self.sources[rev]
        return self.deps.get((rev, path), {release.ENGINE: ENGINE,
                                         release.ATTENTION: VARLEN}[path]).encode()

    def lookup(self, current=BASE):
        def digest(data):
            return "d" * 64 if b"version" in data else data.decode()

        with patch.object(release, "git", self.git), patch.object(release, "digest", digest):
            with redirect_stderr(io.StringIO()):
                return release.resolve(current)

    def test_queued_and_running_jobs_take_newest_integrated_bundle(self):
        self.assertEqual(self.lookup(), (NEW, "d" * 64, NEW, ENGINE, NEW, VARLEN))

    def test_unrelated_commit_or_identical_source_keeps_process(self):
        self.history = []
        self.assertEqual(self.lookup()[0], BASE)
        self.history = [NEW, READER]
        self.sources[NEW] = self.sources[BASE]
        self.assertEqual(self.lookup()[0], BASE)

    def test_skip_unusable_change_without_losing_reader_upgrade(self):
        for source in (trainer("changed", recipe="new stream"), trainer("lost", hook=False),
                       trainer("mismatched", varlen="c" * 64), b"x = (", b""):
            with self.subTest(source=source):
                self.sources[NEW] = source
                self.assertEqual(self.lookup()[0], READER)

    def test_new_attention_binds_to_same_commit(self):
        self.sources[NEW] = trainer("faster", varlen="e" * 64)
        self.deps[NEW, release.ATTENTION] = "e" * 64
        self.assertEqual(self.lookup()[4:], (NEW, "e" * 64))

    def test_missing_blob_in_latest_commit_keeps_previous_optimization(self):
        original = self.git

        def incomplete(command, *args):
            if command == "show" and args == (NEW + ":" + release.ATTENTION,):
                raise subprocess.CalledProcessError(128, "git show")
            return original(command, *args)

        with patch.object(self, "git", incomplete):
            self.assertEqual(self.lookup()[0], READER)

    def test_all_mismatches_keep_fallback(self):
        for revision in self.history:
            self.deps[revision, release.ENGINE] = "f" * 64
        self.assertEqual(self.lookup()[0], BASE)

    def test_no_floating_revision(self):
        for current in ("HEAD", "--help", BASE[:8]):
            with self.assertRaises(ValueError):
                self.lookup(current)


if __name__ == "__main__":
    unittest.main()
