#!/usr/bin/env python3
import os
import pathlib
import subprocess
import tempfile
import unittest


GUARD = pathlib.Path(__file__).with_name("check_upstream_main_only.sh").resolve()


def run(cmd, cwd, *, env=None, check=True):
    merged = os.environ.copy()
    if env:
        merged.update(env)
    cp = subprocess.run(
        cmd,
        cwd=cwd,
        env=merged,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if check and cp.returncode:
        raise AssertionError(
            f"command failed rc={cp.returncode}: {cmd}\nstdout={cp.stdout}\nstderr={cp.stderr}"
        )
    return cp


class RepositoryGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="t64-repo-guard-")
        root = pathlib.Path(self.tmp.name)
        self.remote = root / "origin.git"
        self.primary = root / "primary"
        self.agent = root / "agent"

        run(["git", "init", "--bare", str(self.remote)], root)
        run(["git", "init", "-b", "main", str(self.primary)], root)
        run(["git", "config", "user.name", "Tensor64 guard test"], self.primary)
        run(["git", "config", "user.email", "guard-test@example.invalid"], self.primary)
        (self.primary / "tracked.txt").write_text("base\n", encoding="utf-8")
        run(["git", "add", "tracked.txt"], self.primary)
        run(["git", "commit", "-m", "base"], self.primary)
        run(["git", "remote", "add", "origin", str(self.remote)], self.primary)
        run(["git", "push", "-u", "origin", "main"], self.primary)

    def tearDown(self):
        self.tmp.cleanup()

    def guard(self, cwd, **extra_env):
        env = {
            "T64_ALLOW_ISOLATED_WORKTREE": "0",
            "T64_EXPECTED_BRANCH": "",
            **extra_env,
        }
        return run(["bash", str(GUARD)], cwd, env=env, check=False)

    def make_agent_worktree(self):
        run(
            ["git", "worktree", "add", "-b", "agent/qwen-test", str(self.agent), "main"],
            self.primary,
        )
        run(["git", "push", "-u", "origin", "agent/qwen-test"], self.agent)

    def isolated_env(self):
        return {
            "T64_ALLOW_ISOLATED_WORKTREE": "1",
            "T64_EXPECTED_BRANCH": "agent/qwen-test",
        }

    def test_default_main_only_mode_still_passes_with_only_main(self):
        cp = self.guard(self.primary)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertIn("only main", cp.stdout)

    def test_default_mode_rejects_extra_agent_branch(self):
        self.make_agent_worktree()
        cp = self.guard(self.primary)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("origin must contain exactly", cp.stderr)

    def test_isolated_mode_accepts_exact_clean_linked_worktree(self):
        self.make_agent_worktree()
        cp = self.guard(self.agent, **self.isolated_env())
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertIn("isolated worktree branch=agent/qwen-test", cp.stdout)

    def test_explicit_main_integration_accepts_only_expected_agent_branch(self):
        self.make_agent_worktree()
        cp = self.guard(self.primary, **self.isolated_env())
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertIn("canonical main integration", cp.stdout)

        (self.primary / "integration.txt").write_text("merge increment\n", encoding="utf-8")
        run(["git", "add", "integration.txt"], self.primary)
        run(["git", "commit", "-m", "integration increment"], self.primary)
        cp = self.guard(self.primary, **self.isolated_env())
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_main_integration_rejects_wrong_agent_branch(self):
        self.make_agent_worktree()
        cp = self.guard(
            self.primary,
            T64_ALLOW_ISOLATED_WORKTREE="1",
            T64_EXPECTED_BRANCH="agent/not-here",
        )
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("unexpected local branch", cp.stderr)

    def test_main_integration_rejects_dirty_tracked_tree(self):
        self.make_agent_worktree()
        (self.primary / "tracked.txt").write_text("dirty\n", encoding="utf-8")
        cp = self.guard(self.primary, **self.isolated_env())
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("tracked source changes", cp.stderr)

    def test_isolated_mode_rejects_wrong_expected_branch(self):
        self.make_agent_worktree()
        cp = self.guard(
            self.agent,
            T64_ALLOW_ISOLATED_WORKTREE="1",
            T64_EXPECTED_BRANCH="agent/not-this-one",
        )
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("expected branch=agent/not-this-one", cp.stderr)

    def test_isolated_mode_rejects_tracked_dirty_worktree(self):
        self.make_agent_worktree()
        (self.agent / "tracked.txt").write_text("dirty\n", encoding="utf-8")
        cp = self.guard(self.agent, **self.isolated_env())
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("tracked source changes", cp.stderr)

    def test_isolated_mode_rejects_unexpected_local_branch(self):
        self.make_agent_worktree()
        run(["git", "branch", "scratch", "main"], self.primary)
        cp = self.guard(self.agent, **self.isolated_env())
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("unexpected local branch", cp.stderr)

    def test_isolated_mode_rejects_when_origin_main_advances(self):
        self.make_agent_worktree()
        (self.primary / "main-only.txt").write_text("advanced\n", encoding="utf-8")
        run(["git", "add", "main-only.txt"], self.primary)
        run(["git", "commit", "-m", "advance main"], self.primary)
        run(["git", "push", "origin", "main"], self.primary)
        cp = self.guard(self.agent, **self.isolated_env())
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("not an ancestor", cp.stderr)


if __name__ == "__main__":
    unittest.main()
