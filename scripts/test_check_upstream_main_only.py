#!/usr/bin/env python3
import datetime as dt
import os
import pathlib
import subprocess
import tempfile
import unittest


GUARD = pathlib.Path(__file__).with_name("check_upstream_main_only.sh").resolve()
BRANCH = "agent/t64codesign-test"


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


def iso(hours):
    return (dt.datetime.now(dt.timezone.utc).astimezone() + dt.timedelta(hours=hours)).isoformat(timespec="seconds")


class RepositoryGuardTest(unittest.TestCase):
    shell = "bash"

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
        env = {"T64_ALLOW_ISOLATED_WORKTREE": "0", "T64_EXPECTED_BRANCH": "", **extra_env}
        return run([self.shell, str(GUARD)], cwd, env=env, check=False)

    def commit(self, repo, name, push=False):
        (repo / name).write_text(name + "\n", encoding="utf-8")
        run(["git", "add", name], repo)
        run(["git", "commit", "-m", name], repo)
        if push:
            run(["git", "push", "origin", "HEAD"], repo)

    def make_agent_worktree(self, *, lease=True, expires_h=48, state="active", base=None, push=True, drop=None):
        run(["git", "worktree", "add", "-b", BRANCH, str(self.agent), "main"], self.primary)
        if push:
            run(["git", "push", "-u", "origin", BRANCH], self.agent)
        if lease:
            kv = {"owner": "t64-codesign", "task": "test", "by": "claude:t64-codesign", "lead": "t64-codesign",
                  "base": base or run(["git", "rev-parse", "main"], self.primary).stdout.strip(),
                  "created": iso(-1), "expires": iso(expires_h), "state": state}
            if drop:
                kv.pop(drop)
            reason = "lease " + " ".join(f"{k}={v}" for k, v in kv.items())
            run(["git", "worktree", "lock", "--reason", reason, str(self.agent)], self.primary)

    def test_default_main_only_mode_still_passes_with_only_main(self):
        cp = self.guard(self.primary)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertIn("only main", cp.stdout)

    def test_unleased_agent_branch_blocks_main(self):
        self.make_agent_worktree(lease=False)
        cp = self.guard(self.primary)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("has no worktree lease", cp.stderr)

    def test_unleased_scratch_branch_blocks(self):
        self.make_agent_worktree()
        run(["git", "branch", "scratch", "main"], self.primary)
        cp = self.guard(self.agent)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("refs/heads/scratch has no worktree lease", cp.stderr)

    def test_leased_worktree_passes_in_both_checkouts(self):
        self.make_agent_worktree()
        cp = self.guard(self.agent)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertIn(f"leased worktree branch={BRANCH}", cp.stdout)
        cp = self.guard(self.primary)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertIn(f"canonical main; leased worktree branches: {BRANCH}", cp.stdout)

    def test_blocked_state_is_a_live_lease(self):
        self.make_agent_worktree(state="blocked")
        cp = self.guard(self.agent)
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_main_pushes_and_unpushed_canonical_commits_do_not_block_worktree(self):
        self.make_agent_worktree()
        self.commit(self.primary, "pushed.txt", push=True)      # origin/main is no longer an ancestor of the branch
        self.commit(self.primary, "unpushed.txt")                # local main ahead of origin/main
        cp = self.guard(self.agent)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        cp = self.guard(self.primary)
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_other_checkout_dirt_does_not_block_worktree(self):
        self.make_agent_worktree()
        (self.primary / "tracked.txt").write_text("dirty in canonical\n", encoding="utf-8")
        cp = self.guard(self.agent)
        self.assertEqual(cp.returncode, 0, cp.stderr)

    def test_dirty_leased_worktree_fails(self):
        self.make_agent_worktree()
        (self.agent / "tracked.txt").write_text("dirty\n", encoding="utf-8")
        cp = self.guard(self.agent)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("tracked source changes", cp.stderr)

    def test_expired_lease_blocks_its_worktree_but_only_warns_elsewhere(self):
        self.make_agent_worktree(expires_h=-1)
        cp = self.guard(self.agent)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("no live lease", cp.stderr)
        cp = self.guard(self.primary)
        self.assertEqual(cp.returncode, 0, cp.stderr)
        self.assertIn("lease expired", cp.stderr)

    def test_malformed_lease_counts_as_none(self):
        self.make_agent_worktree(drop="base")
        cp = self.guard(self.primary)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("malformed lease", cp.stderr)
        self.assertIn("has no worktree lease", cp.stderr)

    def test_lease_base_must_be_an_ancestor(self):
        self.commit(self.primary, "later.txt", push=True)
        later = run(["git", "rev-parse", "main"], self.primary).stdout.strip()
        run(["git", "reset", "-q", "--hard", "HEAD~1"], self.primary)
        self.make_agent_worktree(base=later)
        run(["git", "reset", "-q", "--hard", later], self.primary)
        cp = self.guard(self.agent)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("not an ancestor of HEAD", cp.stderr)

    def test_expected_branch_still_asserted(self):
        self.make_agent_worktree()
        cp = self.guard(self.agent, T64_EXPECTED_BRANCH="agent/not-this-one")
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn("expected branch=agent/not-this-one", cp.stderr)

    def test_agent_branch_in_canonical_checkout_fails(self):
        self.make_agent_worktree()
        run(["git", "worktree", "remove", "--force", "--force", str(self.agent)], self.primary)
        run(["git", "switch", "-q", BRANCH], self.primary)
        cp = self.guard(self.primary)
        self.assertNotEqual(cp.returncode, 0)

    def test_remote_only_agent_branch_blocks(self):
        self.make_agent_worktree(lease=False)
        run(["git", "worktree", "remove", str(self.agent)], self.primary)
        run(["git", "branch", "-D", BRANCH], self.primary)
        cp = self.guard(self.primary)
        self.assertNotEqual(cp.returncode, 0)
        self.assertIn(f"origin branch refs/heads/{BRANCH} has no worktree lease", cp.stderr)


class RepositoryGuardZshTest(RepositoryGuardTest):
    """scripts/sc64_live.py runs the guard with zsh."""
    shell = "zsh"


if __name__ == "__main__":
    unittest.main()
