import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("t64_guard", ROOT / "tools" / "queue_guard.py")
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.promotions = []
        self.items = {
            ident: {
                "identifier": ident,
                "status": "backlog",
                "assigneeAgentId": guard.RUNTIME if ident in ("SCO-497", "SCO-498", "SCO-499") else guard.LEAD,
                "projectId": guard.PROJECT,
            }
            for ident in ("SCO-497", "SCO-498", "SCO-499", "SCO-500", "SCO-501", "SCO-502")
        }
        self.items["SCO-489"] = {"identifier": "SCO-489", "status": "in_progress"}
        self.items["SCO-488"] = {"identifier": "SCO-488", "status": "blocked"}
        self.agents = {
            guard.RUNTIME: {"status": "idle", "lifecycleState": "ready"},
            guard.LEAD: {"status": "idle", "lifecycleState": "ready"},
        }
        self.agent_issues = []
        self.live_issue = None
        self.target_changed = False
        self.orig_call, self.orig_log = guard.call, guard.log
        guard.call = self.fake_call
        guard.log = self.events.append

    def tearDown(self):
        guard.call, guard.log = self.orig_call, self.orig_log

    def fake_call(self, *argv):
        if argv[:2] == ("agent", "get"):
            return self.agents[argv[2]].copy()
        if argv[:2] == ("issue", "get"):
            item = self.items[argv[2]].copy()
            if self.target_changed and argv[2] == "SCO-497":
                item["status"] = "in_progress"
            return item
        if argv[:2] == ("issue", "live-runs"):
            return [{"status": "running"}] if argv[2] == self.live_issue else []
        if argv[:2] == ("issue", "list"):
            return list(self.agent_issues)
        if argv[:2] == ("issue", "update"):
            self.assertIn(argv[2], ("SCO-497", "SCO-498", "SCO-499",
                                    "SCO-500", "SCO-501", "SCO-502"))
            self.assertEqual(argv[3:], ("--status", "todo"))
            self.promotions.append(argv[2])
            self.items[argv[2]]["status"] = "todo"
            return self.items[argv[2]].copy()
        raise AssertionError("Unexpected Paperclip call " + repr(argv))

    def test_dependency_blocks(self):
        guard.check_agent(guard.RUNTIME, self.items, dry_run=False)
        self.assertEqual(self.promotions, [])
        self.assertEqual(self.events[-1]["result"], "dependencies_not_done")

    def test_dry_run_no_promotion(self):
        self.items["SCO-489"]["status"] = "done"
        guard.check_agent(guard.RUNTIME, self.items, dry_run=True)
        self.assertEqual(self.promotions, [])
        self.assertEqual(self.events[-1]["result"], "eligible_dry_run")

    def test_one_promotion_when_idle_and_done(self):
        self.items["SCO-489"]["status"] = "done"
        guard.check_agent(guard.RUNTIME, self.items, dry_run=False)
        self.assertEqual(self.promotions, ["SCO-497"])
        self.assertEqual(self.events[-1]["result"], "promoted")
        guard.check_agent(guard.RUNTIME, self.items, dry_run=False)
        self.assertEqual(self.promotions, ["SCO-497"])

    def test_agent_running_blocks(self):
        self.items["SCO-489"]["status"] = "done"
        self.agents[guard.RUNTIME]["status"] = "running"
        guard.check_agent(guard.RUNTIME, self.items, dry_run=False)
        self.assertEqual(self.promotions, [])
        self.assertEqual(self.events[-1]["result"], "agent_not_idle")

    def test_other_todo_blocks(self):
        self.items["SCO-489"]["status"] = "done"
        self.agent_issues.append({"identifier": "SCO-300", "status": "todo"})
        guard.check_agent(guard.RUNTIME, self.items, dry_run=False)
        self.assertEqual(self.promotions, [])
        self.assertEqual(self.events[-1]["result"], "other_todo")

    def test_live_run_blocks_even_when_agent_idle(self):
        self.items["SCO-489"]["status"] = "done"
        self.agent_issues.append({"identifier": "SCO-300", "status": "in_progress"})
        self.live_issue = "SCO-300"
        guard.check_agent(guard.RUNTIME, self.items, dry_run=False)
        self.assertEqual(self.promotions, [])
        self.assertEqual(self.events[-1]["result"], "another_live_run")

    def test_changed_state_fails_closed(self):
        self.items["SCO-489"]["status"] = "done"
        self.target_changed = True
        guard.check_agent(guard.RUNTIME, self.items, dry_run=False)
        self.assertEqual(self.promotions, [])
        self.assertEqual(self.events[-1]["result"], "changed_during_recheck")

    def test_later_task_waits_for_predecessor(self):
        self.items["SCO-489"]["status"] = "done"
        self.items["SCO-497"]["status"] = "done"
        guard.check_agent(guard.RUNTIME, self.items, dry_run=False)
        self.assertEqual(self.promotions, ["SCO-498"])


if __name__ == "__main__":
    unittest.main()
