"""Tiny cold schedules. Use real replay and force only the solver responses."""
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

from codesign.tick_e2e.test_whole_split_joint import grant, task
from codesign.tick_e2e import whole_split as split
from planner_producer import _prefill_attention
from whole_split_v6 import compile_rows
import whole_expert_v6 as expert


def attention(layers):
    work = []
    for layer in range(layers):
        for role in "kv":
            w = task(role, 0, 2, 2*len(work))[2]
            reqs = tuple(replace(r, band=replace(r.band, layer=layer)) for r in w.requests)
            work.append((f"cold.{layer}.{role}", 0, replace(w, requests=reqs)))
    return work


class SplitBudget(unittest.TestCase):
    def test_verified_chunk_beats_partial_and_zero_budget(self):
        work = attention(1)
        select = split.joint_horizon.select_rows

        def partial(rows, prices, seconds):
            self.assertEqual(seconds, .125)
            return dict(select(rows, prices, 0), status="FEASIBLE", index=0)

        with patch.object(split.joint_horizon, "select_rows", partial):
            chunks, costs = compile_rows(work, 2, 0, .125)
        zero, unknown = compile_rows(work, 2, 0, 0)
        self.assertEqual(chunks, zero)
        for c in chunks:
            self.assertEqual(split.check(c["actions"], 2), 1)
        for rows, status in ((costs, "feasible"), (unknown, "unknown")):
            audit = split.split_counts(rows, [])
            self.assertEqual(audit["split_"+status], 2)
            self.assertEqual(audit["split_"+status+"_recovered_ticks"], 6)
            self.assertEqual(audit["split_"+status+"_gap_bound"], 0)
            self.assertEqual([(p["control"], p["selected"]) for p in rows], [(84,81)]*2)
        for states, extra in ((1,0), (2,100)):
            rows, _ = compile_rows(work, states, extra, 0)
            self.assertTrue(all(c["backend"] == "compound" and not c["actions"] for c in rows))

    def test_later_unknown_preserves_partial_and_its_own_old_chunks(self):
        work = attention(2)
        chunks, costs = json.loads(json.dumps(compile_rows(work, 2, 0, 0)))
        solve = split.cp.solve
        budgets = []

        def forced(token, switches, *, seconds):
            budgets.append(seconds)
            solution = solve(token, switches, seconds=seconds if len(budgets) == 1 else 0)
            if len(budgets) == 1:
                return replace(solution, status="FEASIBLE", lower_bound=solution.ticks-1)
            # No speculative choice or unverified objective from UNKNOWN may be read.
            return replace(solution, choices={}, ticks=0)

        with patch.object(split.cp, "solve", forced):
            runs, trials = _prefill_attention(work, chunks, costs, 4, True, 1)
        self.assertEqual(budgets, [1, 1])
        self.assertEqual([r["layer"] for r in runs], [0])
        self.assertEqual(split.check(runs[0]["actions"], 4), 3)
        self.assertEqual([(r["status"], r["control"], r["ticks"], r["extra"]) for r in trials],
                         [("FEASIBLE",160,156,1), ("UNKNOWN",160,160,0)])
        self.assertEqual([split.check(c["actions"], 2) for c in chunks[2:]], [1, 1])
        summary = split.split_counts(costs, trials)
        self.assertEqual((summary["split_unknown"], summary["split_feasible"]), (5,1))
        self.assertEqual(summary["split_unknown_recovered_ticks"], 12)
        self.assertEqual(summary["split_unknown_gap_bound"], 160-trials[1]["lower_bound"])
        self.assertEqual(summary["split_feasible_gap_bound"], 1)

    def test_tie_singleton_and_no_eligible_reconstruct_compound(self):
        for count, eligible in ((2, True), (1, False), (2, False)):
            with self.subTest(count=count, eligible=eligible):
                work = []
                for i, role in enumerate("kv"):
                    w = task(role, 0, count, i*count, sd=1, users=1, cost=1)[2]
                    if not eligible:
                        w = replace(w, eligible=frozenset())
                    work.append((f"cold.0.{role}", 0, w))
                _, audit = split.select(w, split_capable=True, cart_states=count,
                                        extra_post=0, seconds=0)
                self.assertEqual(len(audit["rows"]), 1+int(eligible))
                self.assertEqual(len({r["wall"] for r in audit["rows"]}), 1)
                self.assertTrue(all(r["posts"] == 0 for r in audit["rows"]))
                chunks, costs = compile_rows(work, count, 0, 0)
                self.assertTrue(all(c["backend"] == "compound" for c in chunks))
                runs, (trial,) = _prefill_attention(work, chunks, costs, 4, True, 0)
                self.assertEqual((runs, trial["status"], trial["early_sd"]), ([], "UNKNOWN", 0))
                self.assertEqual(trial["verified_chunks"], sum(p["selected"] for p in costs))

    def test_worse_joint_proposal_keeps_verified_chunk_actions(self):
        work = attention(1)
        chunks, costs = compile_rows(work, 2, 0, 0)
        solve = split.cp.solve

        def worse(token, switches, *, seconds):
            s = solve(token, switches, seconds=0)
            return replace(s, status="FEASIBLE", ticks=s.baseline+1)

        with patch.object(split.cp, "solve", worse):
            runs, (trial,) = _prefill_attention(work, chunks, costs, 4, True, 0)
        self.assertEqual((runs, trial["status"], trial["ticks"], trial["savings"]),
                         ([], "FEASIBLE", 160, 0))

    def test_stale_or_unsafe_chunk(self):
        work = attention(1)
        chunks, costs = compile_rows(work, 2, 0, 0)
        shifted = [(name, first, replace(w, grants=dict(w.grants,
                    rdram=grant((0x80020000,0x80020800))))) for name,first,w in work]
        self.assertEqual(compile_rows(shifted, 2, 0, 0)[0], chunks)
        name, first, w = work[0]
        r, other = w.requests
        for stale in [shifted, [(name, first, replace(w, requests=(replace(r,
                pi=replace(r.pi, value=r.pi.value+1)), other))), work[1]]]:
            with self.assertRaisesRegex(ValueError, "stale"):
                _prefill_attention(stale, chunks, costs, 4, True, 0)
        with self.assertRaisesRegex(ValueError, "same-input"):
            _prefill_attention(work, chunks, [dict(costs[0], selected=1), costs[1]], 4, True, 0)
        actions = chunks[0]["actions"]
        actions[6], actions[7] = actions[7], actions[6]
        with self.assertRaisesRegex(ValueError, "before release"):
            _prefill_attention(work, chunks, costs, 4, True, 0)

    def test_expert_zero_budget_keeps_both_regions(self):
        jobs = []
        for first, roles in ((0, ("gate","up")), (2, ("down","down"))):
            w = task("expert", first, 2, first)[2]
            reqs = tuple(replace(r, band=replace(r.band, role=role, expert=3,
                          row=i if first else 0)) for i,(r,role) in enumerate(zip(w.requests,roles)))
            bindings = {u:dict(max_users=2, per_call_ticks=7) for u in w.model.event_prices}
            model = replace(w.model, bindings=bindings)
            jobs.append((0, first, replace(w, requests=reqs, model=model)))
        base, costs, selected, trials = expert._joint_rows(jobs, 2, 0, 0, 4, {})
        self.assertEqual(base, selected)
        self.assertEqual([t["region"] for t in trials], ["gate_up", "down"])
        self.assertEqual(split.split_counts(costs, trials)["split_unknown"], 4)
        self.assertTrue(all(split.check(c["actions"], 2) == 1 for c in selected))
        landing = [0x80010000, 0x80010800]
        with patch.object(expert, "remote", lambda fn, *args: fn(*args)):
            doc, audit = expert.extend(dict(landing=landing, image="tiny"),
                                       (jobs, {0:2}, landing), 2, 0, 0, joint_states=4)
        self.assertEqual(audit["expert_split_unknown"], 4)
        self.assertEqual(audit["expert_split_feasible"], 0)
        self.assertEqual(audit["expert_split_unknown_recovered_ticks"], 6)
        self.assertEqual(audit["early_expert_sd_capacity"], 4)
        self.assertEqual([c["first"] for c in doc["experts"][0]["chunks"]], [0,2])


if __name__ == "__main__":
    unittest.main()

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1

