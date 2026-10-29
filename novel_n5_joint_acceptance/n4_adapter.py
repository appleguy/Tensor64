#!/usr/bin/env python3
"""HOST N4 CPU transaction bridge with SIM payload accounting; synthetic UNCLEAN.

Imports pinned N4 code read-only. Copies its evaluate method in memory, adds
observation hooks and stable expert regrouping, and verifies byte-exact states.
No checkpoint, tokenizer corpus, GPU or MPS. All artifact writes stay beside us.
"""
from __future__ import annotations
import argparse
from collections import Counter, OrderedDict
from dataclasses import asdict, replace
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
N4 = HERE.parent / "novel_n4_state_transactions"
N4_SHA = "a47e195fc07137a7c350354ff13adc5578a2f2d6fe44770550f8f910806ad216"
assert hashlib.sha256((N4 / "decoder.py").read_bytes()).hexdigest() == N4_SHA, "N4 source changed; review bridge"
sys.path.insert(0, str(N4))
import decoder as n4
from run_fixtures import configuration, gold, prompt, state_equal
import torch
from joint_trace import POLICIES, SERIAL, digest
from fixtures import RESIDUALS


def make_evaluate():
    """Bounded textual instrumentation; exact needles and pinned source fail closed."""
    src = textwrap.dedent(inspect.getsource(n4.Graph.evaluate))
    changes = [
        ("c, m, count = self.cfg, self.model, len(ids)",
         "c, m, count = self.cfg, self.model, len(ids)\n    self.observe('inputs', ids=ids)"),
        ("shared = rowwise(b.shared_ffn, h)",
         "shared = rowwise(b.shared_ffn, h)\n                self.observe('resident', step=step, bank=bi, count=count)"),
        ("idx, gates = torch.cat(idx), torch.cat(gates)",
         "idx, gates = torch.cat(idx), torch.cat(gates)\n                        self.observe('route_ready', step=step, bank=bi, routes=idx.tolist())"),
        ("routed = []\n                    for j in range(count):",
         "routed = {}\n                    for j in self.expert_order(idx, count):"),
        ("rr = b.experts(h[:, j].reshape(1, -1), idx[j:j + 1], gates[j:j + 1],",
         "self.observe('expert', step=step, bank=bi, row=j, expert=int(idx[j, 0]))\n                        rr = self.staged_expert(bi, b.experts, h[:, j].reshape(1, -1), idx[j:j + 1], gates[j:j + 1],"),
        ("routed.append(rr.view(1, 1, -1))", "routed[j] = rr.view(1, 1, -1)"),
        ("ffn = shared + torch.cat(routed, dim=1)",
         "ffn = shared + torch.cat([routed[j] for j in range(count)], dim=1)"),
        ("deltas[j].engram = tuple(int(v.item()) for per in ix for v in per)",
         "deltas[j].engram = tuple(int(v.item()) for per in ix for v in per)\n                        self.observe('engram', row=j, ids=deltas[j].engram)"),
        ("return deltas", "self.observe('head', count=count)\n    return deltas"),
    ]
    for old, new in changes:
        assert src.count(old) == 1, (old, src.count(old))
        src = src.replace(old, new)
    namespace = dict(vars(n4))
    exec(compile(src, str(HERE / "n4_evaluate_instrumented.py"), "exec"), namespace)
    return namespace["evaluate"], src


class ObservedGraph(n4.Graph):
    recorder = None
    regroup = False

    def observe(self, kind, **data):
        if self.recorder is not None:
            self.recorder.event(kind, **data)

    def expert_order(self, idx, count):
        return sorted(range(count), key=lambda j: (int(idx[j, 0]), j)) if self.regroup else range(count)

    def staged_expert(self, bank, pool, x, idx, weights, capacity, collect_stats):
        """Actually compute from copied CPU weight banks with finite global slots."""
        assert idx.numel() == 1 and x.shape[0] == 1 and capacity == 1
        recorder = self.recorder
        owner = (recorder, recorder.phase) if recorder else None
        if getattr(self, '_stager_owner', None) != owner:
            self._stager_owner = owner
            self._stager = OrderedDict()
        if not hasattr(self, '_stager'):
            self._stager = OrderedDict()
        slots = recorder.policy.expert_slots if recorder else 0
        expert = int(idx[0, 0])
        key = (bank, expert)
        if slots != 0 and key in self._stager:
            self._stager.move_to_end(key)
            gu, down = self._stager[key]
        else:
            # Synchronous consumer finished; evict before allocating replacement.
            if slots != 0 and slots is not None and len(self._stager) >= slots:
                self._stager.popitem(last=False)
            gu = pool.w_gate_up[expert:expert + 1].detach().clone()
            down = pool.w_down[expert:expert + 1].detach().clone()
            if slots != 0:
                self._stager[key] = (gu, down)
        if recorder:
            bytes_here = sum(t.numel() * t.element_size() for pair in self._stager.values() for t in pair)
            bytes_here = max(bytes_here, gu.numel() * gu.element_size() + down.numel() * down.element_size())
            recorder.peak_host_expert_staging = max(recorder.peak_host_expert_staging, bytes_here)
            assert slots is None or len(self._stager) <= slots
        h = torch.bmm(x.view(1, 1, -1), gu)
        gate, up = h.split(pool.hidden, dim=-1)
        value = torch.bmm(torch.nn.functional.silu(gate) * up, down).view(1, -1)
        y = x.new_zeros(x.shape)
        y.index_add_(0, torch.tensor([0]), value * weights.reshape(1, 1))
        return y, None


ObservedGraph.evaluate, INSTRUMENTED_SOURCE = make_evaluate()
EVALUATE_BLOCK = ObservedGraph.evaluate


def evaluate_window(self, state, ids, fault=None):
    """Real causal graph in bounded row windows, preserving N4 row kernel ABI."""
    width = self.recorder.policy.row_window if self.recorder else None
    if width is None or len(ids) <= width:
        return EVALUATE_BLOCK(self, state, ids, fault)
    work = state
    out = []
    for start in range(0, len(ids), width):
        if self.recorder:
            self.recorder.row_offset = start
        ds = EVALUATE_BLOCK(self, work, ids[start:start + width], fault)
        out.extend(ds)
        work = self.apply(work, ds)
    if self.recorder:
        self.recorder.row_offset = 0
    return out


ObservedGraph.evaluate = evaluate_window


class Recorder:
    """Counts the real hook sequence using declared plan-6d payload sizes.

    Model weights are still host-resident FP32. These sizes model the prospective
    packed source geometry; they are not measured host transfers or packed ABI.
    """
    def __init__(self, policy):
        self.policy = policy
        self.row_offset = 0
        self.phase = "candidate"
        self.events = []
        self.traffic = Counter(dict(pi_shared=0, pi_head=0, pi_expert=0, pi_input=0, sd_engram=0))
        self.expert_cache, self.shared_cache = OrderedDict(), OrderedDict()
        self.seen = set()
        self.union = set()
        self.loads = self.reloads = 0
        self.ready = {}
        self.call = -1
        self.peak_staging = 0
        self.peak_host_expert_staging = 0

    def load(self, cache, key, capacity, size, domain):
        hit = capacity != 0 and key in cache
        if hit:
            cache.move_to_end(key)
        else:
            self.traffic[domain] += size
            if domain == "pi_expert":
                self.loads += 1; self.reloads += key in self.seen
                self.seen.add(key)
            if capacity != 0:
                if capacity is not None and len(cache) == capacity:
                    cache.popitem(last=False)
                cache[key] = size
        return hit

    def repair_boundary(self):
        self.phase = "repair"
        self.row_offset = 0
        # Conservative rollback: do not reuse speculative suffix tags.
        self.expert_cache.clear(); self.shared_cache.clear(); self.ready.clear()

    def event(self, kind, **data):
        ordinal = len(self.events)
        record = dict(ordinal=ordinal, phase=self.phase, kind=kind, **data)
        expert_scratch = 0
        if kind == "inputs":
            self.call += 1
            self.traffic["pi_input"] += len(data["ids"]) * 272
        if kind == "resident":
            self.load(self.shared_cache, ("block", data["bank"]), self.policy.shared_slots, 875136, "pi_shared")
        elif kind == "route_ready":
            for row, routes in enumerate(data["routes"]):
                assert len(routes) == 1, "N5 real bridge currently top-one only"
                self.ready[(self.call, data["bank"], row)] = (routes[0], ordinal)
            record["source_dependency"] = "state early carry from committed prefix or completed tile for local row0; preceding local row step0 resident for others"
        elif kind == "expert":
            assert (self.call, data["bank"], data["row"]) in self.ready, "required route unavailable"
            expert, ready = self.ready[(self.call, data["bank"], data["row"])]
            assert expert == data["expert"] and ready < ordinal, "required route unavailable"
            key = (data["bank"], expert)
            self.union.add(key)
            hit = self.load(self.expert_cache, key, self.policy.expert_slots, 495360, "pi_expert")
            expert_scratch = 495360
            record.update(cache_hit=hit, route_ready_ordinal=ready,
                          deadline_ordinal=ordinal, logical_lead_events=ordinal - ready - 1,
                          physical_deadline_met=None)
        elif kind == "engram":
            self.traffic["sd_engram"] += len(data["ids"]) * 512
        elif kind == "head":
            self.load(self.shared_cache, ("head", 0), self.policy.shared_slots, 1089792, "pi_head")
        shared = (sum(self.shared_cache.values()) if self.policy.shared_slots is None
                  else len(self.shared_cache) * 1089792)
        staging = max(sum(self.expert_cache.values()), expert_scratch) + shared + (512 if kind == "engram" else 0)
        self.peak_staging = max(staging, self.peak_staging)
        record.update(call=self.call, row_offset=self.row_offset, staging_bytes=staging)
        self.events.append(record)

    def summary(self):
        return dict(traffic=dict(self.traffic), total_bytes=sum(self.traffic.values()),
                    expert_loads=self.loads, expert_reloads=self.reloads,
                    expert_union=[list(k) for k in sorted(self.union)],
                    input_rows=sum(len(e["ids"]) for e in self.events if e["kind"] == "inputs"),
                    engram_requests=sum(len(e["ids"]) for e in self.events if e["kind"] == "engram"),
                    peak_staging_bytes=self.peak_staging,
                    peak_host_expert_staging_bytes=self.peak_host_expert_staging, events=self.events)


def run(out):
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(exist_ok=True)
    (out / "n4_evaluate_instrumented.py.txt").write_text(INSTRUMENTED_SOURCE)
    cfg = configuration("arch_a")
    graph = ObservedGraph(cfg, 176)
    original = n4.Graph(cfg, 176)
    state = original.initial()
    for token in prompt(7, cfg.vocab_size):
        state = original.step(state, token)
    cases = []
    for width in (1, 2, 4, 8):
        golden = gold(original, state, width)
        for rejection in range(width + 1):
            proposals = list(golden)
            if rejection < width:
                proposals[rejection] = (proposals[rejection] + 1) % cfg.vocab_size
            for policy in POLICIES:
                engine = n4.Engine(graph, original)
                engine.states = [state.clone(), state.clone()]
                recorder = Recorder(policy)
                graph.recorder = recorder; graph.regroup = policy.regroup
                tx = engine.begin(proposals)
                # Every candidate prefix must match unmodified one-row N4.
                scalar = state.clone()
                for j, token in enumerate(proposals):
                    scalar = original.step(scalar, token)
                    state_equal(graph.apply(state, tx.deltas[0][:j + 1]), scalar, "N5 candidate")
                route_ids = [d.routes.tolist() for d in tx.deltas[0]]
                engrams = [list(d.engram) for d in tx.deltas[0]]
                accepted = tx.matching_prefix()
                assert accepted == rejection
                tx.accept_prefix(accepted)
                emitted = proposals[:accepted]
                if accepted < width:
                    recorder.repair_boundary()
                    emitted.append(tx.repair())
                tx.commit()
                graph.recorder = None
                serial = state.clone()
                serial_records = []
                for token in emitted:
                    # Same staging/residency policy, one row per serial transaction.
                    # This prevents counting ordinary loop-cache savings as speculation.
                    ref_rec = Recorder(replace(policy, name="serial_policy_matched", row_window=1, regroup=False))
                    graph.recorder = ref_rec; graph.regroup = False
                    serial = graph.step(serial, token)
                    serial_records.append(ref_rec.summary())
                    graph.recorder = None
                state_equal(engine.states[0], serial, "N5 committed state")
                state_equal(engine.states[1], serial, "N5 independent draft state")
                next_token = int(serial.logits.argmax(-1).item())
                state_equal(original.step(engine.states[0], next_token), original.step(serial, next_token), "N5 next output")
                measured = recorder.summary()
                serial_bytes = sum(x["total_bytes"] for x in serial_records)
                total = measured["total_bytes"]
                cases.append(dict(width=width, first_rejection=(rejection if rejection < width else None),
                                  policy=policy.name, proposals=proposals, accepted_prefix=accepted,
                                  correction_tokens=int(accepted < width), bonus_tokens=0,
                                  committed_outputs=len(emitted), emitted=emitted,
                                  target_state_sha256=serial.digests()["all"], routes=route_ids, engram_ids=engrams,
                                  candidate_and_repair=measured, serial_total_bytes=serial_bytes,
                                  bytes_per_committed_output=total / len(emitted),
                                  serial_bytes_per_committed_output=serial_bytes / len(emitted),
                                  traffic_ratio_to_serial=total / serial_bytes,
                                  byte_policy_verdict="REJECT" if total >= serial_bytes else "BYTE_ONLY_SURVIVOR",
                                  serial_comparator="same cache capacities; one row; cold per committed token",
                                  deployment_verdict="NOT_PROMOTED: N4 actual-width full snapshots exceed strict tier",
                                  finite_state_exact=True, meter=asdict(tx.meter),
                                  committed_state_pair_bytes=sum(s.payload_bytes() for s in engine.states),
                                  next_logits_sha256=n4.sha_tensor(original.step(serial, next_token).logits)))
    # Negative controls use real operators and the same fixture, never target text.
    original_staged = graph.staged_expert
    def wrong_bank(bank, pool, x, idx, weights, capacity, collect_stats):
        return original_staged(bank, pool, x, (idx + 1) % pool.num_experts, weights, capacity, collect_stats)
    graph.staged_expert = wrong_bank
    graph.recorder = Recorder(POLICIES[2])
    token = gold(original, state, 1)[0]
    broken = graph.step(state, token)
    reference = original.step(state, token)
    assert broken.digests() != reference.digests(), "stale-bank negative control did not fail"
    negative = dict(wrong_bank_rejected=True,
                    wrong_bank_next_logit_max_abs=float((broken.logits - reference.logits).abs().max()))
    graph.staged_expert = original_staged
    graph.recorder = None
    try:
        Recorder(POLICIES[2]).event('expert', step=0, bank=0, row=0, expert=0)
    except AssertionError as error:
        assert str(error) == 'required route unavailable'
        negative['premature_expert_rejected'] = True
    else:
        raise AssertionError('premature expert request accepted')
    result = dict(evidence="HOST", accounting_evidence="SIM", data_status="UNCLEAN",
                  target_acceptance_measured=False, residuals=RESIDUALS + [
                      "Real canonical operators with deterministic synthetic weights; reduced trunk and table sizes.",
                      "N4 no-bonus full-snapshot policy, rejected for strict-tier deployment by N4.",
                      "Source-geometry payload sizes are counterfactual; host weights remain resident FP32.",
                      "Full snapshot memory is measured logical HOST payload; schedule staging is SIM.",
                      "Drafter forward traffic, prefill and internal/SP traffic omitted; no speed claim."],
                  n4_decoder_sha256=N4_SHA,
                  instrumented_evaluate_sha256=hashlib.sha256(INSTRUMENTED_SOURCE.encode()).hexdigest(),
                  model_config=asdict(cfg), synthetic_seed=176, torch_version=torch.__version__,
                  tokenizer="none: invented integer IDs", proposal_method="forced every rejection and full accept",
                  prefix_length=7, comparisons=len(cases), negative_controls=negative,
                  source_pins={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                               [N4 / 'decoder.py', N4 / 'run_fixtures.py', N4 / 'ABI.md',
                                HERE / 'n4_adapter.py']}, cases=cases)
    (out / "results.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")
    summaries = [{k: v for k, v in c.items() if k not in ("candidate_and_repair", "routes", "engram_ids")}
                 | {"input_rows": c["candidate_and_repair"]["input_rows"],
                    "engram_requests": c["candidate_and_repair"]["engram_requests"],
                    "expert_loads": c["candidate_and_repair"]["expert_loads"],
                    "expert_reloads": c["candidate_and_repair"]["expert_reloads"],
                    "expert_union": len(c["candidate_and_repair"]["expert_union"]),
                    "total_bytes": c["candidate_and_repair"]["total_bytes"],
                    "peak_host_expert_staging_bytes": c["candidate_and_repair"]["peak_host_expert_staging_bytes"],
                    "peak_staging_bytes": c["candidate_and_repair"]["peak_staging_bytes"]} for c in cases]
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    print(json.dumps(dict(evidence="HOST", accounting_evidence="SIM", data_status="UNCLEAN", cases=len(cases),
                          widths=[1, 2, 4, 8], state_mismatches=0, target_acceptance_measured=False)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results_n4")
    run(p.parse_args().out)
