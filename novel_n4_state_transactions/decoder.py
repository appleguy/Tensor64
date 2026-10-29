"""HOST FP32 transaction oracle for the canonical T64-CS graph; see ABI.md."""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn.functional as F

CANONICAL = Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
sys.dont_write_bytecode = True
sys.path.insert(0, str(CANONICAL))
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.model import apply_rotary_pos_emb
from experiments.t64_quality.engram_v2 import engram_v2_indices

CONTEXT = 256
ATOL, RTOL = 2e-5, 2e-5


def tensor_bytes(t):
    return t.detach().contiguous().numpy().tobytes()


def sha_tensor(t):
    return hashlib.sha256(tensor_bytes(t)).hexdigest()


def rowwise(fn, x):
    """Fixed one-position kernel ABI, irrespective of block width."""
    return torch.cat([fn(x[:, j:j + 1]) for j in range(x.shape[1])], dim=1)


@dataclass
class State:
    pos: int
    epoch: int
    ended: bool
    eos: int | None
    tail: tuple
    rings: dict
    early: torch.Tensor
    final: torch.Tensor
    logits: torch.Tensor
    has_logits: bool
    routes: torch.Tensor
    gates: torch.Tensor
    engram: tuple
    experts: list

    def tensors(self):
        out = {'early': self.early, 'final': self.final, 'logits': self.logits,
               'routes': self.routes, 'gates': self.gates}
        for key, (k, v) in sorted(self.rings.items()):
            out[f'{key}/K'] = k
            out[f'{key}/V'] = v
        return out

    def metadata(self):
        return dict(pos=self.pos, epoch=self.epoch, ended=self.ended, eos=self.eos,
                    tail=self.tail, has_logits=self.has_logits,
                    engram=self.engram, experts=self.experts)

    def digests(self):
        out = {k: sha_tensor(v) for k, v in self.tensors().items()}
        out['metadata'] = hashlib.sha256(json.dumps(self.metadata(), sort_keys=True).encode()).hexdigest()
        out['all'] = hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()
        return out

    def clone(self, meter=None):
        out = copy.copy(self)
        out.rings = {key: (k.clone(), v.clone()) for key, (k, v) in self.rings.items()}
        for name in ('early', 'final', 'logits', 'routes', 'gates'):
            setattr(out, name, getattr(self, name).clone())
        out.experts = copy.deepcopy(self.experts)
        if meter is not None:
            meter.record('snapshot', self.tensors())
        return out

    def payload_bytes(self):
        # Compact ABI: scalar header, IDs, 128-bit content tags, and tensor payload.
        metadata = 8 + 8 + 4 + 4 + 8 + 8 + 4 * len(self.engram)
        metadata += sum(4 + len(tags) * (4 + 16) for tags in self.experts)
        return sum(t.numel() * t.element_size() for t in self.tensors().values()) + metadata


@dataclass
class Delta:
    token: int
    kv: dict
    early: torch.Tensor
    final: torch.Tensor
    logits: torch.Tensor
    routes: torch.Tensor
    gates: torch.Tensor
    engram: tuple
    accesses: list

    def tensors(self):
        out = dict(early=self.early, final=self.final, logits=self.logits,
                   routes=self.routes, gates=self.gates)
        for key, (k, v) in self.kv.items():
            out[key + '/K'], out[key + '/V'] = k, v
        return out

    def payload_bytes(self):
        return (sum(t.numel() * t.element_size() for t in self.tensors().values())
                + 4 + 4 * len(self.engram) + 8 * len(self.accesses))


@dataclass
class Meter:
    copies: dict = field(default_factory=dict)
    bytes_copied: dict = field(default_factory=dict)
    peak_snapshot_bytes: int = 0
    peak_delta_bytes: int = 0
    peak_transaction_bytes: int = 0

    def record(self, kind, tensors):
        self.copies[kind] = self.copies.get(kind, 0) + len(tensors)
        n = sum(t.numel() * t.element_size() for t in tensors.values())
        self.bytes_copied[kind] = self.bytes_copied.get(kind, 0) + n


class Graph:
    """Step-major multi-position graph. Weights/modules are canonical, kernels row-stable."""
    def __init__(self, cfg, seed=176):
        torch.manual_seed(seed)
        self.model = T64CSHybrid(cfg).cpu().eval()
        self.cfg = cfg
        if cfg.moe_route_source == 'prev_token':
            raise NotImplementedError('prev_token final-hidden Jacobi routing is not this causal ABI')
        if self.model.engram is not None:
            self.model.engram.collect_stats = False
            # The canonical zero-init identity would conceal broken history.
            with torch.no_grad():
                self.model.engram.v_proj.weight.normal_(0, 0.04)
        if self.model.loop_gate is not None:
            with torch.no_grad():
                self.model.loop_gate.fill_(0.17)
        self.fingerprints = []
        for block in self.model.blocks:
            tags = []
            if block.experts is not None:
                for e in range(cfg.num_experts):
                    h = hashlib.sha256(tensor_bytes(block.experts.w_gate_up[e]))
                    h.update(tensor_bytes(block.experts.w_down[e]))
                    tags.append(h.hexdigest()[:32])
            self.fingerprints.append(tags)
        self.keys = []
        for g, loops in enumerate(cfg.group_loop_counts):
            for r in range(1 if cfg.kv_share_loops else loops):
                for l in range(cfg.n_physical_layers):
                    self.keys.append(self.key(g, r, l))

    def key(self, g, r, l):
        return f'g{g}/r{0 if self.cfg.kv_share_loops else r}/l{l}'

    def initial(self, epoch=0, eos=None):
        c = self.cfg
        early = (self.model.lookahead.default_h.detach().view(1, 1, -1).clone()
                 if c.moe_route_source == 'prev_token_early' else torch.zeros(1, 1, c.d_model))
        return State(0, epoch, False, eos, (c.vocab_size, c.vocab_size),
                     {key: (torch.zeros(1, c.n_kv_heads, CONTEXT, c.head_dim),
                            torch.zeros(1, c.n_kv_heads, CONTEXT, c.head_dim)) for key in self.keys},
                     early, torch.zeros(1, 1, c.d_model), torch.zeros(1, 1, c.vocab_size),
                     False, torch.full((c.n_steps, c.top_k), -1, dtype=torch.int64),
                     torch.zeros(c.n_steps, c.top_k), (), [[] for _ in self.model.blocks])

    @torch.no_grad()
    def evaluate(self, state, ids, fault=None):
        if state.ended:
            raise RuntimeError('EOS requires document reset')
        if not ids or any(t < 0 or t >= self.cfg.vocab_size for t in ids):
            raise ValueError('nonempty in-vocabulary block required')
        c, m, count = self.cfg, self.model, len(ids)
        inp = torch.tensor([ids], dtype=torch.int64)
        x = rowwise(lambda z: m._input_embedding(z, False)[0], inp)
        e0 = x
        cos, sin = m.rope(state.pos + count, torch.device('cpu'))
        offset = 0 if fault == 'rope_rebase' else state.pos
        cos, sin = cos[offset:offset + count], sin[offset:offset + count]
        old_start = max(0, state.pos - CONTEXT)
        slots = torch.arange(old_start, state.pos) % CONTEXT
        staged = {}
        route_inputs = None
        early_values = None
        deltas = [Delta(int(t), {}, None, None, None,
                        torch.full((c.n_steps, c.top_k), -1, dtype=torch.int64),
                        torch.zeros(c.n_steps, c.top_k), (), []) for t in ids]
        if fault == 'engram_forget':
            tail = [c.vocab_size, c.vocab_size]
        else:
            tail = list(state.tail)
        histories = []
        for token in ids:
            histories.append(torch.tensor([tail], dtype=torch.int64))
            tail = [tail[-1], token]
        step_base = gate_base = 0
        for g, loops in enumerate(c.group_loop_counts):
            tied = {}
            for r in range(loops):
                if m.loop_gate is not None and r > 0:
                    x = x + m.loop_gate[gate_base + r] * e0
                for l in range(c.n_physical_layers):
                    step = step_base + r * c.n_physical_layers + l
                    bi = g * c.n_physical_layers + l
                    b = m.blocks[bi]
                    x = x + m.step_embed.weight[step]
                    h_attn = rowwise(b.attn_norm, x)
                    a = b.attn
                    linear = lambda w: rowwise(lambda z: F.linear(z, w), h_attn)
                    q = linear(a.q_proj.weight).view(1, count, c.n_heads, c.head_dim).transpose(1, 2)
                    key = self.key(g, r, l)
                    if fault == 'group_alias' and g > 0:
                        key = self.key(0, r, l)
                    if not c.kv_share_loops or r == 0:
                        k = linear(a.k_proj.weight).view(1, count, c.n_kv_heads, c.head_dim).transpose(1, 2)
                        v = linear(a.v_proj.weight).view(1, count, c.n_kv_heads, c.head_dim).transpose(1, 2)
                        q, k = apply_rotary_pos_emb(q, k, cos, sin)
                        old_k, old_v = state.rings[key]
                        staged[key] = (torch.cat([old_k[:, :, slots], k], dim=2),
                                       torch.cat([old_v[:, :, slots], v], dim=2))
                        for j, delta in enumerate(deltas):
                            delta.kv[self.key(g, r, l)] = (k[:, :, j:j + 1].clone(), v[:, :, j:j + 1].clone())
                    else:
                        q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
                    all_k, all_v = staged[key]
                    outputs = []
                    for j in range(count):
                        end = state.pos - old_start + j + 1
                        begin = max(0, end - CONTEXT)
                        kj, vj = all_k[:, :, begin:end].contiguous(), all_v[:, :, begin:end].contiguous()
                        out = F.scaled_dot_product_attention(q[:, :, j:j + 1].contiguous(),
                            kj.repeat_interleave(a.num_kv_groups, dim=1),
                            vj.repeat_interleave(a.num_kv_groups, dim=1), is_causal=False)
                        if hasattr(b, 'attn_gate'):
                            out = out * torch.sigmoid(b.attn_gate(h_attn[:, j:j + 1])).transpose(1, 2).unsqueeze(-1)
                        outputs.append(F.linear(out.transpose(1, 2).contiguous().view(1, 1, -1), a.o_proj.weight))
                    x = x + torch.cat(outputs, dim=1)
                    h = rowwise(b.ffn_norm, x)
                    shared = rowwise(b.shared_ffn, h)
                    if step == 0 and m.lookahead is not None:
                        early_values = rowwise(m.lookahead.early_norm, x + shared)
                        if c.moe_route_source == 'prev_token_early':
                            carry = (m.lookahead.default_h.view(1, 1, -1)
                                     if fault == 'early_forget' else state.early)
                            route_inputs = torch.cat([carry, early_values[:, :-1]], dim=1)
                        else:
                            route_inputs = early_values
                    ffn = shared
                    if c.use_moe:
                        if c.route_mode == 'per_step' or r == 0:
                            ridx = step if c.route_mode == 'per_step' else bi
                            src = h_attn if c.moe_route_source == 'current' else route_inputs
                            idx, gates = [], []
                            for j in range(count):
                                ii, ww = m._route(ridx, src[:, j].reshape(1, -1), False)[:2]
                                idx.append(ii); gates.append(ww)
                            idx, gates = torch.cat(idx), torch.cat(gates)
                            tied[l] = (idx, gates)
                        else:
                            idx, gates = tied[l]
                        routed = []
                        for j in range(count):
                            rr = b.experts(h[:, j].reshape(1, -1), idx[j:j + 1], gates[j:j + 1],
                                           capacity=1, collect_stats=False)[0]
                            routed.append(rr.view(1, 1, -1))
                            deltas[j].routes[step] = idx[j]
                            deltas[j].gates[step] = gates[j]
                            deltas[j].accesses.extend((bi, int(e)) for e in idx[j])
                        ffn = shared + torch.cat(routed, dim=1)
                    x = x + ffn
                    if m.engram is not None and step == c.engram_after_step:
                        ys = []
                        for j in range(count):
                            ys.append(m.engram(x[:, j:j + 1], inp[:, j:j + 1], histories[j], qat=False)[0])
                            eng = m.engram
                            ix = engram_v2_indices(inp[:, j:j + 1], eng.orders, eng.heads, eng.rows,
                                                   eng.sentinel, histories[j], eng.seed)
                            deltas[j].engram = tuple(int(v.item()) for per in ix for v in per)
                        x = torch.cat(ys, dim=1)
            step_base += loops * c.n_physical_layers
            gate_base += loops
        final = rowwise(m.final_norm, x)
        if c.head_rank is not None:
            logits = rowwise(lambda z: F.linear(F.linear(z, m.head_a.t()), m.head_b.t()), final)
        else:
            logits = rowwise(lambda z: F.linear(z, m.embedding.weight), final)
        for j, delta in enumerate(deltas):
            delta.early = (early_values[:, j:j + 1] if early_values is not None else state.early).clone()
            delta.final = final[:, j:j + 1].clone()
            delta.logits = logits[:, j:j + 1].clone()
        return deltas

    def apply(self, base, deltas, meter=None):
        out = base.clone()
        for delta in deltas:
            if out.ended:
                raise RuntimeError('cannot append after EOS')
            for key, (k, v) in delta.kv.items():
                slot = out.pos % CONTEXT
                out.rings[key][0][:, :, slot:slot + 1].copy_(k)
                out.rings[key][1][:, :, slot:slot + 1].copy_(v)
            out.pos += 1
            out.tail = (out.tail[-1], delta.token)
            out.early, out.final, out.logits = delta.early.clone(), delta.final.clone(), delta.logits.clone()
            out.routes, out.gates = delta.routes.clone(), delta.gates.clone()
            out.engram = delta.engram
            for bi, expert in delta.accesses:
                tags = out.experts[bi]
                tag = (expert, self.fingerprints[bi][expert])
                tags[:] = [old for old in tags if old[0] != expert]
                tags.append(tag)
                del tags[:-2]
            out.has_logits = True
            out.ended = out.eos is not None and delta.token == out.eos
            if meter is not None:
                meter.record('delta_install', delta.tensors())
        return out

    def step(self, state, token):
        return self.apply(state, self.evaluate(state, [token]))


class Engine:
    def __init__(self, target, draft):
        self.graphs = (target, draft)
        self.states = [g.initial() for g in self.graphs]
        self.active = None

    def reset(self, eos=None):
        if self.active is not None:
            raise RuntimeError('abort transaction before reset')
        self.states = [g.initial(s.epoch + 1, eos) for g, s in zip(self.graphs, self.states)]

    def feed(self, tokens):
        if self.active is not None:
            raise RuntimeError('transaction already active')
        for token in tokens:
            self.states = [g.step(s, token) for g, s in zip(self.graphs, self.states)]

    def begin(self, proposals):
        if self.active is not None:
            raise RuntimeError('transaction already active')
        self.active = Transaction(self, tuple(proposals))
        return self.active


class Transaction:
    def __init__(self, engine, proposals):
        if not 1 <= len(proposals) <= 8 or not all(s.has_logits and not s.ended for s in engine.states):
            raise ValueError('prefilled nonterminal state and M in 1..8 required')
        self.engine, self.ids, self.closed = engine, proposals, False
        self.meter = Meter()
        self.base = [s.clone(self.meter) for s in engine.states]
        self.base_digests = [s.digests()['all'] for s in engine.states]
        self.deltas = [g.evaluate(s, proposals) for g, s in zip(engine.graphs, self.base)]
        for lane in self.deltas:
            for d in lane:
                self.meter.record('candidate_delta', d.tensors())
        self.selected = None
        self.accepted = None
        self.repaired = False
        self._measure()

    def _measure(self):
        snapshots = sum(s.payload_bytes() for s in self.base)
        deltas = sum(d.payload_bytes() for lane in self.deltas for d in lane)
        selected = 0 if self.selected is None else sum(s.payload_bytes() for s in self.selected)
        self.meter.peak_snapshot_bytes = max(self.meter.peak_snapshot_bytes, snapshots)
        self.meter.peak_delta_bytes = max(self.meter.peak_delta_bytes, deltas)
        self.meter.peak_transaction_bytes = max(self.meter.peak_transaction_bytes,
                                                snapshots + deltas + selected + 4 * len(self.ids))

    def expected(self, position):
        logits = self.base[0].logits if position == 0 else self.deltas[0][position - 1].logits
        return int(logits.argmax(-1).item())

    def matching_prefix(self):
        for j, token in enumerate(self.ids):
            if token != self.expected(j):
                return j
            if self.base[0].eos is not None and token == self.base[0].eos:
                return j + 1
        return len(self.ids)

    def accept_prefix(self, k):
        self._open()
        if self.selected is not None or k != self.matching_prefix():
            raise ValueError('must accept exactly the verified prefix once')
        self.accepted = k
        self.selected = [g.apply(s, ds[:k], self.meter)
                         for g, s, ds in zip(self.engine.graphs, self.base, self.deltas)]
        for s in self.base:
            self.meter.record('selected_snapshot', s.tensors())
        self._measure()

    def repair(self):
        self._open()
        if (self.selected is None or self.repaired or self.accepted == len(self.ids)
                or self.selected[0].ended):
            raise ValueError('repair only first rejected position once')
        token = self.expected(self.accepted)
        fixed = []
        repair_payload = 0
        for g, s in zip(self.engine.graphs, self.selected):
            ds = g.evaluate(s, [token])
            repair_payload += ds[0].payload_bytes()
            self.meter.record('repair_delta', ds[0].tensors())
            fixed.append(g.apply(s, ds, self.meter))
        # During repair the old selected pair and new pair coexist.
        self.meter.peak_transaction_bytes = max(self.meter.peak_transaction_bytes,
            sum(s.payload_bytes() for s in self.base + self.selected + fixed)
            + sum(d.payload_bytes() for lane in self.deltas for d in lane) + 4 * len(self.ids)
            + repair_payload)
        for s in self.selected:
            self.meter.record('repair_snapshot', s.tensors())
        self.selected = fixed
        self.repaired = True
        return token

    def commit(self):
        self._open()
        if self.selected is None or (self.accepted < len(self.ids) and not self.repaired and not self.selected[0].ended):
            raise ValueError('accept and repair before commit')
        self._check_live()
        self.engine.states = self.selected
        self._close()

    def abort(self):
        self._open()
        self._check_live()
        self._close()

    def _check_live(self):
        if [s.digests()['all'] for s in self.engine.states] != self.base_digests:
            raise AssertionError('committed state mutated before publication')

    def _open(self):
        if self.closed:
            raise RuntimeError('transaction closed')

    def _close(self):
        self.closed = True
        self.engine.active = None
        self.base, self.deltas, self.selected, self.ids = [], [], None, ()
