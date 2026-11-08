"""Bounded phase-aware chat draws from a pinned provisional token store.

This is a replay component, not corpus admission or a trainer entrypoint.
Immutable stores can be extended at phase boundaries. Phase views must be
constructed and source-qualified by the caller.
"""
from __future__ import annotations

import copy
import hashlib

import numpy as np

from experiments.g2b_sft_design.chat_token_store import ChatTokenStore
from experiments.g2b_sft_design.source_catalog import _check_sha
from experiments.g2b_sft_design.templates import EOS, IGNORE


class CompactChatReplay:
    def __init__(self, store: ChatTokenStore, seed=1996):
        if not isinstance(store, ChatTokenStore) or store.count > np.iinfo(np.uint32).max:
            raise ValueError("invalid chat store")
        self.store = store
        self.store_history = [store.sha256]
        self.pending_extension = False
        self.exposures = np.zeros(store.count, dtype=np.uint8)
        self.phase_limits = np.full(store.count, 4, dtype=np.uint8)
        self.ordered = False
        self.active = np.empty(store.count, dtype=np.uint32)
        self.remaining = 0
        self.view = None
        self.pairs = {}
        self.pending_pair = None
        self.slots = {}
        self.phase = None
        self.phase_binding = self.view_digest = None
        self.phase_bindings = {}
        self.unique_labels = 0
        self.counts = {p: {"labels": 0, "masked": 0, "eos": 0} for p in ("stable", "decay", "sft")}
        self.blocks = {p: {"labels": 0, "eos": 0, "completed": []} for p in self.counts}
        self.rng = np.random.default_rng(seed)

    def extend_store(self, store):
        """Bind a checked append-only store before the next phase transition."""
        if (self.pending_extension or self.phase not in {"stable", "decay"} or not isinstance(store, ChatTokenStore)
                or store.count > np.iinfo(np.uint32).max or not store.extends(self.store)):
            raise ValueError("chat store is not a compatible extension")
        exposures = np.zeros(store.count, dtype=np.uint8)
        exposures[:len(self.exposures)] = self.exposures
        active = np.empty(store.count, dtype=np.uint32)
        active[:self.remaining] = self.active[:self.remaining]
        self.store, self.exposures, self.active = store, exposures, active
        self.phase_limits = np.full(store.count, 4, dtype=np.uint8)
        self.store_history.append(store.sha256)
        self.pending_extension = True

    def set_phase(self, phase, ordinals, binding, pairs=None, *, max_exposures=None, ordered=False):
        """Bind a sorted store-ordinal view; preserve exposures across phases."""
        _check_sha(binding)
        if (phase not in self.counts or (self.phase, phase) not in
                {(None, "stable"), ("stable", "decay"), ("decay", "sft")}):
            raise ValueError("invalid chat phase transition")
        if (not isinstance(ordinals, np.ndarray) or ordinals.dtype != np.uint32 or ordinals.ndim != 1
                or (len(ordinals) and int(ordinals[-1]) >= self.store.count)
                or np.any(ordinals[1:] <= ordinals[:-1])):
            raise ValueError("invalid sorted chat phase view")
        if type(ordered) is not bool or (ordered and phase != "sft"):
            raise ValueError("ordered replay is restricted to SFT")
        if max_exposures is None:
            limits = np.full(self.store.count, 4, dtype=np.uint8)
            limit_bytes = b""
        else:
            if (phase != "decay" or not isinstance(max_exposures, np.ndarray)
                    or max_exposures.dtype != np.uint8 or max_exposures.shape != self.exposures.shape
                    or np.any(max_exposures > 4) or np.any(self.exposures > max_exposures)):
                raise ValueError("invalid phase chat reservation limits")
            limits = max_exposures.copy()
            limit_bytes = b"\x00reservation-v1" + limits.tobytes()
        pairs = {} if pairs is None else dict(pairs)
        members = set(map(int, ordinals))
        if pairs and (phase != "sft" or any(not isinstance(k, int) or not isinstance(v, int)
                or k == v or k not in members or v not in members or pairs.get(v) != k
                for k, v in pairs.items())):
            raise ValueError("invalid paired chat view")
        self.pairs = pairs
        self.phase_limits = limits
        self.ordered = ordered
        self.pending_pair = None
        self.phase, self.phase_binding = phase, binding
        self.phase_bindings[phase] = binding
        self.view = ordinals.copy()
        pair_bytes = b"".join(int(k).to_bytes(4, "little") + int(v).to_bytes(4, "little") for k, v in sorted(pairs.items()))
        self.view_digest = hashlib.sha256(ordinals.astype("<u4", copy=False).tobytes() + pair_bytes + limit_bytes + (b"\x00ordered-v1" if ordered else b"")).hexdigest()
        eligible = self._eligible(self.exposures)
        self.active[:len(eligible)] = eligible
        self.remaining = len(eligible)
        self.slots = {int(v): i for i, v in enumerate(eligible)} if pairs or self.ordered else {}
        self.pending_extension = False

    def _eligible(self, exposures):
        eligible = self.view[exposures[self.view] < self.phase_limits[self.view]]
        if self.pairs:
            eligible = np.asarray([int(x) for x in eligible if int(x) not in self.pairs or exposures[self.pairs[int(x)]] < self.phase_limits[self.pairs[int(x)]]], dtype=np.uint32)
        return eligible

    def _remove(self, ordinal):
        slot = self.slots.pop(ordinal)
        self.remaining -= 1
        last = int(self.active[self.remaining])
        if slot < self.remaining:
            self.active[slot] = last
            self.slots[last] = slot

    def draw(self, *, ordinal=None):
        if self.pending_extension:
            raise RuntimeError("chat store extension requires next phase")
        if self.view is None or not self.remaining:
            raise RuntimeError("chat phase exhausted or unbound")
        if ordinal is not None and (not self.ordered or type(ordinal) is not int):
            raise ValueError("invalid ordered chat draw")
        if self.pending_pair is not None:
            if ordinal is not None and ordinal != self.pending_pair:
                raise ValueError("ordered chat draw splits voice pair")
            ordinal = self.pending_pair
            slot = self.slots[ordinal]
            self.pending_pair = None
            finishing_pair = True
        else:
            if ordinal is None:
                slot = int(self.rng.integers(self.remaining))
                ordinal = int(self.active[slot])
            else:
                if ordinal not in self.slots:
                    raise ValueError("ordered chat record is exhausted or out of view")
                slot = self.slots[ordinal]
            finishing_pair = False
            if ordinal in self.pairs:
                self.pending_pair = self.pairs[ordinal]
        row = self.store.get_ordinal(ordinal)
        supervised = [v for v in row["labels"] if v != IGNORE]
        if len(supervised) != row["n_labels"] or supervised.count(EOS) != 1:
            raise ValueError("stored chat label count or EOS mismatch")
        if self.exposures[ordinal] == 0:
            self.unique_labels += len(supervised)
        self.exposures[ordinal] += 1
        if self.pairs:
            if finishing_pair and (self.exposures[ordinal] == self.phase_limits[ordinal] or self.exposures[self.pairs[ordinal]] == self.phase_limits[self.pairs[ordinal]]):
                self._remove(ordinal)
                self._remove(self.pairs[ordinal])
            elif ordinal not in self.pairs and self.exposures[ordinal] == self.phase_limits[ordinal]:
                self._remove(ordinal)
        elif self.exposures[ordinal] == self.phase_limits[ordinal]:
            if self.ordered:
                self._remove(ordinal)
            else:
                self.remaining -= 1
                self.active[slot] = self.active[self.remaining]
        counts = self.counts[self.phase]
        counts["labels"] += len(supervised)
        counts["masked"] += self.store.seq_len - len(supervised)
        counts["eos"] += 1
        block = self.blocks[self.phase]
        for label in supervised:
            block["labels"] += 1
            block["eos"] += int(label == EOS)
            if block["labels"] == 250_000:
                block["completed"].append({"labels": block["labels"], "eos": block["eos"]})
                block["labels"] = block["eos"] = 0
        return row

    def require_eos_floor(self, phase):
        if phase not in self.blocks:
            raise ValueError("unknown phase")
        for index, block in enumerate(self.blocks[phase]["completed"]):
            if 100 * block["eos"] < block["labels"]:
                raise ValueError(f"{phase} EOS rate below 1% in block {index}")

    def state(self):
        if self.view is None or self.pending_extension:
            raise ValueError("chat phase not bound")
        return {"store_sha256": self.store.sha256, "store_history": list(self.store_history), "phase": self.phase,
                "phase_binding": self.phase_binding, "phase_bindings": dict(self.phase_bindings),
                "view_digest": self.view_digest, "pending_pair": self.pending_pair, "exposures": self.exposures.copy(),
                "active": self.active[:self.remaining].copy(), "unique_labels": self.unique_labels,
                "counts": copy.deepcopy(self.counts), "blocks": copy.deepcopy(self.blocks),
                "rng": copy.deepcopy(self.rng.bit_generator.state)}

    def set_state(self, state):
        if (self.view is None or self.pending_extension or state.get("store_sha256") != self.store.sha256
                or state.get("store_history") != self.store_history
                or state.get("phase") != self.phase or state.get("phase_binding") != self.phase_binding
                or state.get("view_digest") != self.view_digest):
            raise ValueError("chat replay binding changed")
        counts, active = state.get("exposures"), state.get("active")
        if (not isinstance(counts, np.ndarray) or counts.dtype != np.uint8
                or counts.shape != self.exposures.shape or np.any(counts > self.phase_limits)
                or not isinstance(active, np.ndarray) or active.dtype != np.uint32 or active.ndim != 1):
            raise ValueError("invalid chat exposure state")
        pending = state.get("pending_pair")
        if pending is not None and (not isinstance(pending, int) or pending not in self.pairs or counts[pending] >= self.phase_limits[pending]):
            raise ValueError("invalid pending chat pair")
        expected = self._eligible(counts)
        if pending is not None and counts[self.pairs[pending]] == self.phase_limits[self.pairs[pending]]:
            expected = np.sort(np.append(expected, np.asarray([pending, self.pairs[pending]], dtype=np.uint32)))
        if not np.array_equal(np.sort(active), expected):
            raise ValueError("invalid chat exposure state")
        bindings = state.get("phase_bindings")
        if not isinstance(bindings, dict) or bindings != self.phase_bindings:
            raise ValueError("invalid chat phase bindings")
        unique = state.get("unique_labels")
        if isinstance(unique, bool) or not isinstance(unique, int) or unique < 0:
            raise ValueError("invalid unique chat label count")
        rng = np.random.default_rng()
        rng.bit_generator.state = copy.deepcopy(state["rng"])
        self.exposures = counts.copy()
        self.active[:len(active)] = active
        self.remaining = len(active)
        self.slots = {int(v): i for i, v in enumerate(active)} if self.pairs or self.ordered else {}
        self.pending_pair = pending
        self.phase_bindings = dict(bindings)
        self.unique_labels = unique
        self.counts, self.blocks = copy.deepcopy(state["counts"]), copy.deepcopy(state["blocks"])
        self.rng = rng
