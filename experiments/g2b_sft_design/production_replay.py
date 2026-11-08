"""Stable G2-B consumer and frozen bundle format (PREREG training materialization).

The SHA-pinned bundle is an operator freeze, not evidence of admission itself.
Its stable_chat manifest uses source_manifest v1; rights and leakage descriptors
point to independent JSON receipts naming that exact manifest. The rights receipt
must have schema t64-g2b-chat-rights-v1, status PASS, role TRAIN, manifest_sha256;
the leakage receipt has schema t64-g2b-chat-leakage-v1 and the same fields plus
checks containing 13gram, minhash, dev, eval, panels and references. These are input receipt
contracts, not assertions generated here. The bundle also pins branch_rules (an
existing frozen document): decay/SFT membership is not needed until the hold.
Bundle v1 fields: status UNCLEAN, exact PREREG schedule, architecture ref,
stable_chat {shard: 1, manifest, rights, leakage, chat_store}, branch_rules ref, and p2
{root, store, audit}. A ref is {path, sha256}; hashes bind file bytes, paths
are relative to the bundle (absolute paths are also allowed). The branch bundle
contains stable_bundle_sha256 and decay/sft descriptors of the same manifest,
rights, leakage and append-only chat_store refs. Chat stores are derived using
build_manifest_chat_store and must be frozen by their own SHA. The P2 admission and checker hashes are fixed in
production_p2_binding; its independently audited full-store hash is frozen by
the bundle. Decay/SFT actual membership is deliberately absent at stable step 0.
All outputs remain UNCLEAN; no launch authorization is conferred by this code.
"""
from contextlib import closing
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.g2b_sft_design.production_p2_binding import open_production_p2, P2_RECEIPT, TOKENIZER
from experiments.g2b_sft_design.p2_admitted_dev import P2AdmittedDev
from experiments.g2b_sft_design.p2_general_replay import P2GeneralReplay
from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.source_manifest import _read_pinned, read_manifest
from experiments.g2b_sft_design.verified_replay import VerifiedReplay
from experiments.g2b_sft_design.chat_token_store import ChatTokenStore
from experiments.g2b_sft_design.compact_chat_replay import CompactChatReplay
from experiments.g2b_sft_design.templates import PAD, chat
from experiments.g2b_sft_design.capacity_projection import general_capacity, conservative_plan, bind_stable_record_bounds

MICRO_BATCH_NOTE = ("4090 OOM mitigation: 16 sequences per micro-batch x 32 accumulation x 256 tokens "
                    "= 131072 input slots and 512 replay windows per optimizer update; "
                    "unchanged update count, LR schedule and window order. Verify QAT memory headroom.")


def receipt_dev_sha(root):
    from experiments.g2b_sft_design.production_p2_binding import _pinned_json
    return _pinned_json(Path(root) / "receipt.json", P2_RECEIPT)["output_files"]["DEV.jsonl"]["sha256"]


def load_bundle(path, digest, tokenizer_path, *, allow_unplanned=False):
    path = Path(path).resolve(strict=True)
    bundle = json.loads(_read_pinned(path, digest))
    if not isinstance(bundle, dict) or bundle.get("schema") != "t64-g2b-production-bundle-v1" or bundle.get("status") != "UNCLEAN":
        raise ValueError("invalid G2-B production binding bundle")
    preflight = bundle.get("capacity_preflight")
    if (not isinstance(preflight, dict) or preflight.get("schema") != "t64-g2b-conservative-capacity-v1") and not allow_unplanned:
        raise ValueError("G2-B missing conservative capacity preflight; re-finalize bundle")
    schedule = {"seeds": [1996, 1997], "updates": 22900, "branch_step": 19465,
                "batch_size": 32, "seq_len": 256, "grad_accum": 16, "warmup": 100,
                "lr": 0.002, "min_lr_frac": 0.1, "wsd_cooldown_frac": 0.15,
                "qat_bits": 4, "qat_scale": "q15", "unique_target": 5000000}
    provided = bundle.get("schedule")
    seeds = provided.get("seeds") if isinstance(provided, dict) else None
    if (not isinstance(seeds, list) or not seeds
            or any(type(seed) is not int or seed < 0 or seed >= 2**32 for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("G2-B frozen seed list is invalid")
    schedule["seeds"] = seeds
    # Preserve read compatibility with old 32x16 bundle/checkpoint pins. New
    # 16x32 bundles are exact-bound including both the CLI alias and memory note.
    if provided.get("micro_batch") == 16:
        schedule.update({"batch_size": 16, "micro_batch": 16, "grad_accum": 32,
                         "memory_note": MICRO_BATCH_NOTE})
    reduced = bundle.get("reduced_data_exposure", False)
    if type(reduced) is not bool:
        raise ValueError("invalid reduced-data flag")
    if reduced:
        updates = provided.get("updates")
        if (type(updates) is not int or updates < 120 or updates >= 22900 or updates % 20
                or provided.get("branch_step") != updates * 17 // 20):
            raise ValueError("invalid reduced-data schedule")
        schedule["updates"], schedule["branch_step"] = updates, updates * 17 // 20
    if provided != schedule:
        raise ValueError("G2-B frozen schedule differs from PREREG")
    if hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest() != TOKENIZER:
        raise ValueError("G2-B tokenizer binding mismatch")
    def item(name, container=bundle):
        x = container.get(name)
        if not isinstance(x, dict) or set(x) != {"path", "sha256"} or not isinstance(x["path"], str) or not x["path"]:
            raise ValueError(f"G2-B missing {name} binding")
        return (path.parent / x["path"]).resolve(strict=True), x["sha256"]
    trajectory = None
    if bundle.get("trajectory_bound") is not None:
        from experiments.g2b_sft_design.trajectory import validate_rule
        trajectory_path, trajectory_sha = item("trajectory_bound")
        trajectory = validate_rule(json.loads(_read_pinned(trajectory_path, trajectory_sha)))
    elif not allow_unplanned:
        raise ValueError("G2-B missing pinned trajectory bound; re-finalize bundle")
    arch_path, arch_sha = item("architecture")
    _read_pinned(arch_path, arch_sha)
    stable = bundle.get("stable_chat")
    fallback = stable == "none"
    if fallback:
        if bundle.get("fallback_decay_chat_ratio") != [61, 120]:
            raise ValueError("G2-B general-only fallback requires the pinned proposed decay mix")
        manifest = {"manifest_sha256": digest, "records": [], "phase": "stable"}
    else:
        if not isinstance(stable, dict) or stable.get("shard") != 1:
            raise ValueError("G2-B missing stable-chat admission binding")
        manifest_path, manifest_sha = item("manifest", stable)
        manifest = read_manifest(manifest_path, manifest_sha, "TRAIN")
        if (manifest["phase"] != "stable" or manifest["synthetic"]
                or not manifest["records"] or any(row["kind"] != "chat" for row in manifest["records"])):
            raise ValueError("G2-B stable-chat manifest must be non-synthetic TRAIN chat")
        # Synthetic fixtures are never a production route, including the older
        # labelled mixed-canary marker, which read_manifest intentionally ignores.
        source_meta = json.loads(_read_pinned(manifest_path, manifest_sha))
        if source_meta.get("fixture_kind") is not None:
            raise ValueError("G2-B fixture manifest is not production admission")
        receipt_digests = []
        for name in ("rights", "leakage"):
            p, h = item(name, stable)
            receipt = json.loads(_read_pinned(p, h))
            if (not isinstance(receipt, dict) or receipt.get("schema") != f"t64-g2b-chat-{name}-v1"
                    or receipt.get("status") != "PASS" or receipt.get("role") != "TRAIN"
                    or receipt.get("manifest_sha256") != manifest_sha):
                raise ValueError(f"G2-B stable-chat {name} receipt mismatch")
            if name == "leakage" and not {"13gram", "minhash", "dev", "eval", "panels", "references"}.issubset(receipt.get("checks", [])):
                raise ValueError("G2-B stable-chat leakage receipt lacks required screening")
            receipt_digests.append(h)
        if receipt_digests[0] == receipt_digests[1]:
            raise ValueError("G2-B rights and leakage receipts must be independent")
    p, h = item("branch_rules")
    rules = json.loads(_read_pinned(p, h))
    if rules != {"schema": "t64-g2b-branch-rules-v1", "phases": ["decay", "sft"],
                 "role": "TRAIN", "max_cumulative_chat_uses": 4,
                 "rights_and_independent_leakage_required": True}:
        raise ValueError("G2-B branch acceptance rules differ from PREREG")
    p2 = bundle.get("p2")
    if not isinstance(p2, dict):
        raise ValueError("G2-B missing P2 store binding")
    root = p2.get("root")
    if not isinstance(root, str) or not root:
        raise ValueError("G2-B missing P2 original receipt root")
    store_path, store_sha = item("store", p2)
    audit_path, audit_sha = item("audit", p2)
    store = open_production_p2(root=(path.parent / root), tokenizer=tokenizer_path,
                               store=store_path, store_sha256=store_sha,
                               audit=audit_path, audit_sha256=audit_sha)
    sft_policy = bundle.get("sft_policy", "fixed-1280")
    if sft_policy not in {"fixed-1280", "chat-scaled"}:
        raise ValueError("unsupported G2-B SFT policy")
    chat_store = None
    if not fallback:
        families = {row["source_family"] for row in manifest["records"]}
        with closing(store._connect()) as db:
            admitted = {row[0] for row in db.execute("SELECT DISTINCT source_family FROM documents")}
        if not families.issubset(admitted):
            raise ValueError("G2-B stable-chat source family is not in admitted P2 TRAIN")
        chat_path, chat_sha = item("chat_store", stable)
        chat_store = ChatTokenStore(chat_path, chat_sha)
        if (chat_store.seq_len != schedule["seq_len"] or chat_store.tokenizer_sha != TOKENIZER
                or chat_store.dev_sha != receipt_dev_sha(path.parent / root)):
            raise ValueError("G2-B stable chat store configuration mismatch")
    report = bundle.get("capacity_preflight")
    if isinstance(report, dict) and report.get("schema") == "t64-g2b-conservative-capacity-v1":
        windows, labels = general_capacity(store.lengths(), schedule["seq_len"])
        expected = conservative_plan(windows, labels, report.get("future_chat_unique_labels"), stable_general_only=fallback)
        bind_stable_record_bounds(expected, manifest, chat_store)
        if report != expected or schedule["updates"] != expected["main_updates"] or reduced != expected["reduced_data_exposure"]:
            raise ValueError("G2-B conservative capacity binding mismatch")
    elif reduced:
        raise ValueError("reduced-data schedule requires conservative capacity binding")
    return {"sha256": digest, "manifest": manifest, "store": store, "chat_store": chat_store,
            "root": (path.parent / root).resolve(strict=True), "schedule": schedule,
            "architecture_sha256": arch_sha, "stable_general_only": fallback, "sft_policy": sft_policy,
            "trajectory": trajectory}


def load_branch_bundle(path, digest, stable_binding, *, allow_unplanned=False):
    """Verify frozen decay and SFT admissions at the step-19465 hold.

    This does not run SFT. Every phase has independent, hash-pinned rights and
    leakage receipts; the branch bundle is tied to the original stable bundle.
    """
    path = Path(path).resolve(strict=True)
    payload = json.loads(_read_pinned(path, digest))
    if (not isinstance(payload, dict) or payload.get("schema") != "t64-g2b-branch-bundle-v1"
            or payload.get("stable_bundle_sha256") != stable_binding["sha256"]):
        raise ValueError("G2-B branch bundle stable binding mismatch")
    with closing(stable_binding["store"]._connect()) as db:
        families = {row[0] for row in db.execute("SELECT DISTINCT source_family FROM documents")}
    result = {"sha256": digest}
    identities = {}
    for record in stable_binding["manifest"]["records"]:
        identities[record["record_id"]] = (record["source_id"], record["source_family"], record["turns"])
    for phase in ("decay", "sft"):
        desc = payload.get(phase)
        if not isinstance(desc, dict):
            raise ValueError(f"G2-B missing {phase} admission binding")
        def get(name):
            ref = desc.get(name)
            if not isinstance(ref, dict) or set(ref) != {"path", "sha256"} or not isinstance(ref["path"], str) or not ref["path"]:
                raise ValueError(f"G2-B missing {phase} {name} binding")
            return (path.parent / ref["path"]).resolve(strict=True), ref["sha256"]
        mp, mh = get("manifest")
        manifest = read_manifest(mp, mh, "TRAIN", allow_empty_sft=(phase == "sft" and stable_binding.get("sft_policy") == "chat-scaled"))
        meta = json.loads(_read_pinned(mp, mh))
        if (manifest["phase"] != phase or manifest["synthetic"] or meta.get("fixture_kind") is not None
                or (not manifest["records"] and not (phase == "sft" and meta.get("empty_sft") is True))
                or any(r["kind"] != "chat" for r in manifest["records"])
                or not {r["source_family"] for r in manifest["records"]}.issubset(families)):
            raise ValueError(f"G2-B {phase} manifest is not admitted TRAIN chat from P2 families")
        digests = []
        for name in ("rights", "leakage"):
            p, h = get(name)
            receipt = json.loads(_read_pinned(p, h))
            if (not isinstance(receipt, dict) or receipt.get("schema") != f"t64-g2b-chat-{name}-v1"
                    or receipt.get("status") != "PASS" or receipt.get("role") != "TRAIN"
                    or receipt.get("manifest_sha256") != mh):
                raise ValueError(f"G2-B {phase} {name} receipt mismatch")
            if name == "leakage" and not {"13gram", "minhash", "dev", "eval", "panels", "references"}.issubset(receipt.get("checks", [])):
                raise ValueError(f"G2-B {phase} leakage receipt lacks screening")
            digests.append(h)
        if digests[0] == digests[1]:
            raise ValueError(f"G2-B {phase} receipts must be independent")
        for record in manifest["records"]:
            identity = (record["source_id"], record["source_family"], record["turns"])
            if record["record_id"] in identities and identities[record["record_id"]] != identity:
                raise ValueError("G2-B chat record identity differs across phases")
            identities[record["record_id"]] = identity
        store_path, store_sha = get("chat_store")
        store = ChatTokenStore(store_path, store_sha)
        previous = stable_binding["chat_store"] if phase == "decay" else result["decay_store"]
        if previous is None:
            if (store.seq_len != stable_binding["schedule"]["seq_len"] or store.tokenizer_sha != TOKENIZER
                    or store.dev_sha != receipt_dev_sha(stable_binding["root"])):
                raise ValueError("G2-B first decay chat store configuration mismatch")
        elif not store.extends(previous):
            raise ValueError(f"G2-B {phase} chat store is not an append-only extension")
        result[phase] = manifest
        result[phase + "_store"] = store
    scaled = payload.get("scaled_sft")
    if stable_binding.get("sft_policy", "fixed-1280") == "chat-scaled" and not allow_unplanned:
        if not isinstance(scaled, dict) or scaled.get("schema") != "t64-g2b-scaled-branch-v1":
            raise ValueError("G2-B scaled SFT requires a finalized branch plan")
        plan = scaled.get("plan")
        if not isinstance(plan, dict) or plan.get("schema") != "t64-g2b-chat-scaled-plan-v1":
            raise ValueError("invalid G2-B scaled SFT plan")
        stream = plan.get("window_record_ids")
        if not isinstance(stream, list) or any(not isinstance(rid, str) for rid in stream):
            raise ValueError("invalid G2-B scaled SFT stream")
        stream_sha = hashlib.sha256(json.dumps(stream, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
        updates, warmup = plan.get("updates"), plan.get("warmup")
        if (type(updates) is not int or updates < 0 or type(warmup) is not int
                or stream_sha != plan.get("window_stream_sha256")
                or len(stream) != updates * 512
                or plan.get("selected_windows") != len(stream)
                or plan.get("status") != ("skipped" if updates == 0 else "planned")
                or (updates and updates < 16)
                or warmup != (0 if updates == 0 else min(128, (updates + 9) // 10))
                or scaled.get("seed") not in stable_binding["schedule"]["seeds"]):
            raise ValueError("invalid G2-B scaled SFT schedule or stream")
        from experiments.g2b_sft_design.chat_scaled_plan import checkpoint_selection
        if scaled.get("checkpoint_selection") != checkpoint_selection(updates):
            raise ValueError("invalid G2-B checkpoint selection binding")
        from experiments.g2b_sft_design.source_catalog import _check_sha
        _check_sha(scaled.get("hold_checkpoint_sha256"))
        _check_sha(scaled.get("draft_branch_sha256"))
        try:
            limits = bytes.fromhex(scaled["decay_limits_hex"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("invalid G2-B decay reservation") from exc
        if len(limits) != result["decay_store"].count or any(n > 4 for n in limits):
            raise ValueError("invalid G2-B decay reservation")
        members = {r["record_id"] for r in result["sft"]["records"]}
        if not set(stream).issubset(members):
            raise ValueError("scaled SFT stream contains unadmitted record")
        result["scaled_sft"] = scaled
    return result


class ProductionReplay(VerifiedReplay):
    """Compact P2/general and chat replay with original P2 DEV validation."""
    def __init__(self, binding, tokenizer, seq_len, *, seed, left_len):
        train = binding["manifest"]
        self.seq_len, self.left_len, self.phase = seq_len, left_len, "stable"
        self.train_sha = self.root_train_sha = train["manifest_sha256"]
        self.tokenizer_sha = TOKENIZER
        self.g2b_p2_dev = P2AdmittedDev(binding["root"], P2_RECEIPT, TOKENIZER, tokenizer, seq_len, left_len)
        self.dev_sha = self.g2b_p2_dev.dev_sha
        self.ledger = ReplayLedger(self.train_sha)
        self.ledger.bind_phase("stable", self.train_sha)
        self.reduced_chat_draws = 0
        self.general_only_stable = binding.get("stable_general_only", False)
        self.chat_seed = seed
        self.scaled_plan = None
        self.scaled_cursor = 0
        self.scaled_ordinals = None
        self._chat = None
        if not self.general_only_stable:
            self._chat = CompactChatReplay(binding["chat_store"], seed=seed)
            self._chat.set_phase("stable", self._chat_view(train, tokenizer, binding["chat_store"]), self.train_sha)
        self.p2 = P2GeneralReplay(binding["store"], seq_len, self.train_sha, seed=seed, left_len=left_len)
        self.general_eligible_labels = general_capacity(self.p2.pool.spans.lengths, seq_len)[1]
        self.val = self.g2b_p2_dev.val
        self.val_batches = self.g2b_p2_dev.val_batches

    def _chat_view(self, manifest, tokenizer, store):
        if (store.seq_len != self.seq_len or store.tokenizer_sha != self.tokenizer_sha
                or store.dev_sha != self.dev_sha
                or (not manifest["records"] and manifest.get("phase") != "sft")):
            raise ValueError("G2-B chat store configuration mismatch")
        ordinals = []
        for record in manifest["records"]:
            if record["kind"] != "chat":
                raise ValueError("G2-B phase contains non-chat record")
            found = store._db.execute("SELECT rowid, record_sha256 FROM chat WHERE record_id=?",
                                      (record["record_id"],)).fetchone()
            if found is None:
                raise ValueError("G2-B chat record absent from token store")
            ordinal = found[0] - 1
            digest = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":")).encode("utf-8")).digest()
            row = store.get_ordinal(ordinal)
            x, y = chat(tokenizer, record["turns"], max_tokens=self.seq_len)
            audit = ReplayLedger(manifest["manifest_sha256"])
            audit.bind_phase("stable", manifest["manifest_sha256"])
            audit.consume_chat(phase="stable", record_id=record["record_id"], source_id=record["source_id"],
                               role=record["role"], inputs=x, labels=y)
            if (found[1] != digest or row["source_id"] != record["source_id"]
                    or row["inputs"] != x or row["labels"] != y):
                raise ValueError("G2-B chat token store differs from source manifest")
            ordinals.append(ordinal)
        return np.asarray(sorted(ordinals), dtype=np.uint32)

    def _sft_pairs(self, manifest, store):
        # Optional pair_id/voice metadata is source-hashed and checked against
        # the token store by _chat_view before it influences sampling.
        groups = {}
        for record in manifest["records"]:
            pair, voice = record.get("pair_id"), record.get("voice")
            if pair is None and voice is None:
                continue
            if not isinstance(pair, str) or not pair or voice not in {"neutral", "ultra"}:
                raise ValueError("invalid SFT pair metadata")
            group = groups.setdefault(pair, {})
            if voice in group:
                raise ValueError("duplicate SFT pair voice")
            ordinal = store._db.execute("SELECT rowid FROM chat WHERE record_id=?", (record["record_id"],)).fetchone()[0] - 1
            group[voice] = (ordinal, record)
        pairs = {}
        for group in groups.values():
            if set(group) != {"neutral", "ultra"}:
                raise ValueError("incomplete SFT voice pair")
            n, u = group["neutral"], group["ultra"]
            nr, ur = n[1], u[1]
            if (nr["turns"][:-1] != ur["turns"][:-1] or nr["turns"][-1][0] != "assistant"
                    or ur["turns"][-1][0] != "assistant" or nr["source_family"] != ur["source_family"]
                    or nr.get("p2_doc_ids") != ur.get("p2_doc_ids")):
                raise ValueError("paired SFT question or grounding differs")
            pairs[n[0]], pairs[u[0]] = u[0], n[0]
        return pairs

    def configure_scaled(self, scaled):
        if self.phase != "stable" or self.scaled_plan is not None:
            raise ValueError("scaled SFT plan must bind before decay")
        self.scaled_plan = scaled
        self.scaled_cursor = 0

    def transition_decay(self, train, tokenizer, store, *, max_exposures=None):
        self._transition_chat("decay", train, tokenizer, store, max_exposures=max_exposures)

    def transition_sft(self, train, tokenizer, store, *, ordered=False):
        self._transition_chat("sft", train, tokenizer, store, ordered=ordered)
        if self.scaled_plan is not None:
            if not ordered:
                raise ValueError("scaled SFT requires ordered replay")
            mapping = {r[0]: r[1] - 1 for r in store._db.execute("SELECT record_id,rowid FROM chat")}
            try:
                self.scaled_ordinals = [mapping[rid] for rid in self.scaled_plan["plan"]["window_record_ids"]]
            except KeyError as exc:
                raise ValueError("scaled SFT record missing from store") from exc

    def _transition_chat(self, phase, train, tokenizer, store, *, max_exposures=None, ordered=False):
        if (self.phase, phase) not in {("stable", "decay"), ("decay", "sft")} or train.get("phase") != phase:
            raise ValueError("invalid G2-B chat phase transition")
        if self._chat is not None and not store.extends(self._chat.store):
            raise ValueError("G2-B chat store is not an append-only extension")
        view = self._chat_view(train, tokenizer, store)
        pairs = self._sft_pairs(train, store) if phase == "sft" else None
        if self._chat is None:
            if not self.general_only_stable or phase != "decay":
                raise ValueError("invalid initial fallback chat phase")
            self._chat = CompactChatReplay(store, seed=self.chat_seed)
            self._chat.set_phase("stable", np.empty(0, dtype=np.uint32), self.root_train_sha)
        else:
            self._chat.extend_store(store)
        self._chat.set_phase(phase, view, train["manifest_sha256"], pairs=pairs, max_exposures=max_exposures, ordered=ordered)
        self.ledger.bind_phase(phase, train["manifest_sha256"])
        self.train_sha, self.phase = train["manifest_sha256"], phase
        if phase in {"decay", "sft"}:
            self.p2.pool.set_view(np.arange(len(self.p2.pool.exposures), dtype=np.uint32), binding=self.train_sha)

    def batch(self, batch_size, device):
        if batch_size <= 0:
            raise ValueError("batch size must be positive")
        rows = []
        for _ in range(batch_size):
            if self.phase == "sft" and self.scaled_plan is not None:
                if self.scaled_cursor >= len(self.scaled_ordinals):
                    raise RuntimeError("scaled SFT stream exhausted")
                row = self._draw("chat", ordinal=self.scaled_ordinals[self.scaled_cursor])
                if row is None:
                    raise RuntimeError("scaled SFT reservation exhausted")
                self.scaled_cursor += 1
                rows.append(row)
                continue
            if self.general_only_stable and self.phase == "stable":
                kind = "general"
            elif self.general_only_stable and self.phase == "decay":
                n = self.ledger.counts["decay"]
                kind = "chat" if 120 * n["chat"] < 61 * (n["general"] + n["chat"]) else "general"
            else:
                kind = self.ledger.next_kind(self.phase)
            row = self._draw(kind)
            if row is None and kind == "chat":
                # PREREG: reduce the chat share first, never the record cap.
                row = self._draw("general")
                if row is not None:
                    self.reduced_chat_draws += 1
            if row is None:
                raise RuntimeError("general replay exhausted without exceeding four-use cap")
            rows.append(row)
        return self._tensor_batch(rows, device)

    def _draw(self, kind, *, ordinal=None):
        if ordinal is not None and (kind != "chat" or self.phase != "sft"):
            raise ValueError("ordered draws require SFT chat")
        if kind == "chat":
            if not self._chat.remaining:
                return None
            row = self._chat.draw(ordinal=ordinal)
            counts = self._chat.counts[self.phase]
            self.ledger.counts[self.phase]["chat"] = counts["labels"]
            self.ledger.counts[self.phase]["eos"] = counts["eos"]
            self.ledger.counts[self.phase]["masked"] += self.seq_len - row["n_labels"]
            self.ledger.blocks[self.phase] = copy.deepcopy(self._chat.blocks[self.phase])
            self.ledger.unique_chat_labels = self._chat.unique_labels
            self.ledger.chat_exposures += 1
            return {"x": row["inputs"], "y": row["labels"], "left": [PAD] * self.left_len}
        if not self.p2.pool.remaining:
            return None
        row = self.p2.draw()
        self.ledger.consume_indexed_general(phase=self.phase, record_id=row["doc_id"], source_id=row["source"],
            role="TRAIN", content_sha256=row["original_sha256"], pool=self.p2.pool,
            ordinal=row["ordinal"], document=row["document"])
        n = row["stop"] - row["start"]
        return {"x": row["x"][:n].tolist(), "y": row["y"][:n].tolist(), "left": row["left"].tolist()}

    def state(self):
        p2 = self.p2.state()
        p2["pool"]["exposures"] = p2["pool"]["exposures"].tobytes()
        p2["pool"]["active"] = p2["pool"]["active"].astype("<u4", copy=False).tobytes()
        compact = None if self._chat is None else self._chat.state()
        if compact is not None:
            compact["exposures"] = compact["exposures"].tobytes()
            compact["active"] = compact["active"].astype("<u4", copy=False).tobytes()
        return {"version": 2, "train_sha": self.train_sha, "root_train_sha": self.root_train_sha,
                "dev_sha": self.dev_sha, "phase": self.phase, "seq_len": self.seq_len,
                "left_len": self.left_len, "tokenizer_sha": self.tokenizer_sha,
                "ledger": self.ledger.state(), "p2_general": p2, "compact_chat": compact,
                "stable_general_only": self.general_only_stable, "reduced_chat_draws": self.reduced_chat_draws,
                "scaled_cursor": self.scaled_cursor if self.scaled_plan is not None else None,
                "scaled_stream_sha256": self.scaled_plan["plan"]["window_stream_sha256"] if self.scaled_plan is not None else None}

    def set_state(self, state):
        if (state.get("version") != 2 or
                (state.get("train_sha"), state.get("root_train_sha"), state.get("dev_sha"), state.get("phase"),
                 state.get("seq_len"), state.get("left_len"), state.get("tokenizer_sha")) !=
                (self.train_sha, self.root_train_sha, self.dev_sha, self.phase,
                 self.seq_len, self.left_len, self.tokenizer_sha)):
            raise ValueError("G2-B replay configuration changed during resume")
        cursor = state.get("scaled_cursor")
        stream_sha = state.get("scaled_stream_sha256")
        if self.scaled_plan is None:
            if cursor is not None or stream_sha is not None:
                raise ValueError("scaled SFT plan missing on resume")
        else:
            if (type(cursor) is not int or cursor < 0
                    or stream_sha != self.scaled_plan["plan"]["window_stream_sha256"]
                    or cursor > len(self.scaled_plan["plan"]["window_record_ids"])
                    or (self.phase != "sft" and cursor != 0)):
                raise ValueError("scaled SFT checkpoint cursor mismatch")
            self.scaled_cursor = cursor
        reduced = state.get("reduced_chat_draws", 0)
        if type(reduced) is not int or reduced < 0:
            raise ValueError("invalid reduced chat draw count")
        self.reduced_chat_draws = reduced
        p2 = dict(state["p2_general"])
        p2["pool"] = dict(p2["pool"])
        p2["pool"]["exposures"] = np.frombuffer(p2["pool"]["exposures"], dtype=np.uint8).copy()
        p2["pool"]["active"] = np.frombuffer(p2["pool"]["active"], dtype="<u4").astype(np.uint32, copy=True)
        self.p2.set_state(p2)
        if state.get("stable_general_only", False) != self.general_only_stable:
            raise ValueError("G2-B stable fallback mode changed")
        raw_compact = state["compact_chat"]
        if self._chat is None:
            if raw_compact is not None or self.phase != "stable":
                raise ValueError("G2-B fallback chat state mismatch")
            self.ledger = ReplayLedger.from_state(state["ledger"], self.root_train_sha)
            if (self.ledger.phase_manifests != {"stable": self.root_train_sha}
                    or self.ledger.unique_chat_labels or self.ledger.chat_exposures
                    or self.ledger.counts["stable"]["chat"]
                    or self.ledger.counts["stable"]["general"] != self.p2.consumed_targets()):
                raise ValueError("G2-B fallback exposure mismatch")
            return
        if raw_compact is None:
            raise ValueError("G2-B missing compact chat state")
        compact = dict(raw_compact)
        compact["exposures"] = np.frombuffer(compact["exposures"], dtype=np.uint8).copy()
        compact["active"] = np.frombuffer(compact["active"], dtype="<u4").astype(np.uint32, copy=True)
        self._chat.set_state(compact)
        self.ledger = ReplayLedger.from_state(state["ledger"], self.root_train_sha)
        if (self.ledger.phase_manifests != self._chat.phase_bindings
                or self.ledger.unique_chat_labels != self._chat.unique_labels
                or self.ledger.chat_exposures != int(np.sum(self._chat.exposures, dtype=np.uint64))
                or sum(self.ledger.counts[p]["general"] for p in ("stable", "decay", "sft")) != self.p2.consumed_targets()):
            raise ValueError("G2-B replay exposures disagree with ledger")
        if self.scaled_plan is not None and self.ledger.counts["sft"]["eos"] != self.scaled_cursor:
            raise ValueError("scaled SFT cursor disagrees with exposure ledger")
        for phase in ("stable", "decay", "sft"):
            if (self.ledger.counts[phase]["chat"] != self._chat.counts[phase]["labels"]
                    or self.ledger.counts[phase]["eos"] != self._chat.counts[phase]["eos"]
                    or self.ledger.blocks[phase] != self._chat.blocks[phase]):
                raise ValueError("G2-B compact chat accounting disagrees with ledger")
