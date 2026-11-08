"""Stable G2-B consumer and frozen bundle format (PREREG training materialization).

The SHA-pinned bundle is an operator freeze, not evidence of admission itself.
Its stable_chat manifest uses source_manifest v1; rights and leakage descriptors
point to independent JSON receipts naming that exact manifest. The rights receipt
must have schema t64-g2b-chat-rights-v1, status PASS, role TRAIN, manifest_sha256;
the leakage receipt has schema t64-g2b-chat-leakage-v1 and the same fields plus
checks containing 13gram, minhash, dev, eval and panels. These are input receipt
contracts, not assertions generated here. The bundle also pins branch_rules (an
existing frozen document): decay/SFT membership is not needed until the hold.
All outputs remain UNCLEAN; no launch authorization is conferred by this code.
"""
from contextlib import closing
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


def load_bundle(path, digest, tokenizer_path):
    path = Path(path).resolve(strict=True)
    bundle = json.loads(_read_pinned(path, digest))
    if not isinstance(bundle, dict) or bundle.get("schema") != "t64-g2b-production-bundle-v1" or bundle.get("status") != "UNCLEAN":
        raise ValueError("invalid G2-B production binding bundle")
    schedule = {"seeds": [1996, 1997], "updates": 22900, "branch_step": 19465,
                "batch_size": 32, "seq_len": 256, "grad_accum": 16, "warmup": 100,
                "lr": 0.002, "min_lr_frac": 0.1, "wsd_cooldown_frac": 0.15,
                "qat_bits": 4, "qat_scale": "q15", "unique_target": 5000000}
    if bundle.get("schedule") != schedule:
        raise ValueError("G2-B frozen schedule differs from PREREG")
    if hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest() != TOKENIZER:
        raise ValueError("G2-B tokenizer binding mismatch")
    def item(name, container=bundle):
        x = container.get(name)
        if not isinstance(x, dict) or set(x) != {"path", "sha256"} or not isinstance(x["path"], str) or not x["path"]:
            raise ValueError(f"G2-B missing {name} binding")
        return (path.parent / x["path"]).resolve(strict=True), x["sha256"]
    stable = bundle.get("stable_chat")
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
        if name == "leakage" and not {"13gram", "minhash", "dev", "eval", "panels"}.issubset(receipt.get("checks", [])):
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
    families = {row["source_family"] for row in manifest["records"]}
    with closing(store._connect()) as db:
        admitted = {row[0] for row in db.execute("SELECT DISTINCT source_family FROM documents")}
    if not families.issubset(admitted):
        raise ValueError("G2-B stable-chat source family is not in admitted P2 TRAIN")
    return {"sha256": digest, "manifest": manifest, "store": store,
            "root": (path.parent / root).resolve(strict=True), "schedule": schedule}


class ProductionReplay(VerifiedReplay):
    """Compact P2 windows and source-bound complete chat; original P2 DEV only."""
    def __init__(self, binding, tokenizer, seq_len, *, seed, left_len):
        train = binding["manifest"]
        self.seq_len, self.left_len, self.phase = seq_len, left_len, "stable"
        self.train_sha = self.root_train_sha = train["manifest_sha256"]
        self.tokenizer_sha = TOKENIZER
        self.g2b_p2_dev = P2AdmittedDev(binding["root"], P2_RECEIPT, TOKENIZER, tokenizer, seq_len, left_len)
        self.dev_sha = self.g2b_p2_dev.dev_sha
        self.ledger = ReplayLedger(self.train_sha)
        self.ledger.bind_phase("stable", self.train_sha)
        self.rng = np.random.default_rng(seed)
        self.uses, self.reduced_chat_draws = {}, 0
        self.train = self._pack(train, tokenizer)
        self.dev = {"general": [], "chat": []}
        self.record_identities = self._identities(self.train)
        self._reset_eligible()
        self._bind_packed()
        if not self.train["chat"] or self.train["general"]:
            raise ValueError("production stable phase requires source-bound chat only")
        self.p2 = P2GeneralReplay(binding["store"], seq_len, self.train_sha, seed=seed, left_len=left_len)
        self.val = self.g2b_p2_dev.val
        self.val_batches = self.g2b_p2_dev.val_batches

    def _draw(self, kind):
        if kind != "general":
            return super()._draw(kind)
        if not self.p2.pool.remaining:
            return None
        row = self.p2.draw()
        self.ledger.consume_indexed_general(phase=self.phase, record_id=row["doc_id"], source_id=row["source"],
            role="TRAIN", content_sha256=row["original_sha256"], pool=self.p2.pool,
            ordinal=row["ordinal"], document=row["document"])
        n = row["stop"] - row["start"]
        return {"x": row["x"][:n].tolist(), "y": row["y"][:n].tolist(), "left": row["left"].tolist()}

    def state(self):
        result = super().state()
        p2 = self.p2.state()
        p2["pool"]["exposures"] = p2["pool"]["exposures"].tobytes()
        p2["pool"]["active"] = p2["pool"]["active"].astype("<u4", copy=False).tobytes()
        result["p2_general"] = p2
        return result

    def set_state(self, state):
        p2 = dict(state["p2_general"])
        p2["pool"] = dict(p2["pool"])
        p2["pool"]["exposures"] = np.frombuffer(p2["pool"]["exposures"], dtype=np.uint8).copy()
        p2["pool"]["active"] = np.frombuffer(p2["pool"]["active"], dtype="<u4").astype(np.uint32, copy=True)
        self.p2.set_state(p2)
        super().set_state(state)
        if self.ledger.counts["stable"]["general"] != self.p2.consumed_targets():
            raise ValueError("P2 replay exposure and ledger disagree")
