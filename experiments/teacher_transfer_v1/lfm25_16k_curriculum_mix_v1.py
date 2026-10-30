#!/usr/bin/env python3
"""SCO-301: CPU-only matched curriculum-mixture schedules for 16K teacher healing.

No CUDA, inference, external service, or training. Input/output text stays in
private roots; the output contains *only token IDs and hash provenance*.
"""
from __future__ import annotations
import argparse, hashlib, json, random, re
from pathlib import Path
from typing import Any

SCHEMA = "sco301-lfm16k-curriculum-mixture-v1"
TRAIN_SHA = "4e3fa4b643be582f7a2cbb1d065b4c7ca4e6aaa7559a3d3229a3852a969e0011"
SPLIT_SHA = "467aac36a082f244c425a86a9ede0255109c7bbf990affbb55c96dff4dd9d0bb"
TOKENIZER_SHA = "893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356"
BUCKETS = ("general", "education", "dialogue")
ARMS = {
    "general_control": (100, 0, 0),
    "education_20": (80, 20, 0),
    "education_40": (60, 40, 0),
    "balanced_70_20_10": (70, 20, 10),
}
ROLE_TRAIN, ROLE_DEV = "train", "inner_dev"
FORBIDDEN = ("selection", "confirmation", "lockbox", "stage_a", "stage_b", "heldout")

class ContractError(ValueError):
    pass

def require(ok: bool, message: str) -> None:
    if not ok:
        raise ContractError(message)

def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()

def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def load_json(path: Path) -> Any:
    require(path.is_file() and not path.is_symlink(), "missing or symlink JSON input")
    return json.loads(path.read_text(encoding="utf-8"))

def canonical_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")

def allocate(budget: int, weights: tuple[int, int, int]) -> dict[str, int]:
    require(type(budget) is int and budget > 0, "budget must be a positive integer")
    require(len(weights) == 3 and sum(weights) == 100 and all(type(x) is int and x >= 0 for x in weights),
            "weights must sum to 100%")
    raw = [budget * w for w in weights]
    base = [n // 100 for n in raw]
    # Deterministic largest-remainder apportionment, keeping the total EXACT.
    ranks = sorted(range(3), key=lambda i: (-(raw[i] % 100), i))
    for i in ranks[:budget - sum(base)]:
        base[i] += 1
    require(sum(base) == budget, "apportionment lost target positions")
    return dict(zip(BUCKETS, base))

def split_groups(rows: list[dict[str, Any]]) -> None:
    seen: dict[str, str] = {}
    keys: set[str] = set()
    for row in rows:
        role = row["role"]
        require(role in (ROLE_TRAIN, ROLE_DEV), "invalid inner role")
        for key in ("source_group", "fact_cluster"):
            label = key + ":" + row[key]
            other = seen.setdefault(label, role)
            require(other == role, f"source/fact family crosses optimization and development: {label}")
        uniq = (row["bucket"], row["source_id"])
        require(str(uniq) not in keys, "duplicate source ID in registry")
        keys.add(str(uniq))

def qualified_record(row: dict[str, Any]) -> bool:
    if row.get("fixture_only") is True or row.get("approved_for_healing") is not True:
        return False
    if row.get("review_status") != "independently_source_checked":
        return False
    if row.get("role") not in (ROLE_TRAIN, ROLE_DEV):
        return False
    if row.get("bucket") not in ("education", "dialogue"):
        return False
    return True

def registry_rows(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    require(path.is_file() and not path.is_symlink(), "registry must be a regular file")
    accepted: list[dict[str, Any]] = []
    pending = {"unapproved": 0, "fixture": 0, "persona_excluded": 0}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        require(type(row) is dict, "source registry row must be a JSON object")
        for key in ("source_id", "source_group", "fact_cluster", "role", "bucket", "source_sha256", "text"):
            require(type(row.get(key)) is str and row[key], f"registry missing {key}")
        require(row["role"] in (ROLE_TRAIN, ROLE_DEV), "held-out or locked source entered registry")
        require(re.fullmatch("[0-9a-f]{64}", row["source_sha256"]) is not None, "malformed content digest")
        require(sha(row["text"].encode("utf-8")) == row["source_sha256"], "source text does not match hash")
        if row.get("topic") == "ultra_persona" or row["bucket"] == "persona":
            pending["persona_excluded"] += 1
            continue
        if row.get("fixture_only") is True:
            pending["fixture"] += 1
            continue
        if not qualified_record(row):
            pending["unapproved"] += 1
            continue
        require(row.get("provenance_locator") and
                re.fullmatch("[0-9a-f]{64}", str(row.get("source_evidence_hash", ""))) is not None,
                "approved record lacks hash-pinned non-model source provenance")
        accepted.append(row)
    split_groups(accepted)
    return accepted, pending

def general_rows(manifest: Path, split: Path, root: Path) -> list[dict[str, Any]]:
    require(file_sha(manifest) == TRAIN_SHA and file_sha(split) == SPLIT_SHA,
            "pinned 200/22 general train split changed")
    m, s = load_json(manifest), load_json(split)
    require(m.get("data_role") == "train" and m.get("label") == "UNCLEAN" and
            s.get("parent_train_manifest_sha256") == TRAIN_SHA and
            str(s.get("lockbox_access", "")).startswith("none"), "general role/lockbox mismatch")
    require(len(m["selected_documents"]) == 222 and len(s["optimization"]) == 200 and
            len(s["validation"]) == 22 and s["proof"]["normalized_content_overlap_count"] == 0,
            "general inner split count/overlap mismatch")
    parent = {r["item_key_sha256"]: r for r in m["selected_documents"]}
    result = []
    seen = set()
    base = root.resolve(strict=True)
    for role, label in (("optimization", ROLE_TRAIN), ("validation", ROLE_DEV)):
        for ref in s[role]:
            k = ref["item_key_sha256"]
            require(k in parent and k not in seen, "invalid repeated general source key")
            seen.add(k)
            row = parent[k]
            require(ref["normalized_sha256"] == row["normalized_sha256"], "general split sha mismatch")
            relative = Path(row["normalized_path"])
            require(not relative.is_absolute() and ".." not in relative.parts and
                    relative.parts[0] == "items", "unsafe general path")
            path = root / relative
            require(path.is_file() and not path.is_symlink() and base in path.resolve().parents,
                    "unavailable or unsafe general train file")
            raw = path.read_bytes()
            require(len(raw) == row["utf8_bytes"] and sha(raw) == row["normalized_sha256"],
                    "general training bytes differ from receipt")
            result.append({
                "bucket": "general", "role": label, "source_id": k,
                "source_group": "trainitem:" + k,
                "fact_cluster": "trainhash:" + row["normalized_sha256"],
                "source_sha256": row["normalized_sha256"],
                "text": raw.decode("utf-8"),
            })
    require(len(seen) == 222, "general inner split does not cover parent")
    split_groups(result)
    return result

def tokens_for_rows(rows: list[dict[str, Any]], tokenizer: Any, sequence_length: int,
                    role_filter: str = ROLE_TRAIN) -> dict[str, list[dict[str, Any]]]:
    from experiments.teacher_transfer_v1.lfm25_vocab16k_heal_train_v2 import build_token_blocks
    require(sequence_length in (64, 128), "unsupported context length")
    pools = {k: [] for k in BUCKETS}
    for row in rows:
        if row["role"] != role_filter:
            continue
        blocks, _ = build_token_blocks([{"text": row["text"]}], tokenizer, sequence_length)
        for ordinal, block in enumerate(blocks):
            if block["target_tokens"] < 1:
                continue
            pools[row["bucket"]].append({
                "source_id": row["source_id"],
                "source_group": row["source_group"],
                "source_sha256": row["source_sha256"],
                "ordinal": ordinal, "ids": block["input_ids"],
            })
    return pools

def make_arm(pools: dict[str, list[dict[str, Any]]], budget: int, weights: tuple[int, int, int],
             seed: int, max_reuse: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    quotas = allocate(budget, weights)
    require(type(max_reuse) is int and max_reuse >= 1, "invalid reuse limit")
    drawn = []
    counts = {k: 0 for k in BUCKETS}
    reuse = {k: 0 for k in BUCKETS}
    available = {k: sum(len(b["ids"]) - 1 for b in pools[k]) * max_reuse for k in BUCKETS}
    lacking = {k: {"needed": quotas[k], "capacity": available[k]} for k in BUCKETS if quotas[k] > available[k]}
    if lacking:
        return [], {"status": "blocked_capacity", "shortfall": lacking, "quotas": quotas,
                    "per_bucket_max_reuse": max_reuse}
    for bucket in BUCKETS:
        wanted = quotas[bucket]
        if wanted == 0:
            continue
        choices = list(pools[bucket])
        require(choices, "positive quota has an empty pool")
        rng = random.Random(f"{seed}:{bucket}:curriculum-v1")
        for repetition in range(max_reuse):
            if counts[bucket] >= wanted:
                break
            rng.shuffle(choices)
            for block in choices:
                remaining = wanted - counts[bucket]
                if remaining <= 0:
                    break
                target = min(remaining, len(block["ids"]) - 1)
                drawn.append({
                    "bucket": bucket, "source_id": block["source_id"],
                    "source_group": block["source_group"], "source_sha256": block["source_sha256"],
                    "block_ordinal": block["ordinal"], "reuse_round": repetition,
                    "input_ids": block["ids"][:target + 1],
                    "target_positions": target,
                })
                counts[bucket] += target
                reuse[bucket] = max(reuse[bucket], repetition + 1)
    require(counts == quotas, "mixed schedule did not fill exact target quota")
    # Shuffle entire selected blocks without leaking bucket-specific ordering;
    # same seed and same block multiset are stable across repeated runs.
    random.Random(f"{seed}:interleave-v1").shuffle(drawn)
    return drawn, {"status": "ready_cpu_schedule_only", "quotas": quotas,
                   "realized": counts, "reuse_rounds": reuse, "supervised_target_positions": budget}

def plan(*, manifest: Path, split: Path, root: Path, registry: Path, tokenizer_path: Path,
         output: Path, budget: int, seed: int, max_reuse: int, sequence_length: int) -> dict[str, Any]:
    require(not output.exists() and not output.is_symlink() and output.parent.is_dir(),
            "output must be create-only under existing private parent")
    require(file_sha(tokenizer_path) == TOKENIZER_SHA, "16K tokenizer digest mismatch")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_path))
    require(tok.get_vocab_size(with_added_tokens=True) == 16384, "effective vocabulary is not 16K")
    common = general_rows(manifest, split, root)
    curricula, pending = registry_rows(registry)
    # Source-group disjointness also applies across the two input registries.
    split_groups(common + curricula)
    dev = {b: len({x["source_group"] for x in common + curricula if x["role"] == ROLE_DEV and
                   x["bucket"] == b}) for b in BUCKETS}
    pools = tokens_for_rows(common + curricula, tok, sequence_length)
    validation_pools = tokens_for_rows(common + curricula, tok, sequence_length, ROLE_DEV)
    validation_rows = []
    for bucket in BUCKETS:
        for b in validation_pools[bucket]:
            validation_rows.append({
                "bucket": bucket, "role": ROLE_DEV,
                "source_id": b["source_id"], "source_group": b["source_group"],
                "source_sha256": b["source_sha256"],
                "block_ordinal": b["ordinal"], "input_ids": b["ids"],
                "target_positions": len(b["ids"]) - 1,
            })
    require(validation_rows and all(r["target_positions"] > 0 for r in validation_rows),
            "inner-development suite missing")
    validation_path = output / "INNER_DEV.jsonl"
    output.mkdir(mode=0o700)
    with validation_path.open("xb") as stream:
        for row in validation_rows:
            stream.write(canonical_bytes(row))
    validation_digest = file_sha(validation_path)
    capacity = {b: sum(len(x["ids"]) - 1 for x in p) for b,p in pools.items()}
    manifest_out = {
        "schema": SCHEMA, "evidence": "HOST / UNCLEAN", "quality_claim": "none",
        "training_launched": False, "cuda_used": False, "paid_inference": False,
        "input_source_roles": "general 200 optimization/22 inner_dev; curriculum independently checked only",
        "general_train_manifest_sha256": TRAIN_SHA, "general_inner_split_sha256": SPLIT_SHA,
        "curriculum_registry_sha256": file_sha(registry), "target_tokenizer_sha256": TOKENIZER_SHA,
        "sequence_length": sequence_length, "budget": budget, "seed": seed,
        "max_block_reuse": max_reuse,
        "approved_curriculum_sources": len(curricula), "pending_source_counts": pending,
        "capacity_per_epoch_targets": capacity, "dev_groups": dev,
        "inner_dev_schedule_sha256": validation_digest,
        "inner_dev_target_positions": sum(r["target_positions"] for r in validation_rows),
        "inner_dev_per_bucket_targets": {bucket: sum(r["target_positions"] for r in validation_rows if r["bucket"] == bucket)
                                         for bucket in BUCKETS},
        "persona_policy": "explicit Ultra persona excluded from healer; student tuning separate",
        "excluded_roles": list(FORBIDDEN),
        "status_by_arm": {},
        "source_disjointness": "verified exact source groups/fact clusters and inherited inner split; semantic overlap unresolved",
    }
    for arm_name, weights in ARMS.items():
        quarters = allocate(budget, weights)
        lacking_dev = [b for b in ("education","dialogue") if quarters[b] > 0 and dev[b] < 1]
        if lacking_dev:
            outcome = {"status": "blocked_missing_domain_inner_dev", "missing_dev_groups": lacking_dev,
                       "quotas": quarters}
        else:
            rows, outcome = make_arm(pools, budget, weights, seed, max_reuse)
            if rows:
                f = output / (arm_name + ".jsonl")
                with f.open("xb") as dest:
                    for record in rows:
                        dest.write(canonical_bytes(record))
                outcome["schedule_sha256"] = file_sha(f)
                outcome["training_blocks"] = len(rows)
        manifest_out["status_by_arm"][arm_name] = outcome
    (output / "RECEIPT.json").write_bytes(canonical_bytes(manifest_out))
    return manifest_out

def load_compiled_arm(root: Path, arm: str, receipt_sha256: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Read only a compiler-produced, immutable, hash-pinned private schedule.

    Does NOT grant a GPU lease, training approval, data cleanliness or quality.
    """
    require(arm in ARMS, "unrecognized arm")
    require(root.is_dir() and not root.is_symlink(), "schedule root missing or symlinked")
    receipt_file = root / "RECEIPT.json"
    require(re.fullmatch("[0-9a-f]{64}", receipt_sha256 or "") is not None and
            file_sha(receipt_file) == receipt_sha256, "schedule receipt hash differs from pin")
    receipt = load_json(receipt_file)
    require(receipt.get("schema") == SCHEMA and receipt.get("target_tokenizer_sha256") == TOKENIZER_SHA and
            receipt.get("general_train_manifest_sha256") == TRAIN_SHA and
            receipt.get("general_inner_split_sha256") == SPLIT_SHA and
            receipt.get("persona_policy", "").startswith("explicit Ultra persona excluded") and
            receipt.get("cuda_used") is False and receipt.get("training_launched") is False,
            "schedule provenance/policy changed")
    status = receipt["status_by_arm"][arm]
    require(status["status"] == "ready_cpu_schedule_only", "requested mixture arm has no approved sources or dev")
    require(receipt["sequence_length"] in (64, 128), "unsupported schedule context")
    expected = allocate(receipt["budget"], ARMS[arm])
    require(status["quotas"] == expected and status["realized"] == expected, "wrong matched quota")
    def read_rows(file: Path, digest: str, role: str) -> list[dict[str, Any]]:
        require(not file.is_symlink() and file.is_file() and file_sha(file) == digest,
                "compiled token block SHA-256 mismatch")
        rows = []
        for line in file.read_text(encoding="utf-8").splitlines():
            b = json.loads(line)
            ids = b["input_ids"]
            require(isinstance(ids, list) and 2 <= len(ids) <= receipt["sequence_length"] and
                    all(type(i) is int and 0 <= i < 16384 for i in ids), "invalid 16K token block")
            require(b["bucket"] in BUCKETS and
                    b["target_positions"] == len(ids) - 1 and
                    isinstance(b["source_group"], str) and b["source_group"] and
                    re.fullmatch("[0-9a-f]{64}", b["source_sha256"]) is not None,
                    "compiled row metadata is invalid")
            if role == ROLE_DEV:
                require(b.get("role") == ROLE_DEV, "development row role changed")
            else:
                require("role" not in b and 0 <= b["reuse_round"] < receipt["max_block_reuse"],
                        "training role/reuse semantics changed")
            rows.append({**b, "target_tokens": len(ids) - 1,
                         "eos_target_tokens": sum(i == 16378 for i in ids[1:])})
        return rows
    train = read_rows(root / (arm + ".jsonl"), status["schedule_sha256"], ROLE_TRAIN)
    dev = read_rows(root / "INNER_DEV.jsonl", receipt["inner_dev_schedule_sha256"], ROLE_DEV)
    realized = {bucket:sum(r["target_tokens"] for r in train if r["bucket"] == bucket) for bucket in BUCKETS}
    dev_count = {bucket:sum(r["target_tokens"] for r in dev if r["bucket"] == bucket) for bucket in BUCKETS}
    require(realized == expected and dev_count == receipt["inner_dev_per_bucket_targets"] and
            not ({r["source_group"] for r in train} & {r["source_group"] for r in dev}),
            "compiler totals or source-family development disjointness changed")
    return train, dev, receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest","split","root","registry","tokenizer","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--budget",type=int,default=60000)
    parser.add_argument("--seed",type=int,default=20261030)
    parser.add_argument("--max-reuse",type=int,default=2)
    parser.add_argument("--sequence-length",type=int,default=128)
    a = parser.parse_args()
    result=plan(manifest=a.manifest,split=a.split,root=a.root,registry=a.registry,
                tokenizer_path=a.tokenizer,output=a.output,budget=a.budget,seed=a.seed,
                max_reuse=a.max_reuse,sequence_length=a.sequence_length)
    print(json.dumps({"schema": SCHEMA, "receipt_sha256":file_sha(a.output/"RECEIPT.json"),
                      "capacity_per_epoch_targets":result["capacity_per_epoch_targets"],
                      "status_by_arm":result["status_by_arm"]},sort_keys=True))
if __name__=="__main__":
    main()
