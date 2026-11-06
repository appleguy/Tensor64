"""Bounded, model-level CPU check of P1 TRAIN/DEV bytes; not a trainer launch.

Only the two requested roles are opened. This exercises ordinary document
targets, not the still-unavailable approved G2-B chat phase manifests.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.g2b_sft_design.templates import document, load_tokenizer
from experiments.g2b_tokenizer.train import byte_alphabet
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def iter_role(root, role, receipt, *, with_metadata=False):
    """Stream verified original bytes; never open the EVAL role."""
    if role not in {"TRAIN", "DEV"}:
        raise ValueError("only TRAIN and DEV reads are permitted")
    manifest = root / f"{role}.jsonl"
    if sha(manifest) != receipt["output_files"][manifest.name]["sha256"]:
        raise ValueError(f"{role} manifest hash mismatch")
    binary = (root / f"{role}.utf8.bin").resolve(strict=True)
    with manifest.open(encoding="utf-8") as inp, binary.open("rb") as data:
        for line in inp:
            row = json.loads(line)
            span = row["original_utf8"]
            if (row.get("schema") != "t64-p1-original-utf8-v2"
                    or row.get("role") != role.lower() or row.get("split") != role
                    or row.get("exclusion") is not None
                    or row["rights"]["private_research_only_release_unreviewed"] is not False
                    or Path(span["path"]).resolve(strict=True) != binary
                    or not isinstance(span["offset"], int) or span["offset"] < 0
                    or not isinstance(span["length"], int) or span["length"] < 1
                    or span["length"] != row["byte_len"]):
                raise ValueError(f"invalid {role} row")
            data.seek(span["offset"])
            raw = data.read(span["length"])
            if len(raw) != span["length"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError(f"{role} original bytes mismatch")
            text = raw.decode("utf-8", errors="strict")
            yield (row, text) if with_metadata else (row["doc_id"], row["sha256"], text)


def read_role(root, role, receipt, count):
    if role not in {"TRAIN", "DEV"} or not isinstance(count, int) or count < 1:
        raise ValueError("only bounded TRAIN and DEV reads are permitted")
    from itertools import islice
    rows = list(islice(iter_role(root, role, receipt), count))
    if len(rows) != count:
        raise ValueError(f"insufficient {role} rows")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--receipt-sha", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-sha", required=True)
    args = parser.parse_args()
    receipt_path = args.corpus / "receipt.json"
    if sha(receipt_path) != args.receipt_sha or sha(args.tokenizer) != args.tokenizer_sha:
        raise ValueError("receipt or tokenizer hash mismatch")
    receipt = json.loads(receipt_path.read_text())
    if (receipt["status"] != "UNCLEAN" or
            receipt["admission_verdict"] != "PASS_BOUNDED_ORIGINAL_BYTE_AND_SPLIT_CHECKS"):
        raise ValueError("unexpected admission verdict")
    train = read_role(args.corpus, "TRAIN", receipt, 4)
    dev = read_role(args.corpus, "DEV", receipt, 2)
    if {x[1] for x in train} & {x[1] for x in dev}:
        raise ValueError("selected TRAIN and DEV overlap")
    tok = load_tokenizer(args.tokenizer)
    alphabet = byte_alphabet()
    ids = [tok.token_to_id(alphabet[b]) for b in range(256)]
    inverse = {v: k for k, v in alphabet.items()}
    if None in ids or len(set(ids)) != 256 or bytes(inverse[tok.id_to_token(i)] for i in ids) != bytes(range(256)):
        raise ValueError("byte alphabet roundtrip failed")

    def batch(row):
        x, y = document(tok, row[2])
        if len(x) < 64:
            raise ValueError("selected document too short")
        return torch.tensor([x[:64]]), torch.tensor([y[:64]])

    torch.set_num_threads(1)
    torch.manual_seed(7)
    cfg = T64CSConfig(vocab_size=16384, max_seq_len=64, d_model=16, n_heads=2, n_kv_heads=1,
                      head_dim=8, n_physical_layers=1, loops=1, shared_ffn_hidden=16,
                      num_experts=2, expert_ffn_hidden=8, top_k=1, use_moe=False, use_engram=False)
    model = T64CSHybrid(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

    def update(net, opt, row):
        x, y = batch(row)
        opt.zero_grad(set_to_none=True)
        logits, aux = net(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)) + 0.01 * aux
        if not torch.isfinite(loss).item():
            raise FloatingPointError("nonfinite loss")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        if not torch.isfinite(norm).item():
            raise FloatingPointError("nonfinite gradient")
        opt.step()
        return [loss.item(), norm.item()]

    first = update(model, optimizer, train[0])
    snapshot = copy.deepcopy((model.state_dict(), optimizer.state_dict(), torch.get_rng_state()))
    continuation = [update(model, optimizer, row) for row in train[1:]]
    restored = T64CSHybrid(cfg)
    restored.load_state_dict(snapshot[0])
    restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.001)
    restored_optimizer.load_state_dict(snapshot[1])
    torch.set_rng_state(snapshot[2])
    again = [update(restored, restored_optimizer, row) for row in train[1:]]
    if continuation != again or any(not torch.equal(v, restored.state_dict()[k]) for k, v in model.state_dict().items()):
        raise AssertionError("CPU continuation differs")
    with torch.no_grad():
        dev_losses = []
        for row in dev:
            x, y = batch(row)
            logits, _ = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            if not torch.isfinite(loss).item():
                raise FloatingPointError("nonfinite DEV loss")
            dev_losses.append(loss.item())
    print(json.dumps({"status": "UNCLEAN", "kind": "bounded_admitted_document_model_canary",
                      "receipt_sha256": args.receipt_sha, "tokenizer_sha256": args.tokenizer_sha,
                      "train": [[r[0], r[1]] for r in train], "dev": [[r[0], r[1]] for r in dev],
                      "byte_roundtrip": 256, "updates": [first, *continuation],
                      "dev_losses": dev_losses, "identical_resumed_updates": len(again),
                      "limitations": "model-level document test; no admitted chat, EOS-block or trainer replay test"}, indent=2))


if __name__ == "__main__":
    main()
