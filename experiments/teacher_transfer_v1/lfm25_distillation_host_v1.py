#!/usr/bin/env python3
"""HOST-only, UNCLEAN: rank LFM candidates on train and measure byte boundaries.

Reads only explicitly pinned train/selection/confirmation receipts; never lockbox.
No model, teacher probability, GPU, Engram, or training-quality measurement.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from lightning16k_stage1 import select_candidates
from teacher_cache_packet import plan_window
from tt_common import bytes_to_unicode, sha256_file, token_bytes

RESIDUALS = [
    "Legacy General-root 178 train and 4 validation hits remain unmapped.",
    "297 train and 2 Q16 selection lexical candidates excluded, not independently dispositioned.",
    "No semantic/source-family or SFT all-turn scan; no clean-data claim.",
    "Stage A is selection and Stage B is confirmation, not train; never cache either for training.",
]
ROLE_SHA = {
    "train": "a0927c91cc72c7d3a636edcf10b8a6ee381cfd591d98db8e25ea42f2a80ddd8a",
    "selection": "df599803330f550124a63375861830755ec31603d443a48626036caf837a3ddd",
    "confirmation": "ffa41bb9977d9719b8159999774c351b957a998361623bd0e8680839e2ba160d",
}


def role_items(root: Path, role: str):
    if role not in ROLE_SHA:
        raise ValueError("Only train, selection, confirmation CPU diagnostics are permitted")
    receipt = root / f"{role}.receipt.json"
    if sha256_file(receipt) != ROLE_SHA[role]:
        raise ValueError("role receipt hash mismatch")
    data = json.loads(receipt.read_text())
    if data["role"] != role:
        raise ValueError("role mismatch")
    base = (root / role).resolve()
    for item in data["items"]:
        path = (base / item["source_path"]).resolve()
        if not path.is_relative_to(base):
            raise ValueError("source path outside role")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != item["source_sha256"]:
            raise ValueError("source bytes mismatch")
        yield raw.decode("utf8", errors="strict")


def batches(items, n=128):
    group = []
    for x in items:
        group.append(x)
        if len(group) == n:
            yield group
            group = []
    if group:
        yield group


def roundtrip(tok, text):
    enc = tok.encode(text, add_special_tokens=False)
    added = set(tok.get_added_tokens_decoder())
    if any(i in added for i in enc.ids):
        raise ValueError("literal_added_token")
    pieces = [token_bytes(t) for t in enc.tokens]
    if any(p is None or not p for p in pieces) or b"".join(pieces) != text.encode():
        raise ValueError("byte_roundtrip")
    return enc.ids, np.cumsum([len(p) for p in pieces])


def metrics(root, role, teacher, students, *, max_docs=0):
    total = {k: Counter() for k in students}
    for di, text in enumerate(role_items(root, role)):
        if max_docs and di >= max_docs:
            break
        for name, student in students.items():
            row = total[name]
            row["documents"] += 1
            try:
                ti, te = roundtrip(teacher, text)
                si, se = roundtrip(student, text)
            except ValueError as exc:
                row["rejected_document_" + str(exc)] += 1
                continue
            # Terminal text boundary is reported in boundary coverage, but has no
            # next ordinary text token. It is excluded from valid-target counts.
            shared = np.isin(se, te)
            row.update(utf8_bytes=len(text.encode()), student_tokens=len(si), teacher_tokens=len(ti),
                       aligned_ends=int(shared.sum()), attempted_next_token_positions=max(len(si)-1, 0),
                       structurally_valid_next_token_positions=int(shared[:-1].sum()))
            row["nonshared_next_token_positions"] += int((~shared[:-1]).sum())
        if (di + 1) % 10000 == 0:
            print(f"HOST {role}: {di+1} documents", flush=True)
    result = {}
    for name, row in total.items():
        result[name] = dict(row)
        result[name].update(
            boundary_coverage=row["aligned_ends"] / max(row["student_tokens"], 1),
            structural_valid_target_rate=row["structurally_valid_next_token_positions"] / max(row["attempted_next_token_positions"], 1),
            bytes_per_student_token=row["utf8_bytes"] / max(row["student_tokens"], 1),
            probability_valid_target_rate=None,
        )
    return result


def replay_metrics(record, student, teacher, n_micro, bos=124894, eos=124900):
    x = np.load(record / "x.npy", mmap_mode="r")
    y = np.load(record / "y.npy", mmap_mode="r")
    lens = np.load(record / "y_len.npy", mmap_mode="r")
    counts = Counter()
    for m in range(min(n_micro, x.shape[0])):
        for b in range(x.shape[1]):
            n = int(lens[m, b]); lab = np.asarray(y[m,b,:n]) != 65535
            counts["attempted_labelled_positions"] += int(lab.sum())
            if not n:
                continue
            xx = np.asarray(x[m,b,:n]); yy = np.asarray(y[m,b,:n])
            adjacent = np.ones(n,dtype=bool)
            adjacent[:-1] = (yy[:-1] == xx[1:]) | ~lab[:-1]
            try:
                _, loc = plan_window(np.concatenate([xx, yy[-1:]]), student, teacher, bos, eos)
                aligned = np.asarray(loc[:n]) >= 0
            except (ValueError, UnicodeDecodeError) as exc:
                reason = "partial_or_invalid_utf8_window" if isinstance(exc,UnicodeDecodeError) else str(exc)
                counts["dropped_"+reason] += int(lab.sum())
                continue
            counts["dropped_adjacency_mismatch"] += int((lab & ~adjacent).sum())
            counts["dropped_nonshared_boundary"] += int((lab & adjacent & ~aligned).sum())
            counts["structurally_valid_positions"] += int((lab & adjacent & aligned).sum())
    return dict(counts, structural_valid_target_rate=counts["structurally_valid_positions"]/max(counts["attempted_labelled_positions"],1),
                n_micro=min(n_micro,x.shape[0]), probability_valid_target_rate=None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roles",type=Path,required=True)
    p.add_argument("--teacher",type=Path,required=True)
    p.add_argument("--lightning",type=Path,required=True)
    p.add_argument("--record",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--train-measure-docs",type=int,default=4096)
    p.add_argument("--replay-micro",type=int,default=128)
    a = p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); start=time.monotonic()
    td=json.loads(a.teacher.read_text()); teacher=Tokenizer.from_file(str(a.teacher))
    if sha256_file(a.lightning) != "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98":
        raise ValueError("not the current matched CE tokenizer")
    reference=json.loads(a.lightning.read_text())
    # Keep student byte/special slots, use the LFM normalizer/pre-tokenizer/decoder.
    for field in ("normalizer","pre_tokenizer","post_processor","decoder"):
        reference[field]=copy.deepcopy(td.get(field))
    counts_path=a.out/'train_lfm_counts.npy'
    if counts_path.exists():
        # Resume only with the exact teacher and train receipt pins.
        pin=json.loads((a.out/'rank_receipt.json').read_text())
        if pin['teacher_sha256'] != sha256_file(a.teacher) or pin['train_receipt_sha256'] != ROLE_SHA['train'] or pin['counts_sha256'] != sha256_file(counts_path):
            raise ValueError('rank resume pin mismatch')
        counts=np.load(counts_path)
    else:
        counts=np.zeros(teacher.get_vocab_size(),dtype=np.uint64); docs=0; size=0
        for group in batches(role_items(a.roles,'train')):
            for enc,text in zip(teacher.encode_batch(group,add_special_tokens=False),group):
                counts += np.bincount(enc.ids,minlength=len(counts)).astype(np.uint64)
                size += len(text.encode()); docs+=1
            if docs%12800==0:print(f'HOST rank: {docs} train documents',flush=True)
        np.save(counts_path,counts)
        (a.out/'rank_receipt.json').write_text(json.dumps(dict(label='UNCLEAN',evidence='HOST',residuals=RESIDUALS,
            documents=docs,utf8_bytes=size,teacher_sha256=sha256_file(a.teacher),train_receipt_sha256=ROLE_SHA['train'],counts_sha256=sha256_file(counts_path)),indent=2)+'\n')
    vocab=td['model']['vocab']; added=teacher.get_added_tokens_decoder()
    candidates=select_candidates(reference,td,vocab,set(bytes_to_unicode().values()),counts,
        set(added),{v.content for v in added.values()})
    students={'lightning_globalmass16k':Tokenizer.from_file(str(a.lightning))}
    paths={'lightning_globalmass16k':a.lightning}
    for name,(_,data) in candidates.items():
        path=a.out/f'lfm_{name}16k.tokenizer.json'; path.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
        students['lfm_'+name+'16k']=Tokenizer.from_file(str(path));paths['lfm_'+name+'16k']=path
    result=dict(evidence='HOST',label='UNCLEAN',residuals=RESIDUALS,
        teacher_sha256=sha256_file(a.teacher),student_pins={k:dict(path=str(v),sha256=sha256_file(v)) for k,v in paths.items()},
        construction='LFM occurrence ranking on all pinned train documents; rebuilt candidates, not claimed byte-identical to historical candidates',
        roles={},not_shown='No softmax mass, model quality, scoring throughput, GPU fit, or physical N64 evidence.')
    for role in ['train','selection','confirmation']:
        result['roles'][role]=metrics(a.roles,role,teacher,students,max_docs=a.train_measure_docs if role=='train' else 0)
        (a.out/'host_result.partial.json').write_text(json.dumps(result,indent=2)+'\n')
    result['replay_lightning16k']=replay_metrics(a.record,students['lightning_globalmass16k'],teacher,a.replay_micro)
    result['elapsed_seconds']=time.monotonic()-start
    (a.out/'host_result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
