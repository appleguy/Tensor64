#!/usr/bin/env python3
"""Pinned, post-trained teacher tokenizer -> native Ultra16K audit and CPU pilot.

No weight/model load. Synthetic probability checks are NOT teacher logits or student KD.
Only source-visible contexts, no privileged source snippets or protected splits.
Output is private and create-only. Source tokenizers/templates are SHA-pinned.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path

from transformers import AutoTokenizer
from tokenizers import Tokenizer

import sco301_byte_marginal_kd_v1 as byte
import sco301_byte_prefix_bpm_v1 as bpm

PINS = {
    "nemotron-post": {
        "repo": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "rev": "a9904d24bcc1d289a1950fa9d2b978c47cf903b9",
        "sha": "623c34567aebb18582765289fbe23d901c62704d6518d71866e0e58db892b5b7",
        "template_sha": "58933db77d3099b4f78c55a38347a72e1ea05b97d6bd8f38775303dc0194e0a9",
        "output_width": 131072, "eos_id": 11, "model_eos_id": 2,
        "template_kwargs": {"enable_thinking": False},
    },
    "lfm-post": {
        "repo": "LiquidAI/LFM2.5-8B-A1B",
        "rev": "5dd22602c2e9f6a097b1de4c4efe0658b605015c",
        "sha": "695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41",
        "template_sha": "c5b67247c9f736f6c40eaa91ae1ef27dc67f5b041eedaadb97a1bea5030fb0ff",
        "output_width": 128000, "eos_id": 124900, "model_eos_id": 124900,
        "template_kwargs": {},
    },
}
STUDENT_SHA = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
STUDENT_WIDTH = 16384
SAMPLES = [
    ("What does the Nintendo 64 Expansion Pak do?", "It adds memory to the N64."),
    ("Why does the Moon seem to change shape?", "We see different amounts of its sunlit half."),
    ("Explain tides in one sentence.", "The Moon's gravity helps drive Earth's tides."),
    ("How do I say hello in Japanese?", "A common greeting is こんにちは."),
]
EXPLICIT_NON_PRODUCTION = "HOST_CPU_POST_TRAINED_TOKENIZER_ONLY_SYNTHETIC_PROBABILITIES"

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            h.update(b)
    return h.hexdigest()

def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))

def mapped_ids(source: dict, target: dict, width: int, eos: int):
    assert source["model"]["type"] == target["model"]["type"] == "BPE"
    decoder = byte.bytelevel_decoder()
    trie, n_target = bpm.make_trie(target, decoder)
    target_added = {int(x["id"]): x["content"] for x in target["added_tokens"]}
    assert target_added == {0: "<|endoftext|>", 1: "<|pad|>"}
    source_added = {int(x["id"]): x["content"] for x in source["added_tokens"]}
    assert eos in source_added and source_added[eos] == "<|im_end|>"
    prefixes = set()
    target_bytes = {}
    for piece, tid in target["model"]["vocab"].items():
        if tid in (0, 1):
            continue
        raw = bytes(decoder[c] for c in piece)
        assert raw
        target_bytes[tid] = raw
        prefixes.update(raw[:i] for i in range(1, len(raw)))
    ids = [STUDENT_WIDTH] * width
    stats = dict(exact=0, shorter_student_piece=0,
                 teacher_piece_prefix_of_longer_student=0, byte_prefix_miss=0,
                 other_native_special=0, output_holes=0, source_added=len(source_added),
                 target_trie_entries=n_target)
    seen = set()
    for piece, sid in source["model"]["vocab"].items():
        if type(sid) is not int or sid in seen or sid < 0 or sid >= width:
            raise ValueError("teacher vocab collision/out-of-range")
        seen.add(sid)
        if sid in source_added:
            continue
        raw = bytes(decoder[c] for c in piece)
        dst, n = bpm.longest_prefix(trie, raw)
        if dst is None or not n:
            stats["byte_prefix_miss"] += 1
            continue
        assert dst not in (0, 1) and target_bytes[dst] == raw[:n]
        ids[sid] = dst
        if n == len(raw):
            stats["exact"] += 1
        else:
            stats["shorter_student_piece"] += 1
        if raw in prefixes:
            stats["teacher_piece_prefix_of_longer_student"] += 1
    for sid in source_added:
        if sid < 0 or sid >= width:
            raise ValueError("native special outside output width")
        if sid == eos:
            ids[sid] = 0
        else:
            stats["other_native_special"] += 1
    stats["output_holes"] = width-len(seen | set(source_added))
    stats["explicit_residual_ids"] = ids.count(STUDENT_WIDTH)
    if stats["byte_prefix_miss"] or stats["exact"]+stats["shorter_student_piece"]+1+stats["explicit_residual_ids"] != width:
        raise AssertionError("unaccounted output ID or coverage gap")
    if ids[eos] != 0 or 1 in ids:
        raise AssertionError("EOS/PAD projection violated")
    return ids, stats

def full_softmax_projection(mapping: list[int], eos_id: int):
    """Synthetic stress: full native softmax first, group, never source top-k."""
    width = len(mapping)
    logits = [math.sin(i*0.13)*0.8 + math.cos(i*0.007)*0.23 for i in range(width)]
    logits[eos_id] = 6.0
    maximum = max(logits)
    weights = [math.exp(x-maximum) for x in logits]
    z = math.fsum(weights)
    grouped = [0.0] * (STUDENT_WIDTH+1)
    for dst, w in zip(mapping, weights):
        grouped[dst] += w/z
    full = math.fsum(grouped)
    top32 = sorted(grouped[:STUDENT_WIDTH], reverse=True)[:32]
    if abs(full-1) > 1e-9 or grouped[1] != 0.0 or grouped[0] <= 0:
        raise AssertionError("mass, PAD or EOS failed")
    return {
        "source_logits_kind": "DETERMINISTIC_SYNTHETIC_NOT_MODEL",
        "full_mass": full, "explicit_residual_mass": grouped[STUDENT_WIDTH],
        "student_eos_mass": grouped[0], "student_pad_mass": grouped[1],
        "projected_top32_mass": math.fsum(top32),
        "post_projection_tail_including_residual": 1-math.fsum(top32),
    }

def prefix_report(t, s, pin):
    """Student-visible text shared UTF-8 prefixes; not an exact student-token KL."""
    rows = []
    for prompt, answer in SAMPLES:
        txt = prompt + "\n" + answer
        teacher_ids = t.encode(txt, add_special_tokens=False)
        student_ids = s.encode(txt, add_special_tokens=False).ids
        def ends(tokenizer, ids, decode):
            out = {}
            for i in range(1, len(ids)+1):
                fragment = decode(ids[:i])
                raw = fragment.encode("utf-8", "strict")
                if txt.encode("utf-8").startswith(raw):
                    out[len(raw)] = raw
            return out
        t_end = ends(t, teacher_ids, lambda v: t.decode(v, skip_special_tokens=False,
                                                          clean_up_tokenization_spaces=False))
        s_end = ends(s, student_ids, lambda v: s.decode(v, skip_special_tokens=False))
        common = set(t_end) & set(s_end)
        if any(t_end[i] != s_end[i] for i in common):
            raise AssertionError("shared prefix bytes disagree")
        kwargs = pin["template_kwargs"]
        messages = [{"role": "user", "content": prompt}]
        prefix = t.apply_chat_template(messages, add_generation_prompt=True,
                                       tokenize=True, **kwargs)["input_ids"]
        final = t.apply_chat_template(messages+[{"role":"assistant","content":answer}],
                                      add_generation_prompt=False, tokenize=True,
                                      **kwargs)["input_ids"]
        chat_eot_at_end = bool(final and final[-1] == pin["eos_id"])
        chat_eot_before_lf = bool(len(final) >= 2 and
                                  final[-2] == pin["eos_id"] and
                                  t.decode(final[-1:], skip_special_tokens=False) == "\n")
        if not (chat_eot_at_end or chat_eot_before_lf):
            raise AssertionError("source final assistant EOT/footer unexpected")
        rows.append({
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "teacher_visible_tokens": len(teacher_ids),
            "ultra_visible_tokens": len(student_ids),
            "student_endpoints": len(s_end),
            "byte_exact_shared_endpoints": len(common),
            "native_template_prefix_tokens": len(prefix),
            "native_template_prefix_is_full_response_prefix": final[:len(prefix)] == prefix,
            "native_chat_eot_id": pin["eos_id"],
            "native_model_config_eos_id": pin["model_eos_id"],
            "native_final_trailing_token_id": final[-1],
            "native_eot_before_template_lf": chat_eot_before_lf,
            "native_chat_eot_verified": chat_eot_at_end or chat_eot_before_lf,
        })
    return rows

def run(root: Path, student_path: Path, out: Path):
    if out.exists() or out.is_symlink():
        raise FileExistsError("private output must be create-only")
    if digest(student_path) != STUDENT_SHA:
        raise ValueError("current student tokenizer SHA mismatch")
    target = load_json(student_path)
    if len(target["model"]["vocab"]) != STUDENT_WIDTH:
        raise ValueError("Ultra output vocabulary changed")
    student = Tokenizer.from_file(str(student_path))
    receipt = {
        "schema": "tensor64-instruction-posttrained-tokenizer-audit-v1",
        "evidence": EXPLICIT_NON_PRODUCTION,
        "student": {"sha256": STUDENT_SHA, "width": STUDENT_WIDTH,
                    "eos": 0, "pad": 1, "path": str(student_path)},
        "models": {}, "no_teacher_weight_load": True, "no_gpu_or_paid_use": True,
        "limitations": [
            "No post-trained teacher logits, teacher runtime, native model answer-quality comparison or student training was executed.",
            "Static first-hop maps are approximations, not categorical next-Ultra-token probabilities on ambiguous BPE paths.",
            "Only four diagnostic text examples; not accepted curriculum, not a selection set or quality/coverage estimate.",
            "Role prefix matching does not certify arbitrary dialogue, system tools or reasoning-conditioned answer loss masks.",
        ]
    }
    out.mkdir(parents=True, exist_ok=False)
    for slug, pin in PINS.items():
        directory = root/slug
        tok_path = directory/"tokenizer.json"
        if digest(tok_path) != pin["sha"] or digest(directory/"chat_template.jinja") != pin["template_sha"]:
            raise ValueError(slug+" official tokenizer/template SHA mismatch")
        source = load_json(tok_path)
        config = load_json(directory/"config.json")
        if config["vocab_size"] != pin["output_width"] or config["eos_token_id"] != pin["model_eos_id"]:
            raise ValueError(slug+" model-config native EOS/output changed")
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        if tokenizer.eos_token_id != pin["eos_id"]:
            raise ValueError(slug+" official chat EOT differs from pinned tokenizer ID")
        projection, stats = mapped_ids(source, target, pin["output_width"], pin["eos_id"])
        map_out = out/(slug+"-to-ultra16k-firsthop.json")
        map_out.write_text(json.dumps({"schema":"posttrained-native-firsthop-v1",
                "source_sha256":pin["sha"], "student_sha256":STUDENT_SHA,
                "model_repository":pin["repo"], "commit":pin["rev"],
                "source_chat_eot":pin["eos_id"],"source_config_eos":pin["model_eos_id"],"student_eos":0,"student_pad":1,
                "residual_class":STUDENT_WIDTH,
                "source_to_student_or_residual":projection},separators=(",",":")))
        receipt["models"][slug] = {
            "repository": pin["repo"], "revision": pin["rev"],
            "tokenizer_sha256": pin["sha"],
            "chat_template_sha256": pin["template_sha"],
            "map_sha256": digest(map_out), "map_path": str(map_out),
            "map_stats": stats,
            "chat_template_kwargs": pin["template_kwargs"],
            "synthetic_full_logit_test": full_softmax_projection(projection,pin["eos_id"]),
            "prefix_and_eos_diagnostics": prefix_report(tokenizer,student,pin),
        }
    path = out/"AUDIT.json"
    path.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({"audit_path":str(path),"audit_sha256":digest(path),
       "models":{k:{"map_sha256":v["map_sha256"],"stats":v["map_stats"],
                       "prefix_matches":sum(r["native_template_prefix_is_full_response_prefix"]
                                            for r in v["prefix_and_eos_diagnostics"]),
                       "native_eos_matches":sum(r["native_chat_eot_verified"]
                                            for r in v["prefix_and_eos_diagnostics"]),
                       "synthetic_mass":v["synthetic_full_logit_test"]["full_mass"]}
                 for k,v in receipt["models"].items()}},indent=2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--student",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    run(a.root,a.student,a.out)

if __name__ == "__main__":
    main()
