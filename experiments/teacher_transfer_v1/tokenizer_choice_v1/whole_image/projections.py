#!/usr/bin/env python3
"""Hash real diagnostic BPE tables and bind shape-only candidate bounds."""
import hashlib
import json
import sys
from pathlib import Path
from inventory import BASE, ROOT, inventory

sys.path.insert(0, str(ROOT))
from benchmarks.n64.g3_champ16k_runtime_v1.visitor_cart_layout import build, HEADER

HERE = Path(__file__).resolve().parents[1]
DIAG = Path('/Volumes/NVM/AI_Agent_Runtime/tmp/t64-tok-vocab-sweep')


def make():
    sweep = json.loads((HERE/'VOCAB_SWEEP.json').read_text())
    builddir = BASE/'build-phys/g5l2'
    baseline = inventory(builddir/'x5v6_g5l2.z64', builddir/'manifest.json')
    bounds = {x['vocab']:x for x in baseline['candidate_relaxed_lower_bounds']}
    results = []
    for row in sweep['placement']['streamed_head_layouts']:
        name, vocab = row['name'], row['vocab']
        tokenizer = DIAG/name/'tokenizer.json'
        raw = tokenizer.read_bytes()
        token_hash = hashlib.sha256(raw).hexdigest()
        recorded = next(x for x in sweep['tokenization_rows'] if x['name'] == name)
        if token_hash != recorded['tokenizer_sha256']: raise ValueError('diagnostic tokenizer hash mismatch: '+name)
        doc = json.loads(raw)
        blob = build(doc)
        magic, count, merges, slots, byte_off, idx_off, pool_off, hash_off = HEADER.unpack_from(blob)
        if count != vocab or magic != b'T64TOKC1': raise ValueError('tokenizer geometry mismatch')
        # The ABI puts nine or more special-token IDs after the merge hash.
        controls_off = hash_off + slots*16
        sections = []
        offsets = [('header',0,byte_off),('byte_ids',byte_off,idx_off),('decode_index',idx_off,pool_off),
                   ('decode_pool_and_alignment',pool_off,hash_off),('merge_hash',hash_off,controls_off),
                   ('controls',controls_off,len(blob))]
        for kind, start, end in offsets:
            sections.append(dict(id=kind, offset=start, bytes=end-start, sha256=hashlib.sha256(blob[start:end]).hexdigest()))
        minimum = bounds[vocab]['minimum_asset_bytes'] + len(blob)
        results.append(dict(name=name, vocab=vocab, tokenizer_source=str(tokenizer), tokenizer_sha256=token_hash,
            visitor_asset_sha256=hashlib.sha256(blob).hexdigest(), visitor_asset_bytes=len(blob),
            visitor_format='benchmarks/n64/g3_champ16k_runtime_v1/visitor_cart_layout.py:build',
            sections=sections, merges=merges, slots=slots, minimum_cart_bytes=minimum,
            minimum_cart_excess_bytes=minimum-baseline['limit_bytes'],
            assumption='unpadded original non-vocab tensor sizes; shape-only rows/head; tokenizer visitor ABI; no runtime/metadata/alignment',
            actual_candidate_weights='MISSING; shape-only, no trained model or executable ROM',
            sampled_rdram_scoped_estimate_bytes=row['rdram_bytes'],
            rdram_caveat='prior estimate includes opaque measured-baseline residual, not lifetime/stack proof',
            latency=dict(reviewed_tokens_per_character=row['reviewed_tok_per_char'], baseline_ms_per_token=783.774520,
                incremental_pi_ms_per_token=row['incremental_pi_ms'], tick_compute_delta_ms_per_token=row['tick_head_delta_ms'],
                incremental_pi_ms_per_character=row['reviewed_tok_per_char']*row['incremental_pi_ms'],
                tick_compute_delta_ms_per_character=row['reviewed_tok_per_char']*row['tick_head_delta_ms'],
                net_saved_ms_per_character=row['net_ms_saved_per_char'],
                caveat='analytical serialized PI and Tick compute delta; no streamed-head measurement; baseline SD already included')))
    return dict(schema='t64-g3-projection-v1', variants=results,
                omitted=['candidate trained weights and export','streaming head runtime/kernel',
                         'candidate compiled runtime/code and filesystem metadata',
                         'full RDRAM lifetimes, allocator and stack maxima','quality and hardware results'])

if __name__ == '__main__': print(json.dumps(make(), indent=2))
