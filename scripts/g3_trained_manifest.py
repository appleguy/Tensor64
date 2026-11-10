"""Provenance inventory for the frozen G3 export format."""

def section_table(manifest):
    sources = {
        'g3_rows.bin': ['embedding.weight'],
        'z3_head.bin': ['head_a', 'head_b'],
        'engram_kv_fused.bin': ['engram.k_proj.weight', 'engram.v_proj.weight'],
        'engram_norms.bin': ['engram.h_norm.weight', 'engram.k_norm.weight'],
        'g3_router.bin': ['lookahead.default_h', 'lookahead.early_norm.weight', 'routers.*.weight'],
        'x5_resident.bin': ['final_norm.weight', 'architecture.rope_base'],
        'sol11_bank.bin': ['engram.tables.0', 'engram.tables.1', 'engram.tables.2', 'engram.tables.3',
                           'engram.tables.4', 'engram.tables.5', 'engram.tables.6', 'engram.tables.7'],
        'sol11_bank.bin.json': ['engram.tables.*', 'checkpoint', 'architecture'],
    }
    for g in range(5):
        names = []
        for i in (2*g, 2*g+1):
            names += [f'blocks.{i}.attn.*', f'blocks.{i}.shared_ffn.*',
                      f'blocks.{i}.experts.*', f'blocks.{i}.attn_norm.weight',
                      f'blocks.{i}.ffn_norm.weight']
        sources[f'x5v6_core_{g}.bin'] = names + ['step_embed.weight']
    files = manifest.get('files', {})
    return [{'section': name, 'source_tensors': tensors,
             'bytes': files.get(name, {}).get('bytes'), 'sha256': files.get(name, {}).get('sha256'),
             'status': 'trained' if name in files else 'MISSING'}
            for name, tensors in sources.items()]
