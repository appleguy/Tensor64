"""Convert verified G3 export groups into the legacy CPU-oracle asset layout.

No model tensors are generated here. The tiled embedding exists solely for the
legacy loader; the G3 input callback reads the separately exported row asset.
"""
import struct
import numpy as np
from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles
from scripts import build_heldout_x5_pingpong_v3 as base
from scripts import x5v6_moe as moe


def unpack_rows(blob, vocab=16384):
    d = base.D_MODEL; rb = d // 2 + d // 64 * 2   # D512: 272 B/row
    if len(blob) != vocab * rb:
        raise ValueError('g3_rows.bin: invalid size')
    rows = np.frombuffer(blob, dtype=np.uint8).reshape(vocab, rb)
    codes = np.empty((vocab, d), dtype=np.int8)
    codes[:, 0::2] = (rows[:, :d // 2] & 15).astype(np.int8) - 8
    codes[:, 1::2] = (rows[:, :d // 2] >> 4).astype(np.int8) - 8
    scales = rows[:, d // 2:].copy().view('>u2').reshape(vocab, d // 64)
    grouped = scales.reshape(vocab // 8, 8, d // 64)
    if not np.all(grouped == grouped[:, :1, :]):
        raise ValueError('g3_rows.bin: eight-row tile scales disagree')
    return pack_tiles(codes, grouped[:, 0, :])


def oracle_inputs(export, width, expert_width, prompt_path, E=10):
    """Recover exactly the exported shared records and expert records."""
    resident = (export / 'x5_resident.bin').read_bytes()
    if resident[:8] != b'T64X5R01': raise ValueError('x5_resident.bin: invalid header')
    def resident_section(i):
        off, size = struct.unpack_from('>II', resident, 16 + 8*i)
        if off + size > len(resident): raise ValueError('x5_resident.bin: invalid section')
        return resident[off:off+size]
    rows_blob = (export / 'g3_rows.bin').read_bytes()
    vocab = len(rows_blob) // (base.D_MODEL // 2 + base.D_MODEL // 64 * 2)
    emb_c, emb_s = unpack_rows(rows_blob, vocab)
    sections = dict(zip(('emb.codes', 'emb.scales', 'final_norm', 'rope_cos', 'rope_sin'),
                        (emb_c, emb_s, resident_section(2), resident_section(3), resident_section(4))))
    shapes = dict(base.MAT_SHAPE, wg=(width,base.D_MODEL), wu=(width,base.D_MODEL), wd=(base.D_MODEL,width))
    norms = {'attn_norm': [], 'ffn_norm': []}; steps = [None]*20
    cores, banks = [], []
    for g in range(5):
        blob = (export / f'x5v6_core_{g}.bin').read_bytes(); cores.append(blob)
        records = moe.validate_group(blob, E, expert_width)
        for local, record in enumerate(records):
            layer = 2*g+local; pos = record['shared_off']; end = pos+record['shared_bytes']
            def take(n):
                nonlocal pos
                pos = base.align(pos)
                if pos+n > end: raise ValueError(f'x5v6_core_{g}.bin: shared record truncated')
                out = blob[pos:pos+n]; pos += n
                return out
            for name,(r,c) in shapes.items():
                sections[f'L{layer}.{name}.codes'] = take(moe.code_bytes(r,c))
                sections[f'L{layer}.{name}.scales'] = take(moe.scale_bytes(r,c))
            for name in norms: norms[name].append(take(4 * base.D_MODEL))
            for loop in range(2): steps[g*4+loop*2+local] = take(4 * base.D_MODEL)
            if base.align(pos) != end: raise ValueError(f'x5v6_core_{g}.bin: unexpected shared record')
            a, n = record['expert_off'], record['expert_bytes']
            banks.append(blob[a:a+E*n])
    sections.update({k:b''.join(v) for k,v in norms.items()}); sections['step_embed'] = b''.join(steps)
    prompt, ids = base.repeated_prompt(prompt_path, vocab=vocab)
    return {'x5_full': base.make_t64_blob(sections,10), 'x5_full_control': None,
            'x5_resident': resident, 'x5_cores': cores,
            'moe_experts': moe.ORACLE_MAGIC + struct.pack('>II',10,E) + b''.join(banks),
            'prompts': prompt, 'prompt_ids': ids, 'sections': sections}
