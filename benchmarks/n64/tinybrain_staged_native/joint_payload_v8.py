"""Lower V6 packed payload spans from the selected linked kernel ABI."""
from codesign.tick_e2e.sp_binding import legal
from linked_pages_v8 import Q4S_ARTIFACTS, dmem, images
from resident_frequency_build import edit


def geometry(binding):
    values = {}
    for page, width in (('q4', 768), ('q6', 512), ('q8', 768),
                        ('q4s', 768), ('strip', 768), ('head', 832)):
        impl = page.upper()
        values[f'{impl}_PC'] = images(binding.strip_backing, binding.q4s_backing)[page][1]
        spans = dmem(page, width)
        legal(spans)
        for name, (base, end) in spans.items():
            values[f'{impl}_{name.upper()}_ADDR'] = base
            values[f'{impl}_{name.upper()}_BYTES'] = end - base
    # Packet trailers and landing strides describe the RDRAM side of the
    # linked program. They are compiled into the autonomous strip images.
    values.update(Q4_TILE_STRIDE=1184, Q6_TILE_STRIDE=1680, Q8_TILE_STRIDE=2176,
                  STRIP_TILE_STRIDE=1680, Q4S_TILE_STRIDE=1184, STRIP_RETURN_STRIDE=96,
                  Q4S_RETURN_BYTES=64, HEAD_SCORE_BYTES=4, INPUT_VECTOR_BYTES=0x690)
    for kind, layout in (('Q4', ('ACTIVATION', 'WEIGHT', 'RAW')),
                         ('Q6', ('ACTIVATION', 'WEIGHT', 'RAW')),
                         ('Q8', ('ACTIVATION', 'WEIGHT', 'RAW')),
                         ('Q4S', ('ACTIVATION', 'WEIGHT', 'RAW')),
                         ('STRIP', ('ACTIVATION', 'WEIGHT', 'RAW', 'ALTERNATE_WEIGHT', 'ALTERNATE_RAW')),
                         ('HEAD', ('SCORES',))):
        for name in layout:
            base, count = (values[f'{kind}_{name}_{part}'] for part in ('ADDR', 'BYTES'))
            if min(base, count) < 0 or count == 0 or (base | count) & 7 or base + count > 4096:
                raise ValueError(f'{kind} {name} is not a valid single SP DMA extent')
    # The plan supplies only the existing linked V6 ABI. These constraints
    # prove that pointer advancement, metadata and both banks fit the views.
    for kind, trailer in (('Q4', 32), ('Q6', 16), ('Q8', 128), ('Q4S', 32), ('STRIP', 16)):
        if values[f'{kind}_TILE_STRIDE'] != values[f'{kind}_WEIGHT_BYTES'] + trailer:
            raise ValueError(f'{kind} tile stride does not preserve its CPU scale trailer')
    if (values['STRIP_WEIGHT_BYTES'] != values['STRIP_ALTERNATE_WEIGHT_BYTES'] or
        values['STRIP_RAW_BYTES'] != values['STRIP_ALTERNATE_RAW_BYTES'] or
        values['STRIP_RETURN_STRIDE'] < values['STRIP_RAW_BYTES'] or
        values['Q4S_RAW_BYTES'] != 3 * values['Q4S_RETURN_BYTES'] or
        values['Q4S_WEIGHT_BYTES'] != values['Q4S_ALTERNATE_WEIGHT_BYTES'] or
        len({values[f'{kind}_CONFIG_ADDR'] for kind in ('Q4', 'Q6', 'Q4S', 'STRIP', 'HEAD')}) != 1):
        raise ValueError('unsupported packed V6 launch ABI')
    return values


def c_layout(binding):
    fields = ',\n'.join(f'    JPD_{key} = {value:#x}' for key, value in geometry(binding).items())
    return '/* Linked V6 payload DMA descriptors. */\nenum {\n' + fields + '\n};\n'


def apply(unit, data, binding):
    if unit.name == 'embed.S':
        if binding.strip_backing != 'scheduled':
            data = edit(data, '.incbin TB_PK_STRIP_BIN', '.incbin "build/q6_stock_payload.bin"')
        donor = Q4S_ARTIFACTS[binding.q4s_backing][0]
        return edit(data, f'#define TB_PK_Q4S_BIN "/Volumes/NVM/T64-build/{donor}"',
                    '#define TB_PK_Q4S_BIN "build/q4s_payload.bin"')
    if unit.name != 'packed_kernels.c':
        return data
    edits = (
        ('CONFIG = 0xfc0, DMA_MASK', 'CONFIG = JPD_Q4_CONFIG_ADDR, DMA_MASK'),
        ('unsigned weight = q4 ? 0x640 : 0x240;',
         'unsigned weight = q4 ? JPD_Q4_WEIGHT_ADDR : JPD_Q6_WEIGHT_ADDR;'),
        ('SP_DMEM[CONFIG / 4] = 0;', 'SP_DMEM[CONFIG / 4] = q4 ? JPD_Q4_ACTIVATION_ADDR : JPD_Q6_ACTIVATION_ADDR;'),
        ('SP_DMEM[CONFIG / 4 + 2] = q4 ? 0xe00 : 0xf60;',
         'SP_DMEM[CONFIG / 4 + 2] = q4 ? JPD_Q4_RAW_ADDR : JPD_Q6_RAW_ADDR;'),
        ('start_tile(q4 ? 0 : 0x20);', 'start_tile(q4 ? JPD_Q4_PC : JPD_Q6_PC);'),
        ('V_ACT = 0x800, V_RETURN = 0xa00, V_WEIGHT_BYTES = 2048, V_RAW_BYTES = 256',
         'V_ACT = JPD_Q8_ACTIVATION_ADDR, V_RETURN = JPD_Q8_RAW_ADDR,\n'
         '       V_WEIGHT_BYTES = JPD_Q8_WEIGHT_BYTES, V_RAW_BYTES = JPD_Q8_RAW_BYTES'),
        ('packet += TB_PK_Q8_TILE', 'packet += JPD_Q8_TILE_STRIDE'),
        ('transfer(V_ACT, x, TB_PK_Q8_ACT, false)', 'transfer(V_ACT, x, JPD_Q8_ACTIVATION_BYTES, false)'),
        ('transfer(0, packet, V_WEIGHT_BYTES, false)', 'transfer(JPD_Q8_WEIGHT_ADDR, packet, V_WEIGHT_BYTES, false)'),
        ('start_tile(0);\n#endif\n        /* Only the host', 'start_tile(JPD_Q8_PC);\n#endif\n        /* Only the host'),
        ('const unsigned tile = q4 ? TB_PK_Q4_TILE : TB_PK_Q6_TILE;\n    const unsigned payload = q4 ? 1152 : 1664;',
         'const unsigned tile = q4 ? JPD_Q4_TILE_STRIDE : JPD_Q6_TILE_STRIDE;\n'
         '    const unsigned payload = q4 ? JPD_Q4_WEIGHT_BYTES : JPD_Q6_WEIGHT_BYTES;'),
        ('const unsigned length = q4 ? TB_PK_Q4_ACT : TB_PK_Q6_ACT;',
         'const unsigned length = q4 ? JPD_Q4_ACTIVATION_BYTES : JPD_Q6_ACTIVATION_BYTES;'),
        ('transfer(0, act, length, false)',
         'transfer(q4 ? JPD_Q4_ACTIVATION_ADDR : JPD_Q6_ACTIVATION_ADDR, act, length, false)'),
        ('unsigned raw_bytes = q4 ? 64 : 32;', 'unsigned raw_bytes = q4 ? JPD_Q4_RAW_BYTES : JPD_Q6_RAW_BYTES;'),
        ('transfer(q4 ? 0xe00 : 0xf60, raw, raw_bytes, true)',
         'transfer(q4 ? JPD_Q4_RAW_ADDR : JPD_Q6_RAW_ADDR, raw, raw_bytes, true)'),
        ('STRIP_RAW_BYTES = 32, STRIP_RAW_STRIDE = 96',
         'STRIP_RAW_BYTES = JPD_STRIP_RAW_BYTES, STRIP_RAW_STRIDE = JPD_STRIP_RETURN_STRIDE'),
        ('packet + index * TB_PK_Q6_TILE + 1664', 'packet + index * JPD_STRIP_TILE_STRIDE + JPD_STRIP_WEIGHT_BYTES'),
        ('        data_cache_hit_writeback(act, TB_PK_Q6_ACT);\n'
         '        if (!transfer(0, act, TB_PK_Q6_ACT, false) || !transfer(0x240, source, 1664, false))',
         '        data_cache_hit_writeback(act, JPD_STRIP_ACTIVATION_BYTES);\n'
         '        if (!transfer(JPD_STRIP_ACTIVATION_ADDR, act, JPD_STRIP_ACTIVATION_BYTES, false) ||\n'
         '            !transfer(JPD_STRIP_WEIGHT_ADDR, source, JPD_STRIP_WEIGHT_BYTES, false))'),
        ('SP_DMEM[CONFIG / 4 + 3] = 0;\n        *SP_PC = 0;',
         'SP_DMEM[CONFIG / 4 + 3] = JPD_STRIP_ACTIVATION_ADDR;\n        *SP_PC = JPD_STRIP_PC;'),
        ('source += tiles * TB_PK_Q6_TILE;', 'source += tiles * JPD_STRIP_TILE_STRIDE;'),
        ('Q4S_RAW=64, Q4S_SIGNALS=8', 'Q4S_RAW=JPD_Q4S_RETURN_BYTES, Q4S_SIGNALS=8'),
        ('source=packet+i*TB_PK_Q4_TILE;', 'source=packet+i*JPD_Q4S_TILE_STRIDE;'),
        ('reduce(input,slab,source+1152,', 'reduce(input,slab,source+JPD_Q4S_WEIGHT_BYTES,'),
        ('data_cache_hit_writeback(input->act.q4,slabs*TB_PK_Q4_ACT);',
         'data_cache_hit_writeback(input->act.q4,slabs*JPD_Q4S_ACTIVATION_BYTES);'),
        ('start_tile(0);\n#endif\n    memset(out,0', 'start_tile(JPD_Q4S_PC);\n#endif\n    memset(out,0'),
        ('const unsigned bytes = 4*(s->next-s->first);',
         'const unsigned bytes = JPD_HEAD_SCORE_BYTES*(s->next-s->first);'),
        ('transfer(0, s->scores, bytes, false)', 'transfer(JPD_HEAD_SCORES_ADDR, s->scores, bytes, false)'),
        ('start_tile(HEAD_PC);', 'start_tile(JPD_HEAD_PC);'),
    )
    for old, new in edits:
        data = edit(data, old, new)
    if binding.q4s_backing == 'qw':
        # Only the Q4S fold consumes signed words. The other pages still
        # return planes. Transform the already lowered tile and scale offsets.
        from pathlib import Path
        from runpy import run_path
        words = Path(__file__).resolve().parent.parent / 'tinybrain_packed_kernels' / 'q4_words.py'
        data = run_path(str(words))['consumer'](data)
    return (c_layout(binding) + '\n' + data +
            '\n_Static_assert(sizeof(struct tb_pk_input) == JPD_INPUT_VECTOR_BYTES, '
            '"prepared input layout differs from the planner");\n')


def strip_assembly(driver, binding):
    """Resolve the scheduled strip's DMA immediates before assembly."""
    dma = geometry(binding)
    conf = dma['STRIP_CONFIG_ADDR']
    weight = dma['STRIP_WEIGHT_ADDR']
    weight_pair = weight ^ dma['STRIP_ALTERNATE_WEIGHT_ADDR']
    raw = dma['STRIP_ALTERNATE_RAW_ADDR']
    raw_pair = raw ^ dma['STRIP_RAW_ADDR']
    stride = dma['STRIP_TILE_STRIDE']
    raw_stride = dma['STRIP_RETURN_STRIDE']
    header = f'''#define JPD_STRIP_PACKET {conf:#x}
#define JPD_STRIP_RETURN {conf+4:#x}
#define JPD_STRIP_TILES {conf+8:#x}
#define JPD_STRIP_ACT {conf+12:#x}
#define JPD_STRIP_PRIMARY_WEIGHT {weight:#x}
#define JPD_STRIP_WEIGHT_PAIR {weight_pair:#x}
#define JPD_STRIP_INITIAL_RAW {raw:#x}
#define JPD_STRIP_RAW_PAIR {raw_pair:#x}
#define JPD_STRIP_TILE_STRIDE {stride}
#define JPD_STRIP_WEIGHT_LEN {dma['STRIP_WEIGHT_BYTES']-1}
#define JPD_STRIP_RETURN_STRIDE {raw_stride}
#define JPD_STRIP_RAW_LEN {dma['STRIP_RAW_BYTES']-1}
'''
    edits = (
        ('lw s0, 0xfc0(zero)', 'lw s0, JPD_STRIP_PACKET(zero)', 1),
        ('lw s1, 0xfc4(zero)', 'lw s1, JPD_STRIP_RETURN(zero)', 1),
        ('lw s4, 0xfc8(zero)', 'lw s4, JPD_STRIP_TILES(zero)', 1),
        ('lw s6, 0xfcc(zero)', 'lw s6, JPD_STRIP_ACT(zero)', 1),
        ('addiu s2, zero, 0x240', 'addiu s2, zero, JPD_STRIP_PRIMARY_WEIGHT', 1),
        ('addiu s3, zero, 0xf40', 'addiu s3, zero, JPD_STRIP_INITIAL_RAW', 1),
        ('xori s7, s2, 0xa80', 'xori s7, s2, JPD_STRIP_WEIGHT_PAIR', 1),
        ('addiu t8, s0, 1680', 'addiu t8, s0, JPD_STRIP_TILE_STRIDE', 1),
        ('addiu s0, s0, 1680', 'addiu s0, s0, JPD_STRIP_TILE_STRIDE', 1),
        ('addiu t9, zero, 1663', 'addiu t9, zero, JPD_STRIP_WEIGHT_LEN', 1),
        ('xori t8, s3, 0x20', 'xori t8, s3, JPD_STRIP_RAW_PAIR', 1),
        ('xori s3, s3, 0x20', 'xori s3, s3, JPD_STRIP_RAW_PAIR', 1),
        ('addiu t8, s1, -96', 'addiu t8, s1, -JPD_STRIP_RETURN_STRIDE', 1),
        ('addiu s1, s1, 96', 'addiu s1, s1, JPD_STRIP_RETURN_STRIDE', 1),
        ('addiu t9, zero, 31', 'addiu t9, zero, JPD_STRIP_RAW_LEN', 2),
    )
    for old, new, count in edits:
        if driver.count(old) != count:
            raise ValueError(f'scheduled Q6 strip source differs at {old}')
        driver = driver.replace(old, new)
    return header + driver


def q4s_assembly(source, binding):
    """Resolve the Q4S drivers' common DMA ABI without touching the affine loop."""
    dma = geometry(binding)
    conf = dma['Q4S_CONFIG_ADDR']
    weight = dma['Q4S_WEIGHT_ADDR']
    other_weight = dma['Q4S_ALTERNATE_WEIGHT_ADDR']
    raw = dma['Q4S_RAW_ADDR']
    point = '.globl affine_entry'
    index = source.index(point)
    driver, body = source[:index], source[index:]
    header = f'''#define JPD_Q4S_CONFIG {conf:#x}
#define JPD_Q4S_WEIGHTS {conf+4:#x}
#define JPD_Q4S_RETURN {conf+8:#x}
#define JPD_Q4S_SLABS {conf+12:#x}
#define JPD_Q4S_RETURN_END {conf+16:#x}
#define JPD_Q4S_WEIGHT_ADDR {weight:#x}
#define JPD_Q4S_WEIGHT_PAIR {weight ^ other_weight:#x}
#define JPD_Q4S_RAW_ADDR {raw:#x}
#define JPD_Q4S_ACT_LEN {dma['Q4S_ACTIVATION_BYTES']-1}
#define JPD_Q4S_ACT_BYTES {dma['Q4S_ACTIVATION_BYTES']}
#define JPD_Q4S_WEIGHT_LEN {dma['Q4S_WEIGHT_BYTES']-1}
#define JPD_Q4S_TILE_STRIDE {dma['Q4S_TILE_STRIDE']}
#define JPD_Q4S_RETURN_BYTES {dma['Q4S_RETURN_BYTES']}
'''
    edits = (
        ('0xfc0(zero)', 'JPD_Q4S_CONFIG(zero)', 2),
        ('0xfc4(zero)', 'JPD_Q4S_WEIGHTS(zero)', 2),
        ('0xfc8(zero)', 'JPD_Q4S_RETURN(zero)', 2),
        ('0xfcc(zero)', 'JPD_Q4S_SLABS(zero)', 2),
        ('0xfd0(zero)', 'JPD_Q4S_RETURN_END(zero)', 1),
        ('ori s3, zero, 0x300', 'ori s3, zero, JPD_Q4S_WEIGHT_ADDR', 1),
        ('ori s4, zero, 0xc00', 'ori s4, zero, JPD_Q4S_RAW_ADDR', 2),
        ('ori t8, zero, 0xc00', 'ori t8, zero, JPD_Q4S_RAW_ADDR', 1),
        ('ori t9, zero, 1151', 'ori t9, zero, JPD_Q4S_WEIGHT_LEN', 2),
        ('ori t9, zero, 527', 'ori t9, zero, JPD_Q4S_ACT_LEN', 1),
        ('addiu s1, s1, 528', 'addiu s1, s1, JPD_Q4S_ACT_BYTES', 1),
        ('addiu s0, s0, 1184', 'addiu s0, s0, JPD_Q4S_TILE_STRIDE', 1),
        ('xori t8, s3, 0x480', 'xori t8, s3, JPD_Q4S_WEIGHT_PAIR', 1),
        ('xori s3, s3, 0x480', 'xori s3, s3, JPD_Q4S_WEIGHT_PAIR', 1),
        ('addiu s4, s4, 64', 'addiu s4, s4, JPD_Q4S_RETURN_BYTES', 1),
    )
    for old, new, count in edits:
        if driver.count(old) != count:
            raise ValueError(f'Q4S driver source differs at {old}')
        driver = driver.replace(old, new)
    if dma['Q4S_ACTIVATION_ADDR'] != 0:
        raise ValueError('the linked Q4S activation port uses the zero register')
    return header + driver + body


def q4s_source(folder, binding):
    """Select the same Q4S implementation as the CPU fold."""
    import subprocess
    import sys
    # The Q4 harness mutates its runner's build paths on import. Keep those
    # globals out of the guest linker, including on errors.
    driver = {"q": "run_q4_strip", "qi": "q4_issue", "qw": "q4_words"}[binding.q4s_backing]
    return subprocess.check_output(
        [sys.executable, "-B", "-c", f"from {driver} import microcode; print(microcode(), end='')"],
        cwd=folder, text=True)


def stock_strip_source(folder, binding):
    """Reuse the fixed stock tile generator and lower its autonomous driver."""
    import subprocess
    import sys
    driver = (folder / 'strip.S').read_text()
    source = subprocess.check_output([sys.executable, '-B', str(folder / 'emit.py'), 'strip'], text=True)
    return edit(source, driver, strip_assembly(driver, binding))
