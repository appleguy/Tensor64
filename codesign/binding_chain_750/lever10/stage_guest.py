#!/usr/bin/env python3
"""Apply the opt-in shadow probe to a disposable, fully staged G3 source tree.

This is intentionally not wired into the G3 builder: call it before make on a
private staged copy. It fails closed on source drift or a repeated application.
"""
from pathlib import Path
import argparse

HERE = Path(__file__).resolve().parent

def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f'expected one anchor, got {text.count(old)}: {old[:90]!r}')
    return text.replace(old, new, 1)

def stage(cdir):
    cdir = Path(cdir).resolve()
    if not cdir.is_relative_to(HERE) or cdir == HERE:
        raise ValueError('staged decoder must be inside lever10/')
    names = ('main.c', 'e2e_core.c', 'Makefile')
    outputs = ('rsp_l10_guest.S', 'guest_probe.c', 'guest_probe.h')
    if any((cdir / n).is_symlink() for n in names + outputs):
        raise ValueError('staged files must not be symlinks')
    if any((cdir / n).exists() for n in outputs):
        raise ValueError('probe output already exists')
    main, core, make = ((cdir / n).read_text() for n in names)
    asm = (HERE / 'rsp_offloads.S').read_text()
    main = replace_once(main, 'DEFINE_RSP_UCODE(rsp_scaled_i4);',
                        '#include "guest_probe.h"\nDEFINE_RSP_UCODE(rsp_scaled_i4);')
    main = replace_once(main, 'rspq_init(); scaled_overlay = rspq_overlay_register(&rsp_scaled_i4);',
                        'rspq_init(); l10_guest_init(); scaled_overlay = rspq_overlay_register(&rsp_scaled_i4);')
    # Existing sustained output is emitted outside the measured token loop.
    main = replace_once(main, '    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,',
                        '    l10_guest_report();\n    for (unsigned j=0;j<128;j++)\n        w7_log("T64BENCH,G3_SUSTAINED_TOKEN,')
    core = '#include "guest_probe.h"\n' + core
    core = replace_once(core, '    q->scale = tq.scale;\n    return ok;',
                        '    q->scale = tq.scale;\n    if (ok && cols == 512) l10_guest_quant_shadow(q->act, q->sums);\n    return ok;')
    make = replace_once(make, '$(BUILD_DIR)/rsp_attention_kv.o',
                        '$(BUILD_DIR)/rsp_attention_kv.o $(BUILD_DIR)/rsp_l10_guest.o $(BUILD_DIR)/guest_probe.o')
    asm = replace_once(asm, ' RSPQ_DefineCommand QuantSums_Run,12',
                       ' RSPQ_DefineCommand QuantSums_Run,12\n RSPQ_DefineCommand NoDma_Run,12')
    asm += '\nNoDma_Run:\n jr ra\n nop\n'
    # Validate every anchor before changing any file.
    for name, value in zip(names, (main, core, make)):
        (cdir / name).write_text(value)
    (cdir / 'rsp_l10_guest.S').write_text(asm)
    for name in ('guest_probe.c', 'guest_probe.h'):
        (cdir / name).write_bytes((HERE / name).read_bytes())

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('staged_decoder_dir', type=Path)
    stage(p.parse_args().staged_decoder_dir)
