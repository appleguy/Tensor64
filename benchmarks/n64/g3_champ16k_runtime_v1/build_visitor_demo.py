"""Derive an interactive guest from a validated physical G3 build.

Does not upload. The resulting ROM must independently pass alias/cart, memory,
SD-bank verification, and physical tests; copying assets is not a proof.
"""
import argparse, hashlib, json, os, re, shutil, struct, subprocess, sys
from pathlib import Path
from stage_visitor_guest import stage as stage_guest
from stage_visitor_shell import stage_demo
from stage_visitor_ui import stage_ui
from stage_visitor_tokenizer import stage as stage_tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from scripts import build_w7_overlap_v1 as w7, x5v6_moe as moe
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SHELL=ROOT/'benchmarks/n64/convention_demo_v1'
STRICT_RDRAM_BYTES = 7597480

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def compact_group_gap(blob, count, width, remove):
    """Remove only unused padding between the two layer pools; preserve records."""
    layers=moe.validate_group(blob,count,width)
    start=layers[0]['expert_off']+count*layers[0]['expert_bytes']
    end=layers[1]['shared_off']
    if remove < 0 or remove % 64 or remove > end-start or any(blob[start:start+remove]):
        raise ValueError('invalid or nonzero MoE gap compaction')
    out=bytearray(blob[:start]+blob[start+remove:])
    struct.pack_into('>I',out,32,layers[1]['shared_off']-remove)
    struct.pack_into('>I',out,40,layers[1]['expert_off']-remove)
    moe.validate_group(out,count,width)
    return bytes(out)

def compact_visitor_telemetry(source):
    """Bound the visitor text log; SRAM crash capsule and checkpoints stay intact."""
    changes = (
        ('#define HW_LOG_BYTES 32768u', '#define HW_LOG_BYTES 4096u'),
        ('#define HW_PAYLOAD_CAP (T64_HW_PAYLOAD_END - HW_HEADER_BYTES)',
         '#define HW_PAYLOAD_CAP (HW_LOG_BYTES - HW_HEADER_BYTES)'),
        ("""    if (hw_log_truncated || hw_log_len > HW_PAYLOAD_CAP - truncated_bytes) {
        hw_log_truncated = true;
        return;
    }""", """    if (hw_log_truncated || hw_log_len > HW_PAYLOAD_CAP - truncated_bytes) {
        /* The saved log is explicitly incomplete, but never hide a later fault. */
        char line[256];
        va_list ap;
        va_start(ap, fmt);
        int n = vsnprintf(line, sizeof(line), fmt, ap);
        va_end(ap);
        if (n >= 0 && (!strncmp(line, "ERROR,", 6) || !strncmp(line, "STATUS,", 7)))
            debugf("%s", line);
        hw_log_truncated = true;
        return;
    }"""),
    )
    for old, new in changes:
        if source.count(old) != 1:
            raise ValueError('telemetry source drift: ' + old[:64])
        source = source.replace(old, new)
    return source

def bind_trained_export(meta, manifest, tokenizer_sha):
    runtime = meta['g3_runtime']
    bound = runtime.get('trained_export')
    if (runtime.get('synthetic') is not False or not bound or
            digest(manifest) != bound['export_manifest_sha256']):
        raise ValueError('trained base/export identity mismatch')
    export = json.loads(manifest.read_text())
    if (export['tokenizer_sha256'] != tokenizer_sha or
            export['checkpoint_sha256'] != bound['checkpoint_sha256'] or
            export['architecture_sha256'] != bound['architecture_sha256']):
        raise ValueError('trained export tokenizer/checkpoint/architecture mismatch')
    if (meta['vocab_size'] != 8192 or not runtime['rows_on_sd'] or
            runtime['expert_slots'] != 2 or not runtime['runtime_guard'] or
            'X5V6_D=640' not in meta['build_command']):
        raise ValueError('unsupported trained visitor geometry')
    return bound


def staged_source_sha(source):
    rows = [(p.relative_to(source).as_posix(), digest(p))
            for p in sorted(source.rglob('*')) if p.is_file()]
    return hashlib.sha256(json.dumps(rows, separators=(',', ':')).encode()).hexdigest()


def trained_link_rdram(elf, nm):
    """Static partition only: no live heap peak or stack usage is inferred."""
    symbols = subprocess.check_output([str(nm), str(elf)], text=True)
    bss_end, = re.findall(r'^([0-9a-fA-F]+) \w __bss_end$', symbols, re.M)
    end = int(bss_end, 16)
    if not re.search(rf'^\s*0x0*{end:x}\s+__bss_end\s*=', elf.with_suffix('.map').read_text(), re.M):
        raise ValueError('visitor link map and ELF disagree')
    prefix, stack_reserve, guard = end - 0x80000000, 65536, 64
    fixed = prefix + stack_reserve + guard
    if not 0 < prefix < fixed < STRICT_RDRAM_BYTES:
        raise ValueError('invalid visitor link footprint')
    return dict(elf_bss_end=f'0x{end:08x}', link_prefix_bytes=prefix,
                stack_reserve_bytes=stack_reserve, heap_guard_bytes=guard,
                link_derived_heap_arena_bytes=8388608-fixed,
                maximum_heap_used_at_strict_limit_bytes=STRICT_RDRAM_BYTES-fixed,
                measured_rdram_highwater_bytes=None, measured_stack_paint_bytes=None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('base',type=Path); p.add_argument('out',type=Path); p.add_argument('--text-pad',type=int,default=8192)
    p.add_argument('--tokenizer',type=Path,required=True); p.add_argument('--tokenizer-sha256',required=True)
    p.add_argument('--trained-export-manifest',type=Path,help='opt in to a manifest-bound trained D640 8K host build')
    p.add_argument('--id-map',type=Path,required=True); p.add_argument('--id-map-sha256',required=True)
    p.add_argument('--trace-parity', action='store_true',help='capture per-step IDs, CRCs and guard accounting at the standard 64-output cap')
    p.add_argument('--validate-128',action='store_true',help='diagnostic 128 outputs with logits CRC')
    token_mode=p.add_mutually_exclusive_group()
    token_mode.add_argument('--cart-tokenizer',dest='cart_tokenizer',action='store_true',help='use cart-resident tokenizer (default)')
    token_mode.add_argument('--rdram-tokenizer',dest='cart_tokenizer',action='store_false',help='legacy RDRAM tokenizer for comparisons')
    p.set_defaults(cart_tokenizer=True)
    p.add_argument('--cart-tokenizer-trace',action='store_true',help='log raw pieces, token IDs and PI timings')
    p.add_argument('--diagnostic-telemetry',action='store_true',help='retain full benchmark text log')
    p.add_argument('--compact-group4-gap',type=int,default=0,metavar='BYTES')
    p.add_argument('--superbpe-heap', action='store_true', help='experimental indexed SuperBPE merge heap')
    p.add_argument('--stack-paint',action='store_true',help='instrument the visitor stack write watermark')
    a=p.parse_args(); base=a.base.resolve(); out=a.out.resolve()
    if a.trace_parity and (not a.trained_export_manifest or a.validate_128):
        raise ValueError('parity trace requires a trained export and the standard output cap')
    if a.cart_tokenizer_trace and not a.cart_tokenizer: raise ValueError('cart trace requires --cart-tokenizer')
    if out.exists(): raise ValueError('output must not already exist')
    meta=json.loads((base/'manifest.json').read_text())
    trained = None
    if a.trained_export_manifest:
        if a.compact_group4_gap:
            raise ValueError('trained visitor preserves the validated MoE gaps')
        if not a.cart_tokenizer or not a.stack_paint:
            raise ValueError('trained visitor requires cart tokenizer and stack paint')
        trained = bind_trained_export(meta, a.trained_export_manifest, a.tokenizer_sha256)
    elif meta['vocab_size'] != 16384 or meta['g3_runtime'].get('synthetic') is False:
        raise ValueError('trained visitor requires its export manifest')
    if (meta['context_tokens']!=256 or
        meta['g3_runtime']['sampler']!='t75-q6-rep13-full-history-v1' or
        not meta['g3_runtime']['trained_format_router'] or not meta['pi_fast']):
        raise ValueError('base is not the validated ctx256 T75 trained-format path')
    if digest(base/meta['rom_file'])!=meta['rom_sha256'] or digest(base/meta['elf_file'])!=meta['elf_sha256']:
        raise ValueError('base build identity mismatch')
    source_fs=base/'build/obj/fsroot'
    for name in meta['asset_layout']:
        expected=meta['source_hashes'].get('g3_asset:'+name,meta['source_hashes'].get('asset:'+name))
        if not expected or digest(source_fs/name)!=expected:
            raise ValueError('base asset SHA mismatch: '+name)
    out.mkdir(parents=True); shutil.copytree(base/'source',out/'source')
    fs=out/'build/obj/fsroot'; fs.parent.mkdir(parents=True); shutil.copytree(source_fs,fs)
    if a.compact_group4_gap:
        path=fs/'x5v6_core_4.bin'
        path.write_bytes(compact_group_gap(path.read_bytes(),meta['moe_e'],meta['moe_expert'],a.compact_group4_gap))
    telemetry=out/'source/benchmarks/n64/hardware_telemetry.c'
    if not a.diagnostic_telemetry and not trained:
        telemetry.write_text(compact_visitor_telemetry(telemetry.read_text()))
    telemetry_bytes = 31744 if trained else 32768 if a.diagnostic_telemetry else 4096
    c=out/'source/benchmarks/n64/e2e_decoder_v1'
    (c/'main.c').write_text(stage_guest((c/'main.c').read_text(),(HERE/'visitor_guest_driver.inc').read_text()))
    for name in ('visitor_backend.c','visitor_backend.h','visitor_template.c','visitor_template.h',
                 'visitor_demo_bridge.c','visitor_demo_bridge.h','visitor_keyboard.c','visitor_keyboard.h','visitor_tokenizer.h'):
        shutil.copyfile(HERE/name,c/name)
    for name in ('demo.h','tokenizer.h'): shutil.copyfile(SHELL/name,c/name)
    shutil.copyfile(HERE/'visitor_assets.h',c/'assets.h')
    ui = stage_ui((SHELL/'main.c').read_text())
    if a.stack_paint:
        shutil.copyfile(HERE/'visitor_stack_paint.h',c/'visitor_stack_paint.h')
        anchor='    debugf("VISITOR,READY,synthetic=1\\n");\n    for(;;) {'
        if ui.count(anchor)!=1: raise ValueError('visitor stack paint start drift')
        ui=ui.replace(anchor,'    if (!visitor_stack_paint()) { debugf("VISITOR,STACK_ERROR\\n"); return; }\n'+anchor,1)
        anchor='            debugf("VISITOR,DONE,reason=%s,tokens=%u,wall_ticks=%llu,ticks_per_sec=%u,rdram_highwater=%u\\n",'
        if ui.count(anchor)!=1: raise ValueError('visitor stack paint dump drift')
        ui=ui.replace(anchor,'            visitor_stack_paint_dump();\n'+anchor,1)
        ui=ui.replace('void visitor_ui_run(void) {','#include "visitor_stack_paint.h"\nvoid visitor_ui_run(void) {',1)
    if trained:
        ui = ui.replace('VISITOR,READY,synthetic=1', 'VISITOR,READY,synthetic=0')
    (c/'visitor_ui.c').write_text(ui)
    (c/'demo.c').write_text(stage_demo((SHELL/'demo.c').read_text()))
    superbpe = stage_tokenizer(a.tokenizer,a.tokenizer_sha256,c,a.id_map,a.id_map_sha256,
                    fs/'visitor_tok.bin' if a.cart_tokenizer else None)
    if trained:
        asset = (fs/'visitor_tok.bin').read_bytes()
        if asset[:8] != b'T64TOKC1' or struct.unpack_from('>I', asset, 8)[0] != meta['vocab_size']:
            raise ValueError('trained tokenizer cart/model vocabulary mismatch')
    if a.cart_tokenizer:
        for name in ('visitor_cart_pi.c','visitor_cart_encode.c','visitor_cart_encode.h',
                     'visitor_cart_reader.c','visitor_cart_reader.h'):
            shutil.copyfile(HERE/name,c/name)
    mk=c/'Makefile'; s=mk.read_text(); marker='$(BUILD_DIR)/e2e_decoder_v1.elf: $(OBJS)'
    names='visitor_ui demo visitor_backend visitor_template visitor_demo_bridge visitor_keyboard'.split()
    names += ['visitor_cart_pi','visitor_cart_encode','visitor_cart_reader'] if a.cart_tokenizer else ['visitor_tokenizer']
    extra=('CFLAGS += -DVISITOR_CART_TOKENIZER=1\nDFS_FILES += visitor_tok.bin\n' if a.cart_tokenizer else '')
    if a.superbpe_heap and not superbpe: raise ValueError('heap requires SuperBPE')
    extra+=f"CFLAGS += -DVISITOR_VOCAB_CFG={meta['vocab_size']}\n"
    if superbpe: extra+='CFLAGS += -DVISITOR_SUPERBPE=1\n'
    if a.superbpe_heap: extra+='CFLAGS += -DVISITOR_SUPERBPE_HEAP=1\n'
    if trained: extra+='CFLAGS += -DVISITOR_TRAINED_GUARDS=1\n'
    if a.trace_parity: extra+='CFLAGS += -DVISITOR_TRACE_PARITY=1\n'
    if a.validate_128: extra+='CFLAGS += -DVISITOR_VALIDATE_128=1\n'
    if a.cart_tokenizer_trace: extra+='CFLAGS += -DVISITOR_CART_TRACE=1\n'
    extra+='OBJS += '+ ' '.join('$(BUILD_DIR)/'+n+'.o' for n in names)+'\n'
    for n in names:
        extra+=f'$(BUILD_DIR)/{n}.o: $(SOURCE_DIR)/{n}.c\n\t@mkdir -p $(dir $@)\n\t$(CC) $(CFLAGS) -c $< -o $@\n'
    if s.count(marker)!=1: raise ValueError('makefile drift')
    mk.write_text(s.replace(marker,extra+marker))
    cmd=list(meta['build_command']); cmd[cmd.index('-f')+1]=str(c/'Makefile')
    cmd=[('PROJECT_ROOT='+str(out/'source')) if x.startswith('PROJECT_ROOT=') else ('X5V6_TEXT_PAD='+str(a.text_pad)) if x.startswith('X5V6_TEXT_PAD=') else 'ROM_BUILD_ID=t64rom1:g3-visitor-demo-synthetic-v1' if x.startswith('ROM_BUILD_ID=') else x for x in cmd]
    if trained:
        # The pinned D640 tree already has configurable telemetry and an
        # explicit SRAM-safe 31,744-byte setting in its Makefile.
        old_log = '-DT64_HW_LOG_BYTES=31744u'
        if mk.read_text().count(old_log) != 1:
            raise ValueError('trained telemetry setting drift')
        if not a.diagnostic_telemetry:
            telemetry_bytes = 4096
            mk.write_text(mk.read_text().replace(old_log, '-DT64_HW_LOG_BYTES=4096u'))
        for key in ('ROM_BUILD_ID=', 'X5V6_RDRAM_LIMIT='):
            if sum(x.startswith(key) for x in cmd) != 1:
                raise ValueError('trained build setting drift: '+key)
        trace_suffix = '-parity64' if a.trace_parity else ''
        cmd = [f'ROM_BUILD_ID=t64rom1:g3-visitor-d640-trained8k-v2{trace_suffix}' if x.startswith('ROM_BUILD_ID=') else
               f'X5V6_RDRAM_LIMIT={STRICT_RDRAM_BYTES}' if x.startswith('X5V6_RDRAM_LIMIT=') else x for x in cmd]
    env=dict(os.environ,N64_INST=meta['toolchain']['prefix'])
    if trained:
        inst = Path(env['N64_INST'])
        for key, path in (('libdragon_archive_sha256', 'mips64-elf/lib/libdragon.a'),
                          ('mips64_elf_gcc_sha256', 'bin/mips64-elf-gcc'),
                          ('n64_mk_sha256', 'include/n64.mk'), ('n64tool_sha256', 'bin/n64tool')):
            if digest(inst/path) != meta['toolchain'][key]:
                raise ValueError('trained toolchain SHA mismatch: '+path)
    source_sha = staged_source_sha(out/'source') if trained else None
    env['PATH']=str(Path(env['N64_INST'])/'bin')+os.pathsep+env.get('PATH','')
    subprocess.run(cmd,cwd=out/'build',env=env,check=True)
    rom=out/'build/e2e_decoder_v1.z64'; elf=out/'build/obj/e2e_decoder_v1.elf'
    subprocess.run([sys.executable,str(ROOT/'benchmarks/n64/patch_telemetry_rom_header.py'),str(rom)],check=True)
    image=bytearray(rom.read_bytes()); image[:4]=bytes.fromhex('801f0705'); rom.write_bytes(image)
    if len(image)>=0x3fe0000 or image[0x3b:0x3e]!=b'NZL': raise ValueError('ROM header/size')
    pairs=['attention:lrintf','t64_quantize_act:lrintf','t64_norm_quant:lrintf','t64_kv_store:lrintf',
           'g3_trained_route.constprop.0:lrintf','g3_trained_route.constprop.0:sqrtf','e_expf:lrintf']
    alias=subprocess.run([sys.executable,str(ROOT/'scripts/check_icache_alias.py'),'--elf',str(elf),
                          '--nm',str(Path(env['N64_INST'])/'bin/mips64-elf-nm'),
                          *[arg for pair in pairs for arg in ('--pair',pair)]],capture_output=True,text=True)
    (out/'icache_alias_check.txt').write_text(alias.stdout+alias.stderr)
    if alias.returncode: raise ValueError('I-cache alias gate failed')
    files={x.name:x.read_bytes() for x in fs.iterdir() if x.is_file()}
    layout=w7.find_asset_layout(bytes(image),files)
    groups = {f'x5v6_core_{g}.bin' for g in range(meta['groups'])}
    if trained:
        # All bytes were checked against the original source hashes above;
        # moving the intact files changes only their cart base addresses.
        reads = meta['cart_windows']['read_ranges']
        if meta['cart_windows']['check'] != 'pass' or set(reads) != groups:
            raise ValueError('missing validated trained MoE ranges')
        for name, ranges in reads.items():
            blob = files[name]
            count = meta['moe_e']
            if blob[:8] != moe.MAGIC or struct.unpack_from('>II', blob, 8) != (2, count):
                raise ValueError('trained MoE header mismatch')
            actual = [[0, 64]]
            for layer in range(2):
                off, size, expert, stride = struct.unpack_from('>4I', blob, 16 + layer * 16)
                end = expert + count * stride
                if ((off | size | expert | stride) & 63 or off < actual[-1][1] or
                        not size or not stride or expert != off + size or end > len(blob)):
                    raise ValueError('trained MoE range mismatch')
                actual.append([off, end])
            if actual != ranges or actual[-1][1] != len(blob):
                raise ValueError('trained MoE ranges disagree with base receipt')
    else:
        reads = {name: moe.read_ranges(files[name],meta['moe_e'],meta['moe_expert']) for name in groups}
    bad=moe.cart_window_violations(layout,reads)
    rows_on_sd = meta['g3_runtime'].get('rows_on_sd', False)
    if rows_on_sd and 'g3_rows.bin' in layout:
        raise ValueError('SD rows unexpectedly found in cart image')
    for name in (() if rows_on_sd else ('g3_rows.bin',)) + ('z3_head.bin','g3_router.bin') + (('visitor_tok.bin',) if a.cart_tokenizer else ()):
        start=layout[name]['rom_offset']; end=start+layout[name]['bytes']
        if start<0x3900000 and end>0x3800000 or end>0x3fe0000: bad.append(name)
    if bad: raise ValueError('cart window gate failed: '+str(bad))
    (out/'build_identity.json').write_text(json.dumps({'rom_sha256':digest(rom),'elf_sha256':digest(elf),
        'base_rom_sha256':meta['rom_sha256'],'vocab_size':meta['vocab_size'],'rows_on_sd':rows_on_sd,
        'trained_export_manifest_sha256':trained['export_manifest_sha256'] if trained else None,
        'checkpoint_sha256':trained['checkpoint_sha256'] if trained else None,'tokenizer_sha256':a.tokenizer_sha256,
        'id_map_sha256':a.id_map_sha256,'text_pad':a.text_pad,'group4_gap_removed':a.compact_group4_gap,
        'cart_tokenizer':a.cart_tokenizer,'cart_tokenizer_trace':a.cart_tokenizer_trace,'validate_128':a.validate_128,
        'cart_tokenizer_sha256':digest(fs/'visitor_tok.bin') if a.cart_tokenizer else None,
        'telemetry_log_bytes':telemetry_bytes,
        'moe_shared':meta['moe_shared'],'moe_expert':meta['moe_expert'],'cart_layout':layout,
        'stack_paint':a.stack_paint, 'superbpe_heap':a.superbpe_heap,
        'host_only':bool(trained),'staged_source_sha256':source_sha,
        'trained_guards':bool(trained),'trace_parity':a.trace_parity,
        'link_rdram':trained_link_rdram(elf, Path(env['N64_INST'])/'bin/mips64-elf-nm') if trained else None,
        'label':('trained D640 8K host link; physical fit not established' if trained else
                 'synthetic untrained; physical fit not established')},indent=2)+'\n')
    print('STAGED: alias/cart passed; physical fit and live behavior not established', flush=True)
    print('ROM',rom,digest(rom),flush=True)
if __name__=='__main__': main()
