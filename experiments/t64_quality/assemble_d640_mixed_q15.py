"""Build a self-contained D640 G5L2 mixed INT3/INT4 bank; offline only.

Group header: T64MOE31, big-endian 2 and 10, two existing four-word
records (shared offset/length, expert offset/record length), two seven-bit
masks and 8 zero bytes. In each mask bit i selects dense INT3 for matrix i.
All offsets are group-relative, 64-aligned. INT3/INT4 each put codes before
BE Q0.15 scales, aligning both sections to 64. The four D640 float vectors
and each expert pool follow the matrices unchanged. No deployed guest
recognizes this magic yet.
"""
import argparse
import ctypes as c
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
T3 = 'tensor64.dense-int3-q15-tiles.v1'
FILES = ('g3_rows.bin', 'z3_head.bin', 'engram_kv_fused.bin', 'engram_norms.bin',
         'g3_router.bin', 'x5_resident.bin', 'sol11_bank.bin', 'sol11_bank.bin.json')
SHAPES = (('attn.q_proj',512,640), ('attn.k_proj',128,640), ('attn.v_proj',128,640),
          ('attn.o_proj',640,512), ('shared_ffn.gate_proj',576,640),
          ('shared_ffn.up_proj',576,640), ('shared_ffn.down_proj',640,576))
EXPERT_BYTES = 495360
EXPERTS = 10
TAIL = 4*640*4
HDR = struct.Struct('>8s14I')
LEGACY = b'T64MOE01'
MIXED = b'T64MOE31'


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def file_sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identity(path, size, expected):
    if not path.is_file() or path.is_symlink() or path.stat().st_size!=size or file_sha(path)!=expected:
        raise ValueError(f'asset identity mismatch: {path.name}')


def pinned_json(path, expected):
    raw = path.read_bytes()
    if sha(raw)!=expected:
        raise ValueError(f'JSON identity mismatch: {path.name}')
    return json.loads(raw)


def align(n):
    return (n+63)&~63


@dataclass(frozen=True)
class Matrix:
    bits: int
    rows: int
    cols: int
    code_off: int
    code_bytes: int
    scale_off: int
    scale_bytes: int

    @property
    def end(self):
        return align(self.scale_off+self.scale_bytes)

    def payload(self, blob):
        return blob[self.code_off:self.code_off+self.code_bytes] + blob[self.scale_off:self.scale_off+self.scale_bytes]


def shape(off, bits, rows, cols):
    cells = rows*cols
    code_bytes = cells*bits//8
    return Matrix(bits,rows,cols,off,code_bytes,align(off+code_bytes),cells//512*2)


def original_group(blob):
    if len(blob)<64:
        raise ValueError('short group')
    h = HDR.unpack_from(blob)
    if h[:3]!=(LEGACY,2,EXPERTS) or any(h[11:]):
        raise ValueError('not an unpadded D640 source group')
    cursor = 64
    for l in range(2):
        shared, n, experts, rec = h[3+4*l:7+4*l]
        if shared!=cursor or experts!=shared+n or rec!=EXPERT_BYTES:
            raise ValueError('noncanonical source extent')
        mats = []
        for _, rows, cols in SHAPES:
            m = shape(cursor,4,rows,cols)
            mats.append(m)
            cursor = m.end
        if cursor+TAIL!=experts or experts+EXPERTS*rec>len(blob):
            raise ValueError('source groups do not match D640 geometry')
        yield mats, cursor, experts
        cursor = experts+EXPERTS*rec
    if cursor!=len(blob):
        raise ValueError('unexpected source padding')


def append(dst, payload):
    dst.extend(payload)
    dst.extend(bytes(-len(dst)%64))


def build_group(blob, group, replacements):
    dst = bytearray(64)
    records, masks, layouts = [], [], []
    for local, (source, tail, expert) in enumerate(original_group(blob)):
        start, mask = len(dst), 0
        matrices = []
        for i, ((label,rows,cols), old) in enumerate(zip(SHAPES,source,strict=True)):
            name = f'blocks.{group*2+local}.{label}.weight'
            bits = 3 if name in replacements else 4
            m = shape(len(dst),bits,rows,cols)
            if bits==3:
                payload = replacements[name]
                if m.scale_off!=m.code_off+m.code_bytes or len(payload)!=m.code_bytes+m.scale_bytes:
                    raise ValueError(f'bad dense matrix extent: {name}')
                mask |= 1<<i
            else:
                payload = old.payload(blob)
            append(dst,payload[:m.code_bytes])
            append(dst,payload[m.code_bytes:])
            if len(dst)!=m.end:
                raise ValueError('bad assembly cursor')
            matrices.append(m)
        tail_at = len(dst)
        dst.extend(blob[tail:expert])
        exp_at = len(dst)
        dst.extend(blob[expert:expert+EXPERTS*EXPERT_BYTES])
        records.extend((start,exp_at-start,exp_at,EXPERT_BYTES))
        masks.append(mask)
        layouts.append((matrices,tail_at,exp_at))
    HDR.pack_into(dst,0,MIXED,2,EXPERTS,*records,*masks,0,0)
    return bytes(dst), layouts, masks


class CMatrix(c.Structure):
    _fields_ = [(name,c.c_uint32) for name in Matrix.__dataclass_fields__]


class CLayer(c.Structure):
    _fields_ = [('matrix',CMatrix*7), ('tail_off',c.c_uint32), ('expert_off',c.c_uint32)]


def c_parser(out):
    lib = out/'mixed_group_reference.so'
    subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',
                    str(HERE/'d640_mixed_group_reference.c'),'-o',str(lib)],check=True)
    fn = c.CDLL(str(lib)).t64_d640_mixed_group
    fn.argtypes = [c.c_char_p,c.c_size_t,c.POINTER(CLayer)]
    fn.restype = c.c_int
    return fn


def verify_group(fn, source, mixed, group, replacements, expected_layout):
    layers = (CLayer*2)()
    if not fn(mixed,len(mixed),layers) or fn(source,len(source),layers):
        raise ValueError('C parser must accept the mixed group and reject its legacy source')
    old_layers = list(original_group(source))
    counts = {3:0, 4:0}
    for local, (layer, layout, old) in enumerate(zip(layers,expected_layout,old_layers,strict=True)):
        matrices, tail, exp = layout
        old_mats, old_tail, old_exp = old
        if (layer.tail_off,layer.expert_off)!=(tail,exp):
            raise ValueError('C tail or expert address differs')
        if mixed[tail:exp+EXPERTS*EXPERT_BYTES]!=source[old_tail:old_exp+EXPERTS*EXPERT_BYTES]:
            raise ValueError('norm/step or expert bytes changed')
        for i, (cm, expect, old_mat) in enumerate(zip(layer.matrix,matrices,old_mats,strict=True)):
            m = Matrix(*(getattr(cm,key) for key,_ in cm._fields_))
            name = f'blocks.{group*2+local}.{SHAPES[i][0]}.weight'
            if m!=expect or m.payload(mixed)!=replacements.get(name,old_mat.payload(source)):
                raise ValueError(f'C matrix binding differs: {name}')
            counts[m.bits] += 1
    return counts


def assembly(base_path, base_sha, hot_path, hot_sha, out):
    base, hot = pinned_json(base_path,base_sha), pinned_json(hot_path,hot_sha)
    if base['schema']!='t64-g3-export-v1' or hot['schema']!=T3 or base['context']!=256:
        raise ValueError('wrong source schema')
    if hot['int4_reference_export_manifest_sha256']!=base_sha:
        raise ValueError('INT3 payload was not built against this INT4 export')
    keys = ('checkpoint_sha256','architecture_sha256','tokenizer_sha256')
    if any(base[k]!=hot[k] for k in keys):
        raise ValueError('source identities differ')
    if base['architecture_sha256']!='315ec5b67d99d98d2f25f4c19b49f1ddad15d64aab5cedce488774a0ce3b20bf':
        raise ValueError('only the pinned D640 geometry is supported')
    cores = tuple(f'x5v6_core_{i}.bin' for i in range(5))
    if set(base['files'])!=set(FILES+cores):
        raise ValueError('missing or unsupported runtime assets')
    all_tensors = {f'blocks.{l}.{m}.weight': [r,cc] for l in range(10) for m,r,cc in SHAPES}
    replacements = {}
    for i, rec in enumerate(hot['matrices']):
        name = rec['name']
        if name in replacements or all_tensors.get(name)!=rec['shape'] or rec['file']!=f'{i:02d}.bin':
            raise ValueError('invalid hot-tensor inventory')
        p = hot_path.parent/rec['file']
        identity(p,rec['bytes'],rec['sha256'])
        replacements[name] = p.read_bytes()
        if sha(replacements[name])!=rec['sha256']:
            raise ValueError('hot tensor mutated during read')
    if len(replacements)!=47 or out.exists():
        raise ValueError('expected a new destination and 47 replacements')
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp)/'stage'
        stage.mkdir()
        fn = c_parser(Path(tmp))
        files, groups = {}, []
        for name in FILES+cores:
            p = base_path.parent/name
            prev = base['files'][name]
            identity(p,prev['bytes'],prev['sha256'])
            dest = stage/name
            if name in FILES:
                shutil.copyfile(p,dest)
                identity(dest,prev['bytes'],prev['sha256'])
                files[name] = dict(prev,provenance='verbatim_int4_export_asset')
                continue
            idx = cores.index(name)
            blob = p.read_bytes()
            if sha(blob)!=prev['sha256']:
                raise ValueError('base group mutated during read')
            mixed, layout, masks = build_group(blob,idx,replacements)
            counts = verify_group(fn,blob,mixed,idx,replacements,layout)
            dest.write_bytes(mixed)
            files[name] = dict(bytes=len(mixed),sha256=sha(mixed),provenance='mixed_group')
            groups.append(dict(file=name,mask=masks,int3_matrices=counts[3],int4_matrices=counts[4],
                               source_bytes=len(blob),source_sha256=prev['sha256'],
                               saved_bytes=len(blob)-len(mixed)))
        if sum(x['int3_matrices'] for x in groups)!=47 or sum(x['int4_matrices'] for x in groups)!=23:
            raise ValueError('incomplete mixed matrix verification')
        manifest = dict(schema='tensor64.d640-mixed-q15-export.v1',context=256,files=files,
                        source_int4_manifest_sha256=base_sha,source_int3_manifest_sha256=hot_sha,
                        groups=groups, evidence_class='MIXED_BANK_C_LAYOUT_PARITY_ONLY',
                        numerical_equivalence='Whole sampler not evaluated',
                        **{k:base[k] for k in keys})
        (stage/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
        if out.exists():
            raise ValueError('output appeared during assembly')
        stage.rename(out)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('int4_manifest',type=Path)
    p.add_argument('int3_manifest',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--int4-sha256',required=True)
    p.add_argument('--int3-sha256',required=True)
    a = p.parse_args()
    assembly(a.int4_manifest,a.int4_sha256,a.int3_manifest,a.int3_sha256,a.out)


if __name__=='__main__':
    main()
