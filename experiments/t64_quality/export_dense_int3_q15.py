"""Checkpoint-bound export and independent C replay of D640's selected INT3 matrices.

The retained INT4 G3 export is not changed. This is the Q0.15 plane payload
for a future mixed-bank assembler; no runtime loading or whole model parity
is implied by the matrix fixtures.
"""
import argparse
import ctypes
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

from codesign.numerics_v1.cuda_qat import _div32
from experiments.t64_quality.qat_scales import hot_census_names
from experiments.t64_quality.score_int3_qat import int3_qat_linear_batched_fp64_ste

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CENSUS = ROOT/'codesign/binding_chain_750/ecz3_lowbit/CENSUS.json'
FORMAT = 'tensor64.dense-int3-q15-tiles.v1'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def source_tiles(weight):
    rows, cols = weight.shape
    if weight.dtype != torch.float32 or rows <= 0 or rows % 8 or cols <= 0 or cols % 64:
        raise ValueError('expected a float32 matrix with full 8x64 tiles')
    with torch.no_grad():
        tiles = weight.reshape(rows//8, 8, cols//64, 64).permute(2, 0, 1, 3)
        if not bool(torch.isfinite(tiles).all()):
            raise ValueError('nonfinite weights')
        source = _div32(tiles.abs().amax((-1, -2), keepdim=True), 3.0).clamp_min(1e-8)
        q = torch.round(_div32(tiles, source)).clamp(-4, 3).to(torch.int8).contiguous()
        s = torch.round(source.squeeze(-1).squeeze(-1) * 32768).clamp(1,32767).to(torch.int32)
    return q.numpy(), s.numpy().astype(np.uint16)


def wire(codes, scale):
    if (codes.dtype != np.int8 or codes.ndim != 4 or codes.shape[-2:] != (8,64)
            or scale.shape != codes.shape[:2] or scale.dtype != np.uint16
            or np.any(codes < -4) or np.any(codes > 3) or np.any(scale < 1) or np.any(scale > 32767)):
        raise ValueError('invalid INT3 codes or Q0.15 scales')
    ct, rt = scale.shape
    lanes = (codes+4).astype(np.uint8).reshape(ct,rt,8,8,8).transpose(0,1,3,2,4)
    bits = (lanes[:, :, :, None, :, :] >> np.arange(3,dtype=np.uint8)[None,None,None,:,None,None]) & 1
    planes = np.packbits(bits, axis=-1, bitorder='big')
    return planes.tobytes() + scale.astype('>u2').tobytes()


def c_reference(directory):
    lib = directory/'dense_int3_q15_reference.so'
    subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',
                    str(HERE/'dense_int3_q15_reference.c'),'-o',str(lib)],check=True)
    dll = ctypes.CDLL(str(lib))
    for name in ('decode', 'gemv'):
        fn = getattr(dll, 't64_i3_q15_'+name)
        fn.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint, ctypes.c_uint,
                       ctypes.c_void_p, ctypes.c_void_p]
        fn.restype = ctypes.c_int
    return dll


def replay(dll, payload, weight, codes, scales):
    rows, cols = weight.shape
    dec, qsc = np.empty_like(codes), np.empty_like(scales)
    if (not dll.t64_i3_q15_decode(payload,len(payload),rows,cols,dec.ctypes.data,qsc.ctypes.data)
            or not np.array_equal(dec,codes) or not np.array_equal(qsc,scales)):
        raise ValueError('C decoder differs from the QAT codes/scales')
    cols_idx = torch.arange(cols, dtype=torch.float32)
    x = torch.stack((torch.zeros_like(cols_idx), (cols_idx.remainder(103)-51)/32,
                     -((cols_idx*17).remainder(79)-39)/16,
                     torch.where(cols_idx.remainder(2)==0, 1.0, -1.0)))
    with torch.no_grad():
        s = _div32(x.abs().amax(-1).clamp_min(1e-8), 8191.0)
        av = torch.round(x * _div32(torch.ones_like(s),s)[:,None]).clamp(-8191,8191)
        av = av.to(torch.int16).numpy()
        expected = int3_qat_linear_batched_fp64_ste(x,weight).numpy()
    got = np.empty((len(x),rows),dtype=np.int32)
    for i, a in enumerate(av):
        if not dll.t64_i3_q15_gemv(payload,len(payload),rows,cols,a.ctypes.data,got[i].ctypes.data):
            raise ValueError('C GEMV rejected a reference activation')
    f32 = got.astype(np.float32)*(s.numpy()[:,None]/np.float32(64))
    if not np.array_equal(f32.view(np.uint32),expected.view(np.uint32)):
        raise ValueError('C GEMV differs bitwise from the heldout scorer')
    return {'bitwise_f32_outputs': int(f32.size),
            'gemv_q6_sha256': digest(got.astype('>i4').tobytes()),
            'gemv_f32_sha256': digest(f32.astype('>f4').tobytes())}


def export(checkpoint, expected, base_manifest_path, base_manifest_sha, out):
    if file_digest(checkpoint)!=expected:
        raise ValueError('checkpoint SHA-256 mismatch')
    base_raw = base_manifest_path.read_bytes()
    if digest(base_raw)!=base_manifest_sha:
        raise ValueError('INT4 reference manifest SHA-256 mismatch')
    base = json.loads(base_raw)
    if base['schema']!='t64-g3-export-v1' or base['checkpoint_sha256']!=expected:
        raise ValueError('INT4 reference is not the export of this checkpoint')
    ck = torch.load(checkpoint,map_location='cpu',weights_only=True,mmap=True)
    if (ck.get('arch')!='t64cs_hybrid' or ck.get('qat_enabled') is not True
            or ck.get('qat_scale')!='q15' or ck.get('qat_hot_int3') is not True):
        raise ValueError('checkpoint lacks expected selective QAT state')
    names = sorted(hot_census_names(CENSUS))
    if len(names)!=47 or len(set(names))!=47:
        raise ValueError('wrong hot census')
    out.mkdir()
    dll = c_reference(out)
    result = []
    for i, name in enumerate(names):
        w = ck['model_state_dict'][name]
        q,s = source_tiles(w)
        payload = wire(q,s)
        stats = replay(dll,payload,w,q,s)
        file = f'{i:02d}.bin'
        (out/file).write_bytes(payload)
        result.append(dict(name=name,file=file,shape=list(w.shape),bytes=len(payload),
                           sha256=digest(payload),codes_checked=int(q.size),
                           scales_checked=int(s.size),**stats))
    if file_digest(checkpoint)!=expected:
        raise ValueError('checkpoint mutated during replay')
    receipt = dict(schema=FORMAT, evidence_class='REAL_CHECKPOINT_MATRIX_C_PARITY_ONLY',
                   checkpoint_sha256=expected, int4_reference_export_manifest_sha256=base_manifest_sha,
                   architecture_sha256=base['architecture_sha256'], tokenizer_sha256=base['tokenizer_sha256'],
                   census_sha256=file_digest(CENSUS), torch_version=torch.__version__,
                   matrices=result)
    (out/'manifest.json').write_text(json.dumps(receipt,indent=2,sort_keys=True)+'\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=Path)
    parser.add_argument('int4_reference_manifest',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--checkpoint-sha256',required=True)
    parser.add_argument('--int4-reference-manifest-sha256',required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    export(args.checkpoint,args.checkpoint_sha256,args.int4_reference_manifest,
           args.int4_reference_manifest_sha256,args.out)


if __name__ == '__main__':
    main()
