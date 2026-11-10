#!/usr/bin/env python3
"""Exercise the trained export to oracle adapter without production weights."""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiments.t64_quality.e2e_decoder_v1.blobfmt import pack_tiles
from scripts import build_g3_champ16k_runtime_v1 as g3
from scripts import build_heldout_x5_pingpong_v3 as base
from scripts import x5v6_moe as moe
from scripts.g3_trained_assets import oracle_inputs, unpack_rows
from scripts.g3_trained_manifest import section_table


class TrainedAssetsTest(unittest.TestCase):
    def test_row_roundtrip_and_bad_scales(self):
        rng = np.random.default_rng(4)
        codes = rng.integers(-8,8,size=(16384,512),dtype=np.int8)
        scales = rng.integers(1,32768,size=(2048,8),dtype=np.int32)
        c,s = pack_tiles(codes,scales)
        rows = g3.packed_rows(c,s)
        self.assertEqual(unpack_rows(rows),(c,s))
        damaged = bytearray(rows); damaged[272+256] ^= 1
        with self.assertRaisesRegex(ValueError,'scales disagree'): unpack_rows(damaged)

    def test_missing_export_fails_before_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); (p/'manifest.json').write_text(json.dumps({'context':256, 'files':{}}))
            builder=Path(__file__).resolve().parents[3]/'scripts/build_g3_stream_decoder_v1.py'
            run=subprocess.run([sys.executable,str(builder),'--trained-export',str(p),
                '--trained-checkpoint',str(p/'missing.pt'),'--g3-architecture',str(p/'missing.json'),
                '--ctx','256','--g3-sustained-host','--output-root',str(p/'out')],capture_output=True,text=True)
            self.assertNotEqual(run.returncode,0)
            self.assertIn('trained export missing sections: g3_rows.bin',run.stderr)
            self.assertFalse((p/'out').exists())

    def test_expert_and_shared_adapter(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); width=64
            (p/'g3_rows.bin').write_bytes((b'\x88'*256+b'\0\1'*8)*16384)
            resident=bytearray(64); resident[:8]=b'T64X5R01'; struct.pack_into('>I',resident,8,5)
            for i,part in enumerate((b'',b'',b'F'*2048,b'C'*16384,b'S'*16384)):
                resident.extend(b'\0'*(-len(resident)%64)); struct.pack_into('>II',resident,16+8*i,len(resident),len(part)); resident.extend(part)
            (p/'x5_resident.bin').write_bytes(resident)
            shapes=dict(base.MAT_SHAPE,wg=(64,512),wu=(64,512),wd=(512,64))
            expert={}
            for name in moe.FFN_MATS:
                r,c=(64,512) if name!='wd' else (512,64)
                expert[name+'.codes']=b'\x88'*moe.code_bytes(r,c); expert[name+'.scales']=b'\1'*moe.scale_bytes(r,c)
            for g in range(5):
                shared=bytearray(64); shared[:8]=b'T64X5G02'; struct.pack_into('>II',shared,8,2,0)
                for l in range(2):
                    rec=bytearray()
                    for r,c in shapes.values():
                        for n in (moe.code_bytes(r,c),moe.scale_bytes(r,c)):
                            rec.extend(b'\0'*(-len(rec)%64)); rec.extend(bytes([g*2+l+1])*n)
                    for j in range(4): rec.extend(b'\0'*(-len(rec)%64)); rec.extend(bytes([g*2+l+1+j])*2048)
                    rec.extend(b'\0'*(-len(rec)%64)); struct.pack_into('>II',shared,16+8*l,len(shared),len(rec)); shared.extend(rec)
                (p/f'x5v6_core_{g}.bin').write_bytes(moe.make_group(bytes(shared),[[expert]*10,[expert]*10],10,width))
            prompt=p/'prompt.json'; prompt.write_text(json.dumps({'prompts':[{'ids':[1,2]}]}))
            result=oracle_inputs(p,width,width,prompt)
            self.assertEqual(result['sections']['L9.wq.codes'][0],10)
            self.assertEqual(result['sections']['step_embed'][19*2048],13)
            self.assertEqual(result['moe_experts'][16:], b''.join((p/f'x5v6_core_{g}.bin').read_bytes()[r['expert_off']:r['expert_off']+10*r['expert_bytes']] for g in range(5) for r in moe.validate_group((p/f'x5v6_core_{g}.bin').read_bytes(),10,width)))
            self.assertTrue(all(x['status']=='MISSING' for x in section_table({'files':{}})))

if __name__=='__main__': unittest.main()
