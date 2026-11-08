"""SOL11 packer edge cases; production-sized bank is checked by the C job test."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'codesign/tools'))
import sol11_sd_bank as bank


class BankTests(unittest.TestCase):
    def test_trainer_geometry_and_packed15_preserves_scales(self):
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            d = Path(d)
            arch = d/'architecture.json'
            arch.write_text(json.dumps({'vocab_size':16384, 'd_model':512, 'n_heads':8, 'n_kv_heads':2,
                'head_dim':64, 'n_groups':5, 'n_physical_layers':2, 'loops':2, 'loops_per_group':[2]*5,
                'kv_share_loops':True, 'use_moe':True, 'num_experts':10, 'top_k':1,
                'shared_ffn_hidden':704, 'expert_ffn_hidden':640, 'head_rank':128,
                'head_tied_input':False, 'moe_route_source':'prev_token_early', 'engram_after_step':0,
                'moe_top1_raw_gate':True, 'moe_top1_st_gate':False, 'rms_norm_eps':1e-6,
                'max_seq_len':512, 'engram_v2': {'orders':[2,3], 'heads':4, 'd_head':64,
                                                 'table_bits':4, 'seed':0, 'rows':[16,20]}}))
            geometry = bank.architecture_geometry(arch)
            self.assertEqual(geometry['rows'], [17]*4 + [23]*4)
            self.assertEqual(geometry['architecture_sha256'], hashlib.sha256(arch.read_bytes()).hexdigest())
            checkpoint = d/'model'; checkpoint.write_bytes(b'synthetic binding')
            tables = []
            for j, n in enumerate(geometry['rows']):
                p=d/f'new{j}'
                p.write_bytes(b''.join(bytes([j, i])*16 + bytes([0, i]) for i in range(n)))
                tables.append(p)
            out=d/'packed15'; meta=bank.build(checkpoint, tables, out, synthetic=False, geometry=geometry)
            data=out.read_bytes()
            self.assertEqual(meta['runtime_compatibility'], 'unverified')
            self.assertEqual(len(data), 16*512)
            self.assertEqual(meta['rows_per_sector'], 15)
            for j,n in enumerate(geometry['rows']):
                start=(meta['tables'][j]['start_lba']-bank.BASE_LBA)*512
                raw=tables[j].read_bytes()
                for i in range(n):
                    offset=start+(i//15)*512+(i%15)*34
                    self.assertEqual(data[offset:offset+34], raw[i*34:(i+1)*34])
                self.assertEqual(data[start+510:start+512], b'\0\0')
            # Frozen G3 counts are per head, not divided over four heads.
            a=json.loads(arch.read_text()); a['engram_v2']['rows']=[1179648,1966080]
            arch.write_text(json.dumps(a))
            g=bank.architecture_geometry(arch)
            self.assertEqual(g['rows'], [1179649]*4+[1966123]*4)
            self.assertEqual(sum((n+14)//15 for n in g['rows'])*512, 429504512)
            a['shared_ffn_hidden']=448; a['expert_ffn_hidden']=384; arch.write_text(json.dumps(a))
            g=bank.architecture_geometry(arch)
            self.assertEqual((g['shared_ffn_hidden'],g['expert_ffn_hidden']),(448,384))
            a['expert_ffn_hidden']=512; arch.write_text(json.dumps(a))
            with self.assertRaises(ValueError): bank.architecture_geometry(arch)
            a['expert_ffn_hidden']=384
            a['moe_top1_raw_gate']=False; arch.write_text(json.dumps(a))
            with self.assertRaises(ValueError): bank.architecture_geometry(arch)
            a['moe_top1_raw_gate']=True
            a['engram_v2']['seed']=1; arch.write_text(json.dumps(a))
            with self.assertRaises(ValueError): bank.architecture_geometry(arch)

    def test_full_index_padding_and_rejection(self):
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            d = Path(d)
            model = d / 'model'; model.write_bytes(b'model proof only')
            original = bank.ROWS
            bank.ROWS = (5,) * 4 + (7,) * 4
            try:
                tables = []
                for j, n in enumerate(bank.ROWS):
                    p = d / f't{j}'
                    p.write_bytes(b''.join(bytes([j, i]) * 16 + b'\x30\x00' for i in range(n)))
                    tables.append(p)
                out = d / 'out.bin'
                meta = bank.build(model, tables, out, synthetic=False)
                data = out.read_bytes()
                self.assertEqual(meta['checkpoint_sha256'], hashlib.sha256(model.read_bytes()).hexdigest())
                self.assertEqual(meta['sha256'], hashlib.sha256(data).hexdigest())
                self.assertEqual(len(data), 8 * 2 * 512)
                self.assertEqual(meta['tables'][7]['start_lba'], bank.BASE_LBA + 14)
                self.assertEqual(data[4*128:4*128+34], tables[0].read_bytes()[4*34:5*34])
                self.assertEqual(data[5*128:8*128], bytes(3*128))
                with self.assertRaises(FileExistsError): bank.build(model, tables, out, synthetic=False)
                with self.assertRaises(ValueError): bank.build(model, tables[:-1], d/'short', synthetic=False)
                tables[0].write_bytes(bytes(34))
                with self.assertRaises(ValueError): bank.build(model, tables, d/'partial', synthetic=False)
                # Reject a full-sized table whose scales would be altered by the guest.
                tables[0].write_bytes(bytes(5*34))
                with self.assertRaises(ValueError): bank.build(model, tables, d/'badscale', synthetic=False)
                self.assertFalse((d/'badscale.json').exists())
            finally:
                bank.ROWS = original

if __name__ == '__main__': unittest.main()
