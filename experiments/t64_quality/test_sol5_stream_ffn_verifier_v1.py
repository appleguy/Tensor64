"""Offline mutation checks of complete CRC-valid architecture-probe telemetry."""
import hashlib,json,struct,tempfile,unittest,zlib
from pathlib import Path
from experiments.t64_quality.verify_sol5_stream_ffn_sram_v1 import verify

def sha(b):return hashlib.sha256(b).hexdigest()
class StreamVerifier(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.expected={'cases':[{'case':c,'crc':f'{c+1:08x}'} for c in range(4)]}
        bc=[11,12,13]
        generated=('static const unsigned sol5_case_crc[4]={'+','.join('0x'+r['crc']+'u' for r in self.expected['cases'])+'};\n'+
            'static const unsigned sol5_bank_crc[3]={'+','.join(hex(v)+'u' for v in bc)+'};\n').encode()
        oracle_sha=sha(json.dumps(self.expected).encode());sources={'benchmarks/n64/e2e_decoder_v1/stream_expected.h':sha(generated),'expected.json':oracle_sha};fp=sha(json.dumps(sources,sort_keys=True).encode());bid='t64rom1:sol5kn'+fp[:20]
        rom=bytearray(4096);rom[:4]=bytes.fromhex('801f0705');rom[0x3b:0x3e]=b'NZL';rom[256:256+len(bid)]=bid.encode();elf=b'fixture'
        self.meta={'schema':'tensor64-sol5-stream-ffn-build-v1','physical_upload_performed':False,'physical_measurement_taken':False,
            'rom_sha256':sha(rom),'rom_bytes':len(rom),'elf_sha256':sha(elf),'source_sha256':sources,'source_fingerprint':fp,'rom_build_id':bid,
            'expected_sha256':oracle_sha,'assets':{'core.bin':{'bytes':3443264,'crc':'12345678'},**{f'bank{i}.bin':{'bytes':1585152 if not i else 3170304,'crc':f'{bc[i]:08x}'} for i in range(3)}}}
        (self.root/'rom').write_bytes(rom);(self.root/'elf').write_bytes(elf)
        self.rows=['META,rom_build_id='+bid,'META,schema=sol5_stream_ffn_v1','T64BENCH,START,rdram_bytes=8388608,ticks_per_sec=46875000',
            'T64BENCH,SOL5_STREAM_CONTRACT,context=128,passes=12,head=omitted,embedding_rows=8,kv=synthetic_full128,insert_passes=6_12,gamma=unit,scale_q=15,repetitions=3',
            'T64BENCH,SOL5_PI,lat=5,pwd=5,pgs=15,rls=1','T64BENCH,SOL5_CORE,bytes=3443264,crc=12345678']
        for i in range(3):self.rows.append(f'T64BENCH,SOL5_BANK,b={i},bytes={1585152 if i==0 else 3170304},crc={bc[i]:08x},expected={bc[i]:08x}')
        self.rows.append('T64BENCH,SOL5_WIDE_CANARY,bad=0,guards=1,tail_guard=1')
        for rep in range(3):
            for c in range(4):
                for mode in (['serial','overlap'] if c else ['serial']):
                    n=[0,1585152,3170304,6340608][c];total=100 if not c else 300 if mode=='serial' else 250;wait=0 if not c else 100 if mode=='serial' else 50;kn=100 if c else 0
                    self.rows.append(f'T64BENCH,SOL5_STREAM_CASE,rep={rep},case={c},mode={mode},bytes={n},crc={c+1:08x},start=100,end={100+total},total_ticks={total},wait_ticks={wait},knowledge_ticks={kn},prefetch_window_ticks=1,resident_stage_ticks=50,kn_norm_ticks=0,kn_quant_ticks={kn//5},kn_gemv_ticks={kn//5},kn_epilogue_ticks={kn//5},kn_act_ticks={kn//5}')
        for rep in range(3):
            for c in range(4):
                for mode in (['serial','overlap'] if c else ['serial']):
                    p=rep*7+(2*c-1+(mode=='overlap') if c else 0);nums={k:0 for k in 'embed norm quant gemv epilogue rope kvstore aquant akey asoft aval afin act head argmax engram'.split()}
                    nums['gemv']=50+(80 if c else 0)
                    self.rows.append(f'T64BENCH,E2E_STAGES,p={p},scope=decode,tokens=1,'+','.join(f'{k}={v}' for k,v in nums.items()))
        self.rows+=['T64BENCH,SOL5_STREAM_HEAP,rdram_accounted_highwater_bytes=7500000,heap_peak_used_bytes=7000000,heap_total_bytes=7800000','T64BENCH,SOL5_STREAM_END,guards=1,aux=1','STATUS,sol5_stream_ffn,passed']
        self.save()
    def save(self):
        body=('\n'.join(self.rows)+'\n').encode();head=b'T64HW02\x00'+struct.pack('>6I',len(body),zlib.crc32(body)&0xffffffff,0x444f4e45,1,46875000,2)
        (self.root/'sram').write_bytes((head+body).ljust(32768,b'\x00'));(self.root/'manifest').write_text(json.dumps(self.meta));(self.root/'expected').write_text(json.dumps(self.expected))
    def verify(self):return verify(*[self.root/n for n in ['sram','rom','manifest','elf','expected']])
    def change(self,old,new):self.rows=[r.replace(old,new) for r in self.rows];self.save()
    def test_accepts_and_computes_realized_overlap(self):
        r=self.verify();self.assertEqual(r['status'],'accepted_bit_exact');self.assertEqual([c['realized_overlap_percent'] for c in r['cases']],[50]*3)
    def test_rejects_output_crc(self):
        self.change('bytes=1585152,crc=00000002','bytes=1585152,crc=00000009')
        with self.assertRaises(ValueError):self.verify()
    def test_rejects_wrong_pwd(self):
        self.change('pwd=5','pwd=7')
        with self.assertRaises(ValueError):self.verify()
    def test_reports_early_guest_failure_before_missing_video(self):
        self.meta['video_heartbeat_hz']=1
        self.rows=self.rows[:7]+['STATUS,sol5_stream_ffn,failed'];self.save()
        with self.assertRaisesRegex(ValueError,'guest reported failure'):self.verify()
    def test_rejects_missing_sample(self):
        self.rows=[r for r in self.rows if not 'rep=2,case=3,mode=overlap' in r];self.save()
        with self.assertRaises(ValueError):self.verify()
    def test_rejects_overlapping_accounting(self):
        self.change('knowledge_ticks=100','knowledge_ticks=251')
        with self.assertRaises(ValueError):self.verify()
    def test_rejects_unbound_oracle(self):
        self.expected['cases'][2]['crc']='87654321';self.save()
        with self.assertRaises(ValueError):self.verify()
if __name__=='__main__':unittest.main()
