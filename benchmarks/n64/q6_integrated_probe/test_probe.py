"""HOST adversarial capture tests and an independent Python numeric oracle."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import verify_capture as v

HERE=Path(__file__).resolve().parent

def fixture():
    """Synthetic counters and state: deliberately not a hardware capture."""
    raw=bytearray(v.CAPTURE_BYTES);header=[0]*130
    header[:16]=[v.MAGIC,1,v.CAPTURE_BYTES,672,1,0,7,0,0x51683219,8,864,45,100,999,0,0]
    state=[0]*45;state[35:39]=[64,18,7,3]
    header[16:61]=state;header[61:106]=state
    header[106:114]=[0x10000,0x13000,0x20000,0x40000,0x50000,0x60000,0x70000,0x180000]
    struct.pack_into('>130I',raw,0,*header);raw[456:520]=b'a'*64
    golden=json.loads((HERE/'oracle.json').read_text())
    banks={(x['fixture'],x['bank']):x for x in golden['banks']}
    for i,key in enumerate(v.expected_cases()):
        phase,rep,f,m,q,cmd,cond=key
        row=[0]*216;row[:10]=[i,*key,(rep>>1)&1,rep&1]
        start=1000+i*100000
        total=q*(3000 if cond==0 else 20000 if cond==1 else 10000 if cond in (2,3) else 16000)+100
        row[10:16]=[start,start+total,start-200,start-100,start+total+10,start+total+100]
        pi=q if cond in (1,2,4) else 0;compute=cond in (1,3,4)
        row[16:22]=[pi,pi*8192,q*(16*m+1 if cmd else 17) if compute else 0,
                    q*2 if compute else 0,q*(64+9376*m if cmd else 8256+1184*m) if compute else 0,q*8 if compute else 0]
        for b in range(q):
            block=[0]*12
            if pi:
                issue=start+b*(20000 if cond==1 else 10000)
                block[:3]=[issue,issue+10,issue+100]
                block[9]=2
                if b>=max(0,q-2):block[7]=int(banks[f,b]['weights'],16)
            if compute or cond==0:
                issue=start+b*(20000 if cond==1 else 10000 if cond==3 else 15000 if cond==4 else 3000)+500
                block[3:6]=[issue,issue+10,issue+(14000 if cond==4 else 2000)]
                if cond==4 and b:
                    skew=600 if rep&1 else 400
                    block[0:3]=[start+(b-1)*15000+skew,start+(b-1)*15000+skew+10,start+b*15000+400]
            block[6]=int(banks[f,b]['outputs'][(1,2,4,8).index(m)],16) if compute else v.fnv(bytes(m*128))
            block[11]=1;row[24+b*12:36+b*12]=block
        struct.pack_into('>216I',raw,520+i*864,*row)
    return repair(raw),golden

def repair(raw,index=None):
    raw=bytearray(raw)
    rows=range(672) if index is None else (index,)
    for i in rows:
        o=520+i*864;raw[o+92:o+96]=bytes(4)
        struct.pack_into('>I',raw,o+92,v.fnv(raw[o:o+864]))
    raw[28:32]=bytes(4);struct.pack_into('>I',raw,28,v.fnv(raw))
    return bytes(raw)

class CaptureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.raw,cls.oracle=fixture()
    def mutate_word(self,index,word,value):
        raw=bytearray(self.raw);struct.pack_into('>I',raw,520+index*864+word*4,value)
        return repair(raw,index)
    def reject(self,raw,why):
        with self.assertRaisesRegex(ValueError,why):v.parse(raw,self.oracle)
    def test_valid_synthetic_capture_and_null_subtraction(self):
        parsed=v.parse(self.raw,self.oracle);result=v.summarize(parsed)
        self.assertEqual(len(parsed['rows']),672)
        self.assertEqual(len(result['paired_null_subtraction']),512)
        self.assertFalse(result['physical_acceptance'])
    def test_truncation_and_trailing(self):
        self.reject(self.raw[:-1],'length');self.reject(self.raw+b'x','length')
    def test_integrity_failure(self):
        raw=bytearray(self.raw);raw[-10]^=1;self.reject(raw,'checksum')
    def test_all_readbacks_are_strict(self):
        for i,name in enumerate(v.STATE_NAMES):
            raw=bytearray(self.raw);struct.pack_into('>I',raw,(61+i)*4,1)
            self.reject(repair(raw),'readbacks changed')
    def test_duplicate_reorder_and_missing_case(self):
        self.reject(self.mutate_word(33,0,32),'identity/order')
        self.reject(self.mutate_word(33,2,7),'identity/order')
    def test_fast_wrong_output(self):self.reject(self.mutate_word(0,30,123),'oracle hash')
    def test_guard_failure(self):self.reject(self.mutate_word(0,35,0),'guards')
    def test_work_ledger(self):self.reject(self.mutate_word(0,20,1),'ledger')
    def test_incomplete(self):
        raw=bytearray(self.raw);struct.pack_into('>I',raw,16,0);self.reject(repair(raw),'incomplete')
    def test_start_before_producer_completion(self):
        i=next(i for i,k in enumerate(v.expected_cases()) if k[-1]==4 and k[4]==16)
        words=struct.unpack_from('>216I',self.raw,520+i*864)
        self.reject(self.mutate_word(i,27,words[24]),'RSP event order|consumer before')
    def test_stale_pi_target(self):
        i=next(i for i,k in enumerate(v.expected_cases()) if k[-1]==2)
        q=v.expected_cases()[i][4]
        self.reject(self.mutate_word(i,24+(q-1)*12+7,0),'PI target hash')
    def test_no_posthoc_mask(self):
        self.assertIn('ri.refresh',v.STATE_NAMES);self.assertIn('pak3.ref_row',v.STATE_NAMES)
    def test_json_duplicates_and_nonfinite(self):
        for text in ('{"x":1,"x":2}','{"x":NaN}'):
            with self.assertRaises(ValueError):v.checked_json(text)

class NumericTests(unittest.TestCase):
    def test_all_extended_goldens_independent_python(self):
        oracle=json.loads((HERE/'oracle.json').read_text())
        original=json.loads((HERE/'q6_expected_output_hashes.json').read_text())
        def put_code(data,r,c,n):
            off=((c//64)*4+r//8)*256+((c%64)//4)*16+(r%8)*2
            word=int.from_bytes(data[off:off+2],'big');shift=c%4*4
            data[off:off+2]=((word&~(15<<shift))|(n<<shift)).to_bytes(2,'big')
        for record in oracle['banks']:
            f,b=record['fixture'],record['bank'];scale=(512,1,32767,512)[f]
            outputs=[];codes=bytearray(8192)
            for r in range(32):
                for c in range(512):
                    nibble=(((r*7+c*11+(r^c)*3+5)>>1)+b*(1+r%3))&15
                    put_code(codes,r,c,nibble)
            self.assertEqual(v.fnv(codes),int(record['weights'],16))
            for p in range(8):
                y=[]
                for r in range(32):
                    value=0
                    for g in range(8):
                        sc=scale-((g*17+(r//8)*31+b*7)%(scale//2)) if b and scale>1 else scale
                        dot=0
                        for c in range(g*64,g*64+64):
                            x=(8191 if (c+p)&1 else -8191) if f==3 else (c*173+p*97+41)%4093-2046
                            w=((((r*7+c*11+(r^c)*3+5)>>1)+b*(1+r%3))&15)-8
                            dot+=w*x
                        value+=(dot*sc)//512
                    self.assertTrue(-(1<<31)<=value<(1<<31));y.append(value)
                outputs.extend(y)
                if p+1 in (1,2,4,8):
                    m=p+1;digest=f'{v.fnv(struct.pack(">"+"i"*len(outputs),*outputs)):08x}'
                    self.assertEqual(digest,record['outputs'][(1,2,4,8).index(m)])
                    if b==0:self.assertEqual(digest,original['by_m'][str(m)]['fixtures'][f])
    def test_source_pins_and_bank_distinctness(self):
        pins=json.loads((HERE/'upstream_pins.json').read_text())
        for name in pins['copied_unchanged']:
            self.assertEqual(hashlib.sha256((HERE/name).read_bytes()).hexdigest(),pins['source_sha256']['benchmarks/n64/rsp_multipos_i4_probe/'+name])
        oracle=json.loads((HERE/'oracle.json').read_text())
        for f in range(4):
            values=[r['outputs'][3] for r in oracle['banks'] if r['fixture']==f]
            self.assertEqual(len(set(values)),16)

class ReceiptTests(unittest.TestCase):
    """End-to-end receipt paths use only temporary HOST synthetic artifacts."""
    @classmethod
    def setUpClass(cls):
        cls.raw,cls.oracle=fixture()
    def bundle(self,directory):
        import build
        raw=bytearray(self.raw)
        sources=build.SOURCES+build.DEPENDENCIES
        root=Path(directory)/'probe';root.mkdir()
        # Relative dependency paths are retained in this isolated test bundle.
        for name in sources:
            dest=root/name;dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes((HERE/name).read_bytes())
        source_hashes={n:v.sha((root/n).read_bytes()) for n in sources}
        build_id=v.sha(json.dumps(source_hashes,sort_keys=True,separators=(',',':')).encode())
        raw[456:520]=build_id.encode()
        rom=bytes(0x400000);(root/'q6_integrated.z64').write_bytes(rom)
        raw=repair(raw);(root/'capture.bin').write_bytes(raw)
        readback=bytearray(rom);readback[0x200000:0x200000+len(raw)]=raw
        (root/'rom_readback.bin').write_bytes(readback)
        session='12345678-1234-4123-8123-123456789abc'
        usb=(f'T64RUNNER,SESSION,id={session}\nT64QI,START,build='+build_id+
             ',token=0000000000000007\nT64QI,DONE,build='+build_id+
             ',token=0000000000000007,ok=1,cases=672,bytes=581128,saved=1\n').encode()
        (root/'usb_raw.bin').write_bytes(usb)
        checksum=struct.unpack_from('>I',raw,28)[0]
        mailbox=struct.pack('>6I',v.MAGIC,0,7,1,checksum,len(raw))
        mailbox+=struct.pack('>2I',v.fnv(mailbox),(~v.MAGIC)&0xffffffff)
        (root/'mailbox.bin').write_bytes(mailbox)
        receipt={'schema':'tensor64.q6-integrated-build.v1',
            'source_sha256':source_hashes,
            'artifacts':{'q6_integrated.z64':{'sha256':v.sha(rom)}},
            'preregistration_sha256':v.sha((root/'preregistration.json').read_bytes()),
            'build_id':build_id,'buffers_physical24':[0x10000,0x13000,0x20000,0x40000,0x50000,0x60000,0x70000,0x180000]}
        (root/'build_receipt.json').write_text(json.dumps(receipt))
        run=json.loads((HERE/'run_receipt.template.json').read_text())
        run.update({'started_at_utc':'2026-10-29T12:00:00Z','runner_session_id':session,'run_token':'0000000000000007',
            'raw_sha256':v.sha(raw),'raw_bytes':len(raw),'rom_sha256':v.sha(rom),'rom_readback_sha256':v.sha(rom),
            'rom_readback_raw_sha256':v.sha(readback),'usb_sha256':v.sha(usb),
            'build_receipt_sha256':v.sha((root/'build_receipt.json').read_bytes()),
            'preregistration_sha256':receipt['preregistration_sha256']})
        for k in ('lock_receipt_ref','operator_session_ref','console_id','cart_id','expansion_pak_id','quiet_window_ref','park_restore_ref'):run[k]='HOST synthetic test only'
        (root/'run.json').write_text(json.dumps(run))
        return root,run
    def check(self,root):
        with patch.object(v,'HERE',root):return v.verify_files(root/'capture.bin',root/'run.json',root/'build_receipt.json')
    def test_complete_receipt_and_capture_stays_uncalibrated(self):
        with tempfile.TemporaryDirectory() as d:
            root,_=self.bundle(d);result=self.check(root)
            self.assertTrue(result['strict_capture_verified']);self.assertFalse(result['physical_acceptance'])
    def test_receipt_bindings_refuse_mutation(self):
        for field,value,why in [('run_token','0000000000000008','token binding'),
            ('rom_readback_sha256','0'*64,'ROM readback digest'),('raw_sha256','0'*64,'raw capture'),
            ('started_at_utc','2026-10-29T18:00:00Z','authorized initiation'),('preregistration_sha256','0'*64,'preregistration'),
            ('runner_session_id','12345678-1234-4123-8123-123456789abd','marker-bound'),('usb_sha256','0'*64,'USB hash')]:
            with self.subTest(field=field),tempfile.TemporaryDirectory() as d:
                root,run=self.bundle(d);run[field]=value;(root/'run.json').write_text(json.dumps(run))
                with self.assertRaisesRegex(ValueError,why):self.check(root)
    def test_rom_corruption_outside_written_log(self):
        with tempfile.TemporaryDirectory() as d:
            root,run=self.bundle(d);raw=bytearray((root/'rom_readback.bin').read_bytes());raw[0x100003]^=1
            (root/'rom_readback.bin').write_bytes(raw);run['rom_readback_raw_sha256']=v.sha(raw);(root/'run.json').write_text(json.dumps(run))
            with self.assertRaisesRegex(ValueError,'outside declared'):self.check(root)
    def test_stale_mailbox(self):
        with tempfile.TemporaryDirectory() as d:
            root,_=self.bundle(d);(root/'mailbox.bin').write_bytes(bytes(32))
            with self.assertRaisesRegex(ValueError,'generation binding'):self.check(root)

if __name__=='__main__':unittest.main()
