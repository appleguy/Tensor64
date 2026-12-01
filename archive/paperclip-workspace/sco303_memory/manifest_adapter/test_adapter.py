import copy, hashlib, json, tempfile, unittest
from pathlib import Path
from adapter import ARCH, RAM, ASSETS, PHASES, RAM_BASE, STRICT, ROM_CAP, inspect

class AdapterTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        p=Path(self.tmp.name)/'evidence.txt'; p.write_text('fixture only')
        h=hashlib.sha256(p.read_bytes()).hexdigest(); ev={'path':str(p),'sha256':h}
        sections=[]
        for i,n in enumerate(sorted(RAM)):
            size=400000 if n=='kv_committed' else 24000 if n in ('journal_stage','journal_undo') else 100
            sections.append({'name':n,'space':'ram','offset':RAM_BASE+i*500000,'bytes':size,'phases':sorted(PHASES)})
        for i,n in enumerate(sorted(ASSETS)): sections.append({'name':n,'space':'rom','offset':i*1000,'bytes':100,'sha256':'a'*64})
        self.m={'schema':'tensor64-deployment-layout-v1','architecture_sha256':ARCH,'configuration':{'context':128,'head':'streamed_rank128','expert_banks':1},'abi':'fixture ABI','evidence':dict.fromkeys(('exporter_source','abi_contract','linker_map','lifetime_trace'),ev),'sections':sections,'rings':[{'layer':i,'kind':k,'row_bytes':136,'capacity':128,'max_staged':8} for i in range(10) for k in ('K','V')],'rom_image_bytes':7000,'save_reserved_bytes':131072,'usb_reserved_range':[0x3800000,0x3900000],'sd_image_bytes':0}
        # Fit fixture RAM addresses within strict while keeping all ranges disjoint.
        for i,s in enumerate([x for x in sections if x['space']=='ram']): s['offset']=RAM_BASE+i*420000
        # The last address would exceed strict, pack large KV separately and other rows compactly.
        pos=RAM_BASE
        for s in [x for x in sections if x['space']=='ram']: s['offset']=pos; pos+=s['bytes']+16
        self.syn=json.loads((Path(__file__).resolve().parents[1]/'layout_prototype/receipt.json').read_text())
    def check_bad(self,m): self.assertTrue(inspect(m,self.syn)['errors'])
    def test_fixture_structure_never_claims_fit(self):
        r=inspect(self.m,self.syn); self.assertEqual(r['errors'],[]); self.assertFalse(r['deployment_fit'])
    def test_wrong_architecture(self):
        m=copy.deepcopy(self.m); m['architecture_sha256']='0'*64; self.check_bad(m)
    def test_missing_input(self):
        m=copy.deepcopy(self.m); m['sections']=[s for s in m['sections'] if s['name']!='embedding']; self.check_bad(m)
    def test_overlap(self):
        m=copy.deepcopy(self.m); m['sections'][1]['offset']=m['sections'][0]['offset']; self.check_bad(m)
    def test_rom_and_strict(self):
        m=copy.deepcopy(self.m); m['rom_image_bytes']=ROM_CAP; self.check_bad(m)
        m=copy.deepcopy(self.m); m['sections'][0]['offset']=RAM_BASE+STRICT; self.check_bad(m)
    def test_missing_abi_and_evidence(self):
        m=copy.deepcopy(self.m); m['abi']=''; m['evidence'].pop('linker_map'); self.check_bad(m)
    def test_missing_lifetimes_and_rings(self):
        m=copy.deepcopy(self.m); m['sections'][0]['phases']=[]; m['rings'].pop(); self.check_bad(m)
    def test_actual_older_export_recognized_but_rejected(self):
        m={'schema':'tensor64-e2e-decoder-weights-v2','entries':{'head_a.codes':{'offset':64,'bytes':32,'sha256':'a'*64}}}
        r=inspect(m,self.syn); self.assertTrue(r['errors']); self.assertEqual(r['actual_payload_entries'][0]['offset'],64); self.assertFalse(r['deployment_fit'])
if __name__=='__main__': unittest.main()
