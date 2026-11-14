import json
import tempfile
import unittest
from pathlib import Path
import verify_build as v

class Receipts(unittest.TestCase):
    def test_receipt_and_tamper(self):
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            p = Path(d); s = p / v.SOURCE; s.mkdir(parents=True)
            for name in v.NAMES | v.HEADERS: (s / name).write_bytes(name.encode())
            ident = 'a' * 64
            rom = p / 'g5l2/x5v6_g5l2.z64'; rom.write_bytes(('L9IDENT,id=' + ident + ',arm=A,mode=stamp').encode())
            cmd, tool = ['make', 'all'], {'gcc': 'pin'}
            def write(name, obj): (p / name).write_text(json.dumps(obj))
            write('g5l2/manifest.json', {'toolchain':tool,'build_command':cmd})
            write('g5l2/icache_alias_check.txt', {'any_overlap':False})
            write('lever9-build.json', {'enabled':False, 'rom_sha256':v.digest(rom),'compiled_source_sha256':{n:v.digest(s/n) for n in v.NAMES}})
            write('telemetry-build.json', {'arm':'A','mode':'stamp','build_id':ident, 'capture_ready':False,'experimental':True,'rom_sha256':v.digest(rom),'header_sha256':{n:v.digest(s/n) for n in v.HEADERS},'toolchain':tool,'build_command':cmd})
            self.assertEqual(v.verify(p)['mode'], 'stamp')
            receipt_path = p / 'telemetry-build.json'
            receipt = json.loads(receipt_path.read_text())
            manifest_path = p / 'g5l2/manifest.json'
            manifest = json.loads(manifest_path.read_text()); manifest['build_inputs_sha256'] = 'c' * 64
            manifest_path.write_text(json.dumps(manifest))
            receipt.update(manifest_sha256=v.digest(manifest_path), build_inputs_sha256='c' * 64)
            receipt_path.write_text(json.dumps(receipt)); v.verify(p)
            manifest['build_inputs_sha256'] = 'd' * 64; manifest_path.write_text(json.dumps(manifest))
            with self.assertRaises(ValueError): v.verify(p)
            receipt['manifest_sha256'] = v.digest(manifest_path); receipt_path.write_text(json.dumps(receipt))
            with self.assertRaises(ValueError): v.verify(p)
            receipt.pop('manifest_sha256'); receipt_path.write_text(json.dumps(receipt))
            (s / 'probe.h').write_text('tampered')
            with self.assertRaises(ValueError): v.verify(p)

    def test_v2_preimage_and_asset_are_bound(self):
        import hashlib
        import build_experimental
        with tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp') as d:
            p = Path(d); source = p / v.SOURCE; source.mkdir(parents=True)
            for name in v.NAMES | v.HEADERS: (source / name).write_bytes(name.encode())
            fs = p / 'g5l2/build/obj/fsroot'; fs.mkdir(parents=True)
            (fs / 'weight.bin').write_bytes(b'weights')
            cmd, tool = ['make', 'all'], {'prefix':'test', 'gcc':'pin'}
            headers = {n: v.digest(source/n) for n in v.HEADERS}
            stagers = {'stage_runtime.py': 'c' * 64, 'stage_hooks.py': 'd' * 64}
            pre = {'schema': 'lever9-telemetry-identity-v2', 'nonce': 'f' * 64,
                   'arm':'B', 'mode':'stamp', 'toolchain':tool,
                   'instrumentation': {**headers, **stagers},
                   'rom_assets': {'weight.bin': v.digest(fs / 'weight.bin')}}
            ident = build_experimental.identity_hash(pre)
            changed = dict(pre, nonce='e' * 64)
            self.assertNotEqual(ident, build_experimental.identity_hash(changed))
            rom = p / 'g5l2/x5v6_g5l2.z64'
            rom.write_bytes(('L9IDENT,id=' + ident + ',arm=B,mode=stamp').encode())
            def write(name, obj): (p/name).write_text(json.dumps(obj))
            manifest = {'toolchain':tool, 'build_command':cmd, 'build_inputs_sha256':'a'*64}
            write('g5l2/manifest.json', manifest)
            write('g5l2/icache_alias_check.txt', {'any_overlap':False})
            write('lever9-build.json', {'enabled':True, 'rom_sha256':v.digest(rom),
                'compiled_source_sha256':{n:v.digest(source/n) for n in v.NAMES}})
            receipt = {'arm':'B','mode':'stamp','build_id':ident,'identity_inputs':pre,
                'capture_ready':False,'experimental':True,'rom_sha256':v.digest(rom),
                'header_sha256':headers,'stager_sha256':stagers, 'toolchain':tool,'build_command':cmd,
                'manifest_sha256':v.digest(p/'g5l2/manifest.json'),'build_inputs_sha256':'a'*64}
            write('telemetry-build.json',receipt)
            self.assertEqual(v.verify(p)['build_id'], ident)
            receipt['whole_run_heartbeat'] = True
            write('telemetry-build.json', receipt)
            with self.assertRaisesRegex(ValueError, 'heartbeat identity mismatch'): v.verify(p)
            receipt.pop('whole_run_heartbeat')
            write('telemetry-build.json', receipt)
            (fs/'weight.bin').write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'identity asset mismatch'): v.verify(p)
            (fs/'weight.bin').write_bytes(b'weights')
            receipt['identity_inputs']['nonce'] = 'e' * 64; write('telemetry-build.json',receipt)
            with self.assertRaisesRegex(ValueError,'identity preimage mismatch'): v.verify(p)

class Projection(unittest.TestCase):
    def test_not_a_highwater_measurement(self):
        import project_memory
        m = {'baseline_physical_highwater_bytes': 100, 'off_elf': {'static_end': 200},
             'hard_limit_bytes': 1000, 'strict_tier_bytes': 150}
        r = project_memory.project(m, 210, 50)
        self.assertEqual((r['projected_highwater_bytes'], r['hard_margin_bytes']), (160, 840))
        self.assertTrue(r['beyond_strict'])
        self.assertFalse(r['measured_for_this_rom'])
        self.assertFalse(r['is_upper_bound'])
