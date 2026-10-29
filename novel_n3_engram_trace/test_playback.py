"""HOST-only control-flow replay; stub ticks are fabricated, never PHYS latency."""
import os
import subprocess
import unittest

from replay import HERE
from verify_capture import verify


class PlaybackTests(unittest.TestCase):
    def test_all_variants_and_rejection(self):
        for layout in ['naive34','packed15']:
            for mode in ['serial','short_bram']:
                with self.subTest(layout=layout,mode=mode):
                    out=HERE/'rom_build'/f'{layout}_{mode}'
                    exe=out/'host_control_test'
                    subprocess.run(['cc','-std=c11','-O1','-g','-fsanitize=address,undefined',
                        '-DN3_HOST_TEST=1',f'-DN3_SHORT_BRAM={int(mode=="short_bram")}',
                        '-I'+str(HERE/'host_stubs'),'-I'+str(out),str(HERE/'playback_main.c'),
                        str(HERE/'host_stubs/stubs.c'),'-o',str(exe)],check=True)
                    env=dict(os.environ,N3_SPARSE_FILE=str(HERE/'generated'/f'{layout}.sectors'))
                    p=subprocess.run([str(exe)],capture_output=True,text=True,env=env,timeout=30)
                    (out/'host_control.log').write_text(p.stdout+p.stderr)
                    self.assertEqual(p.returncode,0,p.stderr)
                    result=verify(p.stdout,layout,mode)
                    self.assertEqual(result['tokens'],64)
                    with self.assertRaisesRegex(AssertionError,'framing'):
                        verify('\n'.join(p.stdout.splitlines()[:-1]),layout,mode)
                    lines=p.stdout.splitlines();idx=next(i for i,l in enumerate(lines) if l.startswith('N3_ROWS,'))
                    crc=lines[idx].split(',');crc[2]='00000000';lines[idx]=','.join(crc)
                    with self.assertRaisesRegex(AssertionError,'CRC'):
                        verify('\n'.join(lines),layout,mode)
                    p=subprocess.run([str(exe)],capture_output=True,text=True,env=dict(env,N3_CORRUPT='1'),timeout=30)
                    self.assertNotEqual(p.returncode,0)
                    self.assertIn('wrong=1',p.stdout)
                    with self.assertRaisesRegex(AssertionError,'correctness'):
                        verify(p.stdout,layout,mode)


if __name__=='__main__':unittest.main(verbosity=2)
