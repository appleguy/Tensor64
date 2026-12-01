import unittest
from sco339.j4_release_guard_v1 import blockers
U='GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9'
class GuardTests(unittest.TestCase):
 def test_desktop_only_permitted(self):
  self.assertEqual(blockers([[U,'33',r'C:\Windows\System32\dwm.exe']],U,{100}),[])
 def test_job_pid_blocks_even_desktop_name(self):
  self.assertEqual(len(blockers([[U,'100',r'C:\Windows\System32\dwm.exe']],U,{100})),1)
 def test_other_compute_blocks(self):
  self.assertEqual(len(blockers([[U,'77',r'C:\Tools\worker.exe']],U,{100})),1)
 def test_spoofed_desktop_basename_blocks(self):
  self.assertEqual(len(blockers([[U,'77',r'C:\other\dwm.exe']],U,{100})),1)
 def test_bad_row_fails_closed(self):
  with self.assertRaises(ValueError):blockers([[U,'77']],U,{100})
 def test_other_gpu_ignored(self):
  self.assertEqual(blockers([['other','77',r'C:\Tools\worker.exe']],U,{100}),[])
if __name__=='__main__':unittest.main()
