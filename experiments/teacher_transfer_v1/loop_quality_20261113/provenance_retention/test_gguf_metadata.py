import hashlib, importlib.util, io, pathlib, struct, unittest
s=importlib.util.spec_from_file_location('gguf_metadata',pathlib.Path(__file__).with_name('gguf_metadata.py')); m=importlib.util.module_from_spec(s); s.loader.exec_module(m)
def u32(x): return struct.pack('<I',x)
def u64(x): return struct.pack('<Q',x)
def text(x): return u64(len(x))+x
def entry(k,t,v): return text(k.encode())+u32(t)+v
class Tests(unittest.TestCase):
 def test_template_is_hashed_not_exposed(self):
    data=b'GGUF'+u32(3)+u64(1)+u64(2)+entry('tokenizer.chat_template',8,text(b'private template'))+entry('tokenizer.ggml.eos_token_id',4,u32(11))
    out=m.extract(io.BytesIO(data)); self.assertEqual(out['metadata']['tokenizer.chat_template']['sha256'],hashlib.sha256(b'private template').hexdigest()); self.assertNotIn('private template',str(out)); self.assertEqual(out['metadata']['tokenizer.ggml.eos_token_id'],11)
 def test_truncated_and_duplicate_rejected(self):
    with self.assertRaisesRegex(ValueError,'truncated'): m.extract(io.BytesIO(b'GGUF'))
    e=entry('x',4,u32(1))
    with self.assertRaisesRegex(ValueError,'duplicate'): m.extract(io.BytesIO(b'GGUF'+u32(3)+u64(0)+u64(2)+e+e))
if __name__=='__main__': unittest.main()
