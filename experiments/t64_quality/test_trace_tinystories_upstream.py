"""CPU-only fail-closed source row attribution tests, synthetic dummy texts only."""
import hashlib,unittest,numpy as np
from experiments.t64_quality.trace_tinystories_upstream import check_records,rows_url

class ToyEncoding:
    def __init__(self,ids):self.ids=ids
class ToyTokenizer:
    def encode(self,s,add_special_tokens=False):
        if add_special_tokens:raise ValueError("added special token")
        return ToyEncoding([ord(x) for x in s])

def fixture():
    src=[chr(65+i) for i in range(50)]
    v=[];t=[];records=[]
    a=[];b=[]
    for i,s in enumerate(src):
        start=len(v)
        v.extend([ord(s),0])
        t.extend([ord(s),0])
        records.append({"validation_doc_index":289+i,"validation_start":start,
                        "tokens":2,"train_matches":[{"train_doc_index":169116+i,"train_start":start}]})
        a.append({"row_idx":289+i,"row":{"text":s}})
        b.append({"row_idx":199161+i,"row":{"text":s}})
    return a,b,np.asarray(v,dtype=np.uint16),np.asarray(t,dtype=np.uint16),{"matches":records}

class AttributionTests(unittest.TestCase):
    def test_all_50_pass_and_no_text_in_output(self):
        a,b,v,t,m=fixture()
        out=check_records(a,b,v,t,ToyTokenizer(),m)
        self.assertEqual(len(out),50)
        self.assertEqual(out[0]["source_train_row"],199161)
        self.assertEqual(out[-1]["source_val_row"],338)
        self.assertNotIn("text",out[0])
        self.assertEqual(out[0]["source_text_sha256"],hashlib.sha256(b"A").hexdigest())
    def test_text_change_fails(self):
        a,b,v,t,m=fixture()
        b[0]["row"]["text"]="Different"
        with self.assertRaisesRegex(ValueError,"texts differ"):
            check_records(a,b,v,t,ToyTokenizer(),m)
    def test_token_change_fails(self):
        a,b,v,t,m=fixture()
        t[0]=1234
        with self.assertRaisesRegex(ValueError,"local training bytes"):
            check_records(a,b,v,t,ToyTokenizer(),m)
    def test_row_index_change_fails(self):
        a,b,v,t,m=fixture()
        a[1]["row_idx"]=9999
        with self.assertRaisesRegex(ValueError,"row index"):
            check_records(a,b,v,t,ToyTokenizer(),m)
    def test_url_is_specific_and_nontraining(self):
        p=rows_url("validation",289,50)
        self.assertIn("roneneldan%2FTinyStories",p)
        self.assertIn("offset=289",p)
        self.assertIn("length=50",p)
if __name__=="__main__":unittest.main()
