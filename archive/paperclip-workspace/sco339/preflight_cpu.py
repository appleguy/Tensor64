import hashlib, json, sys
from pathlib import Path
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).parent))
from student_bpb_v1 import panel, windows, digest
root=Path(r'E:\Tensor64\sco266\eval_stagea_20261030T0500Z\data\selection')
manifest=Path(r'E:\Tensor64\sco266\eval_stagea_20261030T0500Z\data\selection_manifest.json')
docs=panel(root,manifest)
paths=[Path(r'E:\Tensor64\sco165\inputs_v3_UNCLEAN\tokenizer.json'),Path(r'E:\Tensor64\corpus-cache\frozen8k_tokenizer_with_metadata_v1\tokenizer.json')]
for path in paths:
    tok=Tokenizer.from_file(str(path)); vocab=tok.get_vocab_size(with_added_tokens=True); count=0; chunks=0
    if tok.token_to_id('<|endoftext|>')!=0: raise ValueError('BOS/EOS id not zero')
    for key,text,nbytes in docs:
        ids=tok.encode(text,add_special_tokens=False).ids
        if tok.decode(ids,skip_special_tokens=False).encode('utf8')!=text.encode('utf8'): raise ValueError('tokenizer roundtrip mismatch: '+key)
        win=list(windows(ids,vocab)); count+=len(ids);chunks+=len(win)
        if sum(len(y) for x,y in win)!=len(ids):raise ValueError('target coverage')
    print(json.dumps({'label':'UNCLEAN','tokenizer_sha256':digest(path),'vocab':vocab,'documents':len(docs),'bytes':sum(d[2] for d in docs),'targets':count,'windows':chunks,'roundtrip':'PASS'}),flush=True)
