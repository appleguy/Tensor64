"""Run trusted local Stage closures on mac.local in memory. Return JSON only."""
import cloudpickle,sys,subprocess,shlex,json,zlib
from functools import cache
from pathlib import Path

BOOT="""
import sys,zlib,cloudpickle,json,importlib.util
sources,payload,assets=cloudpickle.loads(zlib.decompress(sys.stdin.buffer.read()))
from pathlib import Path
read=Path.read_text
Path.read_text=lambda self,*a,**k: assets[str(self)] if str(self) in assets else read(self,*a,**k)
class Loader:
    def find_spec(self,name,*args):
        if name in sources:
            return importlib.util.spec_from_loader(name,self,is_package=sources[name][2])
    def create_module(self,spec):
        return None
    def exec_module(self,m):
        src,m.__file__,_=sources[m.__name__]
        exec(compile(src,m.__file__,'exec'),m.__dict__)
sys.meta_path.insert(0,Loader())
fn,args=cloudpickle.loads(payload)
print(json.dumps(fn(*args)))
"""

@cache
def _source(path):
    # One solver process may price several phases. Keep its module sources
    # consistent if a different writer updates the checkout mid-solve.
    return path.read_text()


def remote(fn,*args):
    root=Path(__file__).resolve().parents[3]
    src={}
    body=cloudpickle.dumps((fn,args))
    for k,m in tuple(sys.modules.items()):
        name=getattr(m,'__file__','') or ''
        p=Path(name).resolve()
        if p.suffix=='.py' and p.is_relative_to(root):
            src[k]=(_source(p),name,hasattr(m,'__path__'))
    for k in list(src):
        while '.' in k:
            k=k.rsplit('.',1)[0]
            src.setdefault(k,('',k,True))
    assets={str(x):_source(x) for x in (root/'codesign/tick_e2e').glob('*.schema.json')}
    code=zlib.compress(cloudpickle.dumps((src,body,assets)),1)
    cmd='uv run --no-project --python 3.12.16 --with ortools==9.15.6755 --with jsonschema --with pyyaml --with cloudpickle==3.1.3 python -B -c '+shlex.quote(BOOT)
    output=subprocess.check_output(['fleet-ssh','-C','/Volumes/NVM/T64-build','mac.local',cmd],input=code)
    return json.loads(output)
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
