"""Read both remote symbols in memory and rebind the common linked plan."""
import json,sys,subprocess
from pathlib import Path
from unittest.mock import patch
import ring_link as base
import ring_pi_v6 as adapter


class Symbols:
    def __init__(self,source):
        self.text=subprocess.check_output(["fleet-ssh","-C","/Volumes/NVM/T64-build",
                       "mac.local","cat",source],text=True)
    def read_text(self):
        return self.text


def bind(timed,lane,serial,early):
    a,b=Symbols(serial),Symbols(early)
    nm=base.hv.pv.link(a)
    peer=base.hv.pv.link(b)
    if nm!=peer:
        raise ValueError([(k,nm.get(k),peer.get(k)) for k in set(nm)|set(peer) if nm.get(k)!=peer.get(k)][:10])
    adapter.compile_tables(timed,a,lane)
    save=base.put
    def witness(_,text):
        doc=json.loads(text)
        start,end=nm["buffer"]
        size=nm["hp_second"][1]-nm["hp_second"][0]
        assert start+size<=end
        save(lane/"ring_pi_linked.json",text)
        save(lane/"ring_pi_homes.json",json.dumps(dict(primary=[start,start+size],
            secondary=nm["hp_second"],arena=nm["jp_landing_arena"],scratch=nm["scratch"])))
    with patch.object(base,"put",witness):
        base.compile_link(timed,lane,a,b)

if __name__=="__main__":
    bind(Path(sys.argv[1]),Path(sys.argv[2]),*sys.argv[3:])
# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
