"""Run the prefill rank rule and conditional expert fills on the shared host dispatcher."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from test_whole_edges import harness
import whole_expert_v6 as ex
try:
    from codesign.tick_e2e import whole_selection as selection
except ImportError:
    import whole_selection as selection


def selector(folder,score):
    policy = json.loads((folder/"policy.json").read_text())
    data, = json.loads(score.read_text())["baseline"]["captures"].values()
    waves = [w for w in data["result"]["waves"] if w["phase"]==1]
    n = len(waves[0]["fanout"])
    expected = []
    def array(a):
        return "{"+",".join(map(str,a))+"}"
    for tie in ("lower_id","higher_id"):
        rule = selection.bind(policy,n,tie)
        source = selection.emit(rule)
        if "placement_rule" in policy and policy["placement_rule"]["tie"]==tie:
            assert policy["placement_rule"]==rule
            assert source==(folder/"placement_policy.inc").read_text()
        lines = [source, "#include <assert.h>", "int main(void) {"]
        result = []
        def check(fan,count):
            order = sorted((i for i,w in enumerate(fan) if w),
                           key=lambda i:(-fan[i],i if tie=="lower_id" else -i))
            win = (order+[n]*count)[:count]
            lines.append(f"""{{
                const unsigned fan[]={array(fan)};
                const uint8_t expect[]={array(win)};
                uint8_t next[{count}];
                mr_choose(fan,0,next,{count});
                for(unsigned i=0;i<{count};i++) assert(next[i]==expect[i]);
            }}""")
            return win
        assert check([1,1]+[0]*(n-2),1)==[int(tie=="higher_id")]
        assert check([0]*n,1)==[n]
        for i,(wave,q) in enumerate(zip(waves,rule["quotas"],strict=True)):
            assert i==wave["layer"] and len(wave["fanout"])==n
            if not q:
                result.append([])
                continue
            win = check(wave["fanout"],q)
            if tie=="lower_id" and q==wave["quota"]:
                assert win==wave["next"][:q]
            result.append(win)
        lines.append("return 0;}")
        with TemporaryDirectory(dir=folder,prefix="rule-") as tmp:
            exe = Path(tmp).resolve()/"run"
            subprocess.run(["cc","-std=c11","-Wall","-Wextra","-Werror","-x","c","-","-o",str(exe)],
                           env=dict(os.environ,TMPDIR=str(exe.parent)),input="\n".join(lines),
                           text=True,check=True)
            subprocess.run([str(exe)],check=True)
        expected.append(result)
    changes = [(i,a,b) for i,(a,b) in enumerate(zip(*expected)) if a!=b]
    assert changes
    print("changed",changes)
    return expected


def run(folder,score):
    wins = selector(folder,score)[0]
    cold = json.loads((folder/"whole_cold.json").read_text())
    dense = json.loads((folder/"whole_split.json").read_text())
    for suffix in ("","_compound"):
        plan = json.loads((folder/("whole_expert"+suffix+".json")).read_text())
        groups = plan.pop("experts")
        assert plan==dense
        streams = []
        calls = volume = posts = 0
        for layer,win in zip(groups,wins,strict=True):
            i = layer["layer"]
            packets = sorted((r for g in cold["groups"] if g["layer"]==i and g["role"] in
                              ("gate","up","down") for r in g["requests"]),key=lambda r:r["ordinal"])
            first = 0
            for chunk in layer["chunks"]:
                n = chunk["count"]
                assert chunk["first"]==first and n>0
                span = packets[first:first+n]
                assert len(span)==n and len({p["role"]=="down" for p in span})==1
                rows = chunk["actions"]
                for _ in win:
                    calls += n
                    volume += sum(p["pi_bytes"] for p in span)
                    if suffix:
                        assert chunk["backend"]=="compound" and not rows
                        streams.extend((p["actions"],1,1,1,0) for p in span)
                    else:
                        assert chunk["backend"]=="split"
                        assert ex.split.check(rows,n)==n-1
                        posts += n-1
                        streams.append((rows,n,n,1,0))
                first += n
            assert first==len(packets)
        harness(streams,Path(ex.v.__file__).resolve().parent,folder,posts)
        print("calls, padded bytes, early",calls,volume,posts)
        assert (calls,volume,posts)==(896,23724032,0 if suffix else 768)


if __name__=="__main__":
    run(*map(Path,sys.argv[1:]))

# Author · packed-executor · Codex GPT-6 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79.1
